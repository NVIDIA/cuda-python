# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import sys
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from cuda.pathfinder._dynamic_libs.load_dl_common import DynamicLibNotFoundError, LoadedDL
from cuda.pathfinder._utils.found_via import (
    FOUND_VIA_CONDA,
    FOUND_VIA_SITE_PACKAGES,
    FOUND_VIA_SYSTEM_SEARCH,
    FOUND_VIA_WAS_ALREADY_LOADED_FROM_ELSEWHERE,
)

if TYPE_CHECKING:
    from cuda.pathfinder._dynamic_libs.lib_descriptor import LibDescriptor

if sys.platform == "linux":
    CDLL_MODE = os.RTLD_NOW | os.RTLD_GLOBAL
else:
    CDLL_MODE = 0


def _load_libdl() -> ctypes.CDLL:
    # In normal glibc-based Linux environments, find_library("dl") should return
    # something like "libdl.so.2". In minimal or stripped-down environments
    # (no ldconfig/gcc, incomplete linker cache), this can return None even
    # though libdl is present. In that case, we fall back to the stable SONAME.
    name = ctypes.util.find_library("dl") or "libdl.so.2"
    try:
        return ctypes.CDLL(name)
    except OSError as e:
        raise RuntimeError(f"Could not load {name!r} (required for dlinfo/dlerror on Linux)") from e


LIBDL = _load_libdl()

# dlinfo
LIBDL.dlinfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
LIBDL.dlinfo.restype = ctypes.c_int

# dlerror (thread-local error string; cleared after read)
LIBDL.dlerror.argtypes = []
LIBDL.dlerror.restype = ctypes.c_char_p

# First appeared in 2004-era glibc. Universally correct on Linux for all practical purposes.
RTLD_DI_LINKMAP = 2
RTLD_DI_ORIGIN = 6


class _LinkMapLNameView(ctypes.Structure):
    """
    Prefix-only view of glibc's `struct link_map` used **solely** to read `l_name`.

    Background:
      - `dlinfo(handle, RTLD_DI_LINKMAP, ...)` returns a `struct link_map*`.
      - The first few members of `struct link_map` (including `l_name`) have been
        stable on glibc for decades and are documented as debugger-visible.
      - We only need the offset/layout of `l_name`, not the full struct.

    Safety constraints:
      - This is a **partial** definition (prefix). It must only be used via a pointer
        returned by `dlinfo(...)`.
      - Do **not** instantiate it or pass it **by value** to any C function.
      - Do **not** access any members beyond those declared here.
      - Do **not** rely on `ctypes.sizeof(_LinkMapLNameView)` for allocation.

    Rationale:
      - Defining only the leading fields avoids depending on internal/unstable
        tail members while keeping code more readable than raw pointer arithmetic.
    """

    _fields_ = (
        ("l_addr", ctypes.c_void_p),  # ElfW(Addr)
        ("l_name", ctypes.c_char_p),  # char*
    )


# Defensive assertions, mainly  to document the invariants we depend on
assert _LinkMapLNameView.l_addr.offset == 0
assert _LinkMapLNameView.l_name.offset == ctypes.sizeof(ctypes.c_void_p)


def _dl_last_error() -> str | None:
    msg_bytes = cast(bytes | None, LIBDL.dlerror())
    if not msg_bytes:
        return None  # no pending error
    # Never raises; undecodable bytes are mapped to U+DC80..U+DCFF
    return msg_bytes.decode("utf-8", "surrogateescape")


def l_name_for_dynamic_library(libname: str, handle: ctypes.CDLL) -> str:
    lm_view = ctypes.POINTER(_LinkMapLNameView)()
    rc = LIBDL.dlinfo(ctypes.c_void_p(handle._handle), RTLD_DI_LINKMAP, ctypes.byref(lm_view))
    if rc != 0:
        err = _dl_last_error()
        raise OSError(f"dlinfo failed for {libname=!r} (rc={rc})" + (f": {err}" if err else ""))
    if not lm_view:  # NULL link_map**
        raise OSError(f"dlinfo returned NULL link_map pointer for {libname=!r}")

    l_name_bytes = lm_view.contents.l_name
    if not l_name_bytes:
        raise OSError(f"dlinfo returned empty link_map->l_name for {libname=!r}")

    path = os.fsdecode(l_name_bytes)
    if not path:
        raise OSError(f"dlinfo returned empty l_name string for {libname=!r}")

    return path


def l_origin_for_dynamic_library(libname: str, handle: ctypes.CDLL) -> str:
    l_origin_buf = ctypes.create_string_buffer(4096)
    rc = LIBDL.dlinfo(ctypes.c_void_p(handle._handle), RTLD_DI_ORIGIN, l_origin_buf)
    if rc != 0:
        err = _dl_last_error()
        raise OSError(f"dlinfo failed for {libname=!r} (rc={rc})" + (f": {err}" if err else ""))

    path = os.fsdecode(l_origin_buf.value)
    if not path:
        raise OSError(f"dlinfo returned empty l_origin string for {libname=!r}")

    return path


def abs_path_for_dynamic_library(libname: str, handle: ctypes.CDLL) -> str:
    l_name = l_name_for_dynamic_library(libname, handle)
    l_origin = l_origin_for_dynamic_library(libname, handle)
    return os.path.join(l_origin, os.path.basename(l_name))


if sys.platform == "linux":

    def check_if_already_loaded_from_elsewhere(desc: LibDescriptor) -> LoadedDL | None:
        for soname in desc.linux_sonames:
            try:
                handle = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
            except OSError:
                continue
            else:
                return LoadedDL(
                    abs_path_for_dynamic_library(desc.name, handle),
                    True,
                    handle._handle,
                    FOUND_VIA_WAS_ALREADY_LOADED_FROM_ELSEWHERE,
                )
        return None

    def _load_lib(desc: LibDescriptor, filename: str) -> ctypes.CDLL:
        cdll_mode = CDLL_MODE
        if desc.requires_rtld_deepbind:
            cdll_mode |= os.RTLD_DEEPBIND

        def cdll() -> ctypes.CDLL:
            return ctypes.CDLL(filename, cdll_mode)

        if desc.name == "cublasmp":
            return _load_cublasmp(cdll)
        return cdll()
else:

    def check_if_already_loaded_from_elsewhere(_desc: LibDescriptor) -> LoadedDL | None:
        raise RuntimeError(f"check_if_already_loaded_from_elsewhere() is not supported on platform {sys.platform!r}")

    def _load_lib(_desc: LibDescriptor, _filename: str) -> ctypes.CDLL:
        raise RuntimeError(f"_load_lib() is not supported on platform {sys.platform!r}")


def _load_cublasmp(cdll: Callable[[], ctypes.CDLL]) -> ctypes.CDLL:
    from cuda.pathfinder._dynamic_libs.load_nvidia_dynamic_lib import load_nvidia_dynamic_lib

    # Resolve missing NCCL or NVSHMEM dependencies with a targeted retry.
    # See https://github.com/NVIDIA/cuda-python/pull/3781 for the dependency history.
    remaining_dependencies = {"nccl", "nvshmem_host"}
    missing_file = f": {os.strerror(errno.ENOENT)}"
    while True:
        try:
            return cdll()
        except OSError as error:
            missing_soname, _, detail = str(error).partition(": ")
            if not detail.endswith(missing_file):
                raise
            libname, extension, suffix = missing_soname.partition(".so")
            if not extension or (suffix and not suffix.startswith(".")) or not libname.startswith("lib"):
                raise
            dependency = libname[3:]
            if dependency not in remaining_dependencies:
                raise
            remaining_dependencies.remove(dependency)
            try:
                load_nvidia_dynamic_lib(dependency)
            except DynamicLibNotFoundError as dependency_error:
                # A native-search miss must still allow the later search steps.
                raise OSError(f"Could not resolve {missing_soname}: {dependency_error}") from dependency_error


def load_with_system_search(desc: LibDescriptor) -> LoadedDL | None:
    """Try to load a library using the native Linux dynamic-loader search path.

    Args:
        desc: Descriptor for the library to load

    Returns:
        A LoadedDL object if successful, None if the library cannot be loaded

    """
    for soname in desc.linux_sonames:
        try:
            handle = _load_lib(desc, soname)
        except OSError:
            pass
        else:
            abs_path = abs_path_for_dynamic_library(desc.name, handle)
            assert abs_path
            return LoadedDL(abs_path, False, handle._handle, FOUND_VIA_SYSTEM_SEARCH)
    return None


def _preload_nvrtc_builtins(found_path: str, found_via: str) -> None:
    # Let Conda packaging provide sibling lookup through RPATH.
    if found_via == FOUND_VIA_CONDA:
        return
    real_path = os.path.realpath(found_path)
    version = os.path.basename(real_path).removeprefix("libnvrtc.so.").split(".")
    if found_via == FOUND_VIA_SITE_PACKAGES:
        # Retain only the historical 13.0 wheel workaround.
        if version[0] != "13":
            return
        major, minor = 13, 0
    else:
        if len(version) < 2 or not (version[0].isdigit() and version[1].isdigit()):
            warnings.warn(
                f"Cannot determine the NVRTC version from {real_path}; not preloading its builtins",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        major, minor = version[0], version[1]
    sibling = os.path.join(os.path.dirname(real_path), f"libnvrtc-builtins.so.{major}.{minor}")
    if not os.path.isfile(sibling):
        if found_via != FOUND_VIA_SITE_PACKAGES:
            warnings.warn(f"NVRTC builtins sibling not found: {sibling}", RuntimeWarning, stacklevel=2)
        return
    # If preloading fails, NVRTC's own builtins lookup may still succeed.
    try:
        ctypes.CDLL(sibling, CDLL_MODE)
    except OSError as e:
        warnings.warn(
            f"Failed to preload {sibling} for {found_path}: {e}; NVRTC may fail when it loads its builtins itself",
            RuntimeWarning,
            stacklevel=2,
        )


def load_with_abs_path(desc: LibDescriptor, found_path: str, found_via: str) -> LoadedDL:
    """Load a dynamic library from the given path.

    Args:
        desc: Descriptor for the library to load.
        found_path: The absolute path to the library file.
        found_via: Label indicating how the path was discovered.

    Returns:
        A LoadedDL object representing the loaded library.

    Raises:
        RuntimeError: If the library cannot be loaded.
    """
    try:
        handle = _load_lib(desc, found_path)
    except OSError as e:
        raise RuntimeError(f"Failed to dlopen {found_path}: {e}") from e
    if desc.name == "nvrtc":
        _preload_nvrtc_builtins(found_path, found_via)
    return LoadedDL(found_path, False, handle._handle, found_via)
