# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import struct
import subprocess
import sys
import threading
from typing import TYPE_CHECKING

from cuda.pathfinder._dynamic_libs.lib_descriptor import LIB_DESCRIPTORS
from cuda.pathfinder._dynamic_libs.load_dl_common import (
    DynamicLibNotAvailableError,
    DynamicLibNotFoundError,
    DynamicLibUnknownError,
    LoadedDL,
    load_dependencies,
)
from cuda.pathfinder._dynamic_libs.platform_loader import LOADER
from cuda.pathfinder._dynamic_libs.search_steps import (
    EARLY_FIND_STEPS,
    LATE_FIND_STEPS,
    SearchContext,
    derive_ctk_root,
    find_via_ctk_root,
    run_find_steps,
)
from cuda.pathfinder._dynamic_libs.subprocess_protocol import (
    DYNAMIC_LIB_SUBPROCESS_CWD,
    MODE_CANARY,
    STATUS_OK,
    DynamicLibSubprocessPayload,
    build_dynamic_lib_subprocess_command,
    parse_dynamic_lib_subprocess_payload,
)
from cuda.pathfinder._dynamic_libs.supported_nvidia_libs import ALL_AVAILABLE_LIBNAMES
from cuda.pathfinder._utils.platform_aware import IS_WINDOWS

if TYPE_CHECKING:
    from cuda.pathfinder._dynamic_libs.lib_descriptor import LibDescriptor

# All libnames recognized by load_nvidia_dynamic_lib, across all categories
# (CTK, third-party, driver).
_ALL_KNOWN_LIBNAMES: frozenset[str] = frozenset(LIB_DESCRIPTORS)
_PLATFORM_NAME = "Windows" if IS_WINDOWS else "Linux"
_CANARY_PROBE_TIMEOUT_SECONDS = 10.0

# Driver libraries: shipped with the NVIDIA display driver, always on the
# system linker path.  These skip all CTK search steps (site-packages,
# conda, CUDA_PATH, canary) and go straight to system search.
_DRIVER_ONLY_LIBNAMES = frozenset(name for name, desc in LIB_DESCRIPTORS.items() if desc.packaged_with == "driver")

# Libraries loaded by this module, by name. The OS can tell that a library is
# in the process, but not who loaded it; overlapping calls for the same library
# need this record to tell a Pathfinder load from a load by another component.
_loaded_by_pathfinder: dict[str, LoadedDL] = {}
# Makes "load and record" and "probe and look up" atomic with respect to each other.
_loaded_by_pathfinder_lock = threading.Lock()


def _check_if_already_loaded(desc: LibDescriptor) -> LoadedDL | None:
    """Return the library if it is already in the process, with its true provenance.

    A library that an overlapping call loaded through this module is returned
    as that call recorded it. The handle must match, so a different copy of
    the library is still reported as loaded from elsewhere.
    """
    with _loaded_by_pathfinder_lock:
        loaded = LOADER.check_if_already_loaded_from_elsewhere(desc)
        if loaded is None:
            return None
        ours = _loaded_by_pathfinder.get(desc.name)
        if ours is not None and ours._handle_uint == loaded._handle_uint:
            return ours
        return loaded


def _load_with_abs_path(desc: LibDescriptor, found_path: str, found_via: str) -> LoadedDL:
    with _loaded_by_pathfinder_lock:
        loaded = LOADER.load_with_abs_path(desc, found_path, found_via)
        _loaded_by_pathfinder[desc.name] = loaded
        return loaded


def _load_with_system_search(desc: LibDescriptor) -> LoadedDL | None:
    with _loaded_by_pathfinder_lock:
        loaded = LOADER.load_with_system_search(desc)
        if loaded is not None:
            _loaded_by_pathfinder[desc.name] = loaded
        return loaded


def _load_driver_lib_no_cache(desc: LibDescriptor) -> LoadedDL:
    """Load an NVIDIA driver library (system-search only).

    Driver libs (libcuda, libnvidia-ml) are part of the display driver, not
    the CUDA Toolkit. They are expected to be discoverable via the platform's
    native loader mechanisms, so the full CTK search cascade (site-packages,
    conda, CUDA_PATH, canary) is unnecessary.
    """
    loaded = _check_if_already_loaded(desc)
    if loaded is not None:
        return loaded
    loaded = _load_with_system_search(desc)
    if loaded is not None:
        return loaded
    raise DynamicLibNotFoundError(
        f'"{desc.name}" is an NVIDIA driver library and can only be found via'
        f" system search. Ensure the NVIDIA display driver is installed."
    )


def _coerce_subprocess_output(output: str | bytes | None) -> str:
    if isinstance(output, bytes):
        return output.decode(errors="replace")
    return "" if output is None else output


def _raise_canary_probe_child_process_error(
    *,
    returncode: int | None = None,
    timeout: float | None = None,
    stderr: str | bytes | None = None,
) -> None:
    if timeout is None:
        error_line = f"Canary probe child process exited with code {returncode}."
    else:
        error_line = f"Canary probe child process timed out after {timeout} seconds."
    raise ChildProcessError(
        f"{error_line}\n"
        "--- stderr-from-child-process ---\n"
        f"{_coerce_subprocess_output(stderr)}"
        "<end-of-stderr-from-child-process>\n"
    )


@functools.cache
def _resolve_system_loaded_abs_path_in_subprocess(
    libname: str,
    *,
    timeout: float = _CANARY_PROBE_TIMEOUT_SECONDS,
) -> str | None:
    """Resolve a canary library's absolute path in a fresh Python subprocess."""
    try:
        result = subprocess.run(  # noqa: S603 - trusted argv: current interpreter + internal probe module
            build_dynamic_lib_subprocess_command(MODE_CANARY, libname),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=DYNAMIC_LIB_SUBPROCESS_CWD,
        )
    except subprocess.TimeoutExpired as exc:
        _raise_canary_probe_child_process_error(timeout=exc.timeout, stderr=exc.stderr)

    if result.returncode != 0:
        _raise_canary_probe_child_process_error(returncode=result.returncode, stderr=result.stderr)

    payload: DynamicLibSubprocessPayload = parse_dynamic_lib_subprocess_payload(
        result.stdout,
        libname=libname,
        error_label="Canary probe child process",
    )
    abs_path: str | None = payload.abs_path
    if payload.status == STATUS_OK:
        return abs_path
    return None


def _loadable_via_canary_subprocess(libname: str, *, timeout: float = _CANARY_PROBE_TIMEOUT_SECONDS) -> bool:
    """Return True if the canary subprocess can resolve ``libname`` via system search."""
    return _resolve_system_loaded_abs_path_in_subprocess(libname, timeout=timeout) is not None


def resolve_ctk_root_via_canary(canary_libname: str) -> str | None:
    """Resolve the CUDA Toolkit root from a system-loadable canary library.

    The canary library's absolute path is resolved by the OS dynamic loader in
    an isolated subprocess, which honors ``LD_LIBRARY_PATH`` on Linux and the
    native DLL search on Windows. The toolkit root is then derived from that
    path. Returns ``None`` if the canary cannot be resolved or no root can be
    derived.
    """
    canary_abs_path = _resolve_system_loaded_abs_path_in_subprocess(canary_libname)
    if canary_abs_path is None:
        return None
    ctk_root: str | None = derive_ctk_root(canary_abs_path)
    return ctk_root


def _try_ctk_root_canary(ctx: SearchContext) -> str | None:
    """Try CTK-root canary fallback for descriptor-configured libraries."""
    for canary_libname in ctx.desc.ctk_root_canary_anchor_libnames:
        ctk_root = resolve_ctk_root_via_canary(canary_libname)
        if ctk_root is None:
            continue
        find = find_via_ctk_root(ctx, ctk_root)
        if find is not None:
            return str(find.abs_path)
    return None


def _load_lib_no_cache(libname: str) -> LoadedDL:
    desc = LIB_DESCRIPTORS[libname]

    if libname in _DRIVER_ONLY_LIBNAMES:
        return _load_driver_lib_no_cache(desc)

    ctx = SearchContext(desc)

    # An already-loaded library bypasses the wheel and conda search.
    loaded = _check_if_already_loaded(desc)
    find = None
    if loaded is None:
        find = run_find_steps(ctx, EARLY_FIND_STEPS)
        # Another component may have loaded the library during discovery.
        loaded = _check_if_already_loaded(desc)

    load_dependencies(desc, load_nvidia_dynamic_lib)
    if loaded is not None:
        return loaded

    # Phase 3: Load from found path, or fall back to system search + late find.
    if find is not None:
        return _load_with_abs_path(desc, find.abs_path, find.found_via)

    loaded = _load_with_system_search(desc)
    if loaded is not None:
        return loaded

    find = run_find_steps(ctx, LATE_FIND_STEPS)
    if find is not None:
        return _load_with_abs_path(desc, find.abs_path, find.found_via)

    if desc.ctk_root_canary_anchor_libnames:
        canary_abs_path = _try_ctk_root_canary(ctx)
        if canary_abs_path is not None:
            return _load_with_abs_path(desc, canary_abs_path, "system-ctk-root")

    ctx.raise_not_found()


@functools.cache
def load_nvidia_dynamic_lib(libname: str) -> LoadedDL:
    """Load an NVIDIA dynamic library by name.

    Args:
        libname (str): The short name of the library to load (e.g., ``"cudart"``,
            ``"nvvm"``, etc.).

    Returns:
        LoadedDL: Object containing the OS library handle and absolute path.

        **Important:**

        **Never close the returned handle.** Do **not** call ``dlclose`` (Linux) or
        ``FreeLibrary`` (Windows) on the ``LoadedDL._handle_uint``.

        **Why:** the return value is cached (``functools.cache``) and shared across the
        process. Closing the handle can unload the module while other code still uses
        it, leading to crashes or subtle failures.

        This applies to Linux and Windows. For context, see issue #1011:
        https://github.com/NVIDIA/cuda-python/issues/1011

    Raises:
        DynamicLibUnknownError: If ``libname`` is not a recognized library name.
        DynamicLibNotAvailableError: If ``libname`` is recognized but not
            supported on this platform.
        DynamicLibNotFoundError: If the library cannot be found or loaded.
        RuntimeError: If Python is not 64-bit.

    Windows on ARM (WoA) Note:
        On Windows, this API aims to load a dynamic library whose architecture
        matches the Python interpreter architecture. For example, x64 Python
        running on an Arm64 machine targets an x64 DLL, while native Arm64 Python
        targets an Arm64 DLL. A library loaded into the Python process must be
        compatible with that process. This differs from
        ``find_nvidia_binary_utility``, which targets the native machine
        architecture when selecting architecture-specific executables.

    Search order:
        0. **Already loaded in the current process**

           - If a matching library is already loaded by some other component,
             return its absolute path and handle and skip the rest of the search.

        1. **NVIDIA Python wheels**

           - Scan installed distributions (``site-packages``) to find libraries
             shipped in NVIDIA wheels.

        2. **Conda environment**

           - Conda installations are discovered via ``CONDA_PREFIX``, which is
             defined automatically in activated conda environments (see
             https://docs.conda.io/projects/conda-build/en/stable/user-guide/environment-variables.html).

        3. **OS default mechanisms**

           - Fall back to the native loader:

             - Linux: ``dlopen()``. CUDA Toolkit (CTK) system installs may be
               discovered via ``LD_LIBRARY_PATH`` or linker configuration such
               as ``/etc/ld.so.conf.d/*cuda*.conf``.

             - Windows: ``LoadLibraryExW(dll_name, NULL, 0)``. For an ordinary
               unpackaged process, native DLL search includes ``PATH`` unless
               a different process DLL search policy has been configured.
               Python's restricted defaults for its own loads do not override
               this native call.

        4. **Environment variables**

           - First search library-specific roots declared by the descriptor,
             such as ``CUDNN_PATH`` and ``NCCL_HOME``, using their
             platform-specific product layouts. Then use ``CUDA_PATH`` or
             ``CUDA_HOME`` (in that order).
             These are fallback discovery locations, not runtime toolkit
             selectors: libraries found by earlier steps take precedence.
             On Windows, the NVIDIA CTK installer automatically adds
             ``CUDA_PATH`` to the system-wide environment.

        5. **Windows Program Files (configured libraries only)**

           - Search descriptor-configured standalone installation roots, such
             as versioned x64 cuDNN directories under ``ProgramFiles``, using
             the general per-library anchor layout.

        6. **CTK root canary probe (discoverable libs only)**

           - For selected libraries whose shared object doesn't reside on the
             standard linker path (such as ``nvvm`` and ``cupti``), attempt to
             derive CTK root by system-loading a well-known CTK canary library
             in a subprocess and then searching relative to that root. On Windows,
             the canary uses the same native ``LoadLibraryExW(..., 0)``
             semantics as step 3, so it can discover libraries through
             ``PATH`` subject to the child process's DLL search policy.

    **Driver libraries** (``"cuda"``, ``"nvml"``):

        These are part of the NVIDIA display driver (not the CUDA Toolkit) and
        are expected to be reachable via the native OS loader path. For these
        libraries the search is simplified to:

        0. Already loaded in the current process
        1. OS default mechanisms (``dlopen`` / ``LoadLibraryExW``)

        The non-driver steps (site-packages, conda, environment roots,
        ``ProgramFiles``, and canary probe) are skipped entirely.

    Notes:
        The search is performed **per library**. There is currently no mechanism to
        guarantee that multiple libraries are all resolved from the same location.

    """
    pointer_size_bits = struct.calcsize("P") * 8
    if pointer_size_bits != 64:
        raise RuntimeError(
            f"cuda.pathfinder.load_nvidia_dynamic_lib() requires 64-bit Python."
            f" Currently running: {pointer_size_bits}-bit Python"
            f" {sys.version_info.major}.{sys.version_info.minor}"
        )
    if libname not in _ALL_KNOWN_LIBNAMES:
        raise DynamicLibUnknownError(f"Unknown library name: {libname!r}. Known names: {sorted(_ALL_KNOWN_LIBNAMES)}")
    if libname not in ALL_AVAILABLE_LIBNAMES:
        raise DynamicLibNotAvailableError(
            f"Library name {libname!r} is known but not available on {_PLATFORM_NAME}. "
            f"Supported names on {_PLATFORM_NAME}: {sorted(ALL_AVAILABLE_LIBNAMES)}"
        )
    return _load_lib_no_cache(libname)
