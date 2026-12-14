# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import glob
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cuda.pathfinder._dynamic_libs.canary_probe import resolve_ctk_root_via_canary
from cuda.pathfinder._headers.header_descriptor import (
    HEADER_DESCRIPTORS,
    platform_include_subdirs,
    resolve_conda_anchor,
    system_install_dir_patterns,
)
from cuda.pathfinder._utils.ctk_root_canary import CTK_ROOT_CANARY_ANCHOR_LIBNAMES
from cuda.pathfinder._utils.env_vars import get_conda_prefix, get_cuda_path_or_home
from cuda.pathfinder._utils.errors import UnknownNameError
from cuda.pathfinder._utils.find_sub_dirs import find_sub_dirs_all_sitepackages
from cuda.pathfinder._utils.found_via import (
    FOUND_VIA_CONDA,
    FOUND_VIA_CUDA_PATH,
    FOUND_VIA_SITE_PACKAGES,
    FOUND_VIA_SUPPORTED_INSTALL_DIR,
    FOUND_VIA_SYSTEM_CTK_ROOT,
)
from cuda.pathfinder._utils.path_sort import numeric_aware_path_sort_key
from cuda.pathfinder._utils.platform_aware import Platform, current_platform

from .._utils.resolve_path import resolve_path

if TYPE_CHECKING:
    from cuda.pathfinder._headers.header_descriptor import HeaderDescriptor

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


class _UnknownHeaderError(UnknownNameError, RuntimeError):
    """An unknown header name; a ``RuntimeError``, as before :class:`UnknownNameError` existed."""


@dataclass
class LocatedHeaderDir:
    abs_path: str | None
    found_via: str

    def __post_init__(self) -> None:
        self.abs_path = _abs_norm(self.abs_path)


#: Type alias for a header find step callable.
HeaderFindStep = Callable[["HeaderDescriptor", Platform], LocatedHeaderDir | None]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _abs_norm(path: str | None) -> str | None:
    if path:
        return resolve_path(path)
    return None


def _joined_isfile(dirpath: str, basename: str) -> bool:
    return os.path.isfile(os.path.join(dirpath, basename))


def _locate_in_anchor_layout(desc: HeaderDescriptor, anchor_point: str, platform: Platform) -> str | None:
    """Search for a header under *anchor_point* using the descriptor's layout fields."""
    h_basename = desc.header_basename
    for rel_dir in desc.anchor_include_rel_dirs:
        idir = os.path.join(anchor_point, rel_dir)
        for subdir in platform_include_subdirs(desc, platform):
            cdir = os.path.join(idir, subdir)
            if _joined_isfile(cdir, h_basename):
                return cdir
        if _joined_isfile(idir, h_basename):
            return idir
    return None


# ---------------------------------------------------------------------------
# Find steps
# ---------------------------------------------------------------------------


def find_in_site_packages(desc: HeaderDescriptor, _platform: Platform) -> LocatedHeaderDir | None:
    """Search pip wheel install locations."""
    for sub_dir in desc.site_packages_dirs:
        hdr_dir: str  # help mypy
        for hdr_dir in find_sub_dirs_all_sitepackages(tuple(sub_dir.split("/"))):
            if _joined_isfile(hdr_dir, desc.header_basename):
                return LocatedHeaderDir(abs_path=hdr_dir, found_via=FOUND_VIA_SITE_PACKAGES)
    return None


def find_in_conda(desc: HeaderDescriptor, platform: Platform) -> LocatedHeaderDir | None:
    """Search ``$CONDA_PREFIX``."""
    conda_prefix = get_conda_prefix()
    if conda_prefix is None:
        return None
    anchor_point = resolve_conda_anchor(desc, conda_prefix, platform)
    if anchor_point is None:
        return None
    found_header_path = _locate_in_anchor_layout(desc, anchor_point, platform)
    if found_header_path:
        return LocatedHeaderDir(abs_path=found_header_path, found_via=FOUND_VIA_CONDA)
    return None


def find_in_product_roots(desc: HeaderDescriptor, platform: Platform) -> LocatedHeaderDir | None:
    """Search roots supplied through product-specific environment variables."""
    for env_var in desc.product_root_env_vars:
        root = os.environ.get(env_var)
        if not root:
            continue
        result = _locate_in_anchor_layout(desc, root, platform)
        if result is not None:
            return LocatedHeaderDir(abs_path=result, found_via=env_var)
    return None


def find_in_cuda_path(desc: HeaderDescriptor, platform: Platform) -> LocatedHeaderDir | None:
    """Search ``$CUDA_PATH`` / ``$CUDA_HOME``."""
    cuda_home = get_cuda_path_or_home()
    if cuda_home is None:
        return None
    result = _locate_in_anchor_layout(desc, cuda_home, platform)
    if result is not None:
        return LocatedHeaderDir(abs_path=result, found_via=FOUND_VIA_CUDA_PATH)
    return None


def find_via_ctk_root_canary(desc: HeaderDescriptor, platform: Platform) -> LocatedHeaderDir | None:
    """Try CTK header lookup via CTK-root canary probing.

    Skips immediately unless the header ships with the CUDA Toolkit (``use_ctk_root_canary``).
    Otherwise, system-loads ``cudart`` in a fully isolated Python subprocess, derives
    CTK root from the resolved library path, and searches the expected include
    layout under that root.
    """
    if not desc.use_ctk_root_canary:
        return None
    ctk_root = resolve_ctk_root_via_canary(CTK_ROOT_CANARY_ANCHOR_LIBNAMES[0])
    if ctk_root is None:
        return None
    result = _locate_in_anchor_layout(desc, ctk_root, platform)
    if result is not None:
        return LocatedHeaderDir(abs_path=result, found_via=FOUND_VIA_SYSTEM_CTK_ROOT)
    return None


def find_in_system_install_dirs(desc: HeaderDescriptor, platform: Platform) -> LocatedHeaderDir | None:
    """Search system install directories (glob patterns)."""
    for pattern in system_install_dir_patterns(desc, platform):
        for hdr_dir in sorted(glob.glob(pattern), key=numeric_aware_path_sort_key, reverse=True):
            if _joined_isfile(hdr_dir, desc.header_basename):
                return LocatedHeaderDir(abs_path=hdr_dir, found_via=FOUND_VIA_SUPPORTED_INSTALL_DIR)
    return None


# ---------------------------------------------------------------------------
# Step sequence and cascade runner
# ---------------------------------------------------------------------------

#: Unified find steps — each step self-gates based on descriptor fields.
FIND_STEPS: tuple[HeaderFindStep, ...] = (
    find_in_site_packages,
    find_in_conda,
    find_in_product_roots,
    find_in_cuda_path,
    find_via_ctk_root_canary,
    find_in_system_install_dirs,
)


def run_find_steps(
    desc: HeaderDescriptor, platform: Platform, steps: tuple[HeaderFindStep, ...]
) -> LocatedHeaderDir | None:
    """Run find steps in order, returning the first hit."""
    for step in steps:
        result = step(desc, platform)
        if result is not None:
            return result
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@functools.cache
def locate_nvidia_header_directory(libname: str) -> LocatedHeaderDir | None:
    """Locate the header directory for a supported NVIDIA library.

    Args:
        libname (str): The short name of the library whose headers are needed
            (e.g., ``"nvrtc"``, ``"cusolver"``, ``"nvshmem"``).

    Returns:
        LocatedHeaderDir or None: A LocatedHeaderDir object containing the resolved absolute path
        to the discovered header directory and information about where it was found,
        or ``None`` if the headers cannot be found.

    Raises:
        UnknownNameError: If ``libname`` is not in the supported set. The error is also a
            ``RuntimeError``.

    Search order:
        1. **NVIDIA Python wheels** — site-packages directories from the descriptor.
        2. **Conda environments** — platform-specific conda include layouts.
        3. **Product environment variables** — for example, ``CUDNN_PATH``.
        4. **CUDA Toolkit environment variables** — ``CUDA_PATH`` / ``CUDA_HOME``.
        5. **CTK root canary probe** — subprocess canary (CUDA Toolkit
           headers only).
        6. **System install directories** — glob patterns from the descriptor.
    """
    desc = HEADER_DESCRIPTORS.get(libname)
    if desc is None:
        raise _UnknownHeaderError(f"Unknown header name: {libname!r}. Known names: {sorted(HEADER_DESCRIPTORS)}")
    return run_find_steps(desc, current_platform(), FIND_STEPS)


def find_nvidia_header_directory(libname: str) -> str | None:
    """Locate the header directory for a supported NVIDIA library.

    Args:
        libname (str): The short name of the library whose headers are needed
            (e.g., ``"nvrtc"``, ``"cusolver"``, ``"nvshmem"``).

    Returns:
        str or None: Resolved absolute path to the discovered header directory, or ``None``
        if the headers cannot be found.

    Raises:
        UnknownNameError: If ``libname`` is not in the supported set. The error is also a
            ``RuntimeError``.

    Search order:
        1. **NVIDIA Python wheels** — site-packages directories from the descriptor.
        2. **Conda environments** — platform-specific conda include layouts.
        3. **Product environment variables** — for example, ``CUDNN_PATH``.
        4. **CUDA Toolkit environment variables** — ``CUDA_PATH`` / ``CUDA_HOME``.
        5. **CTK root canary probe** — subprocess canary (CUDA Toolkit
           headers only).
        6. **System install directories** — glob patterns from the descriptor.
    """
    found = locate_nvidia_header_directory(libname)
    return found.abs_path if found else None
