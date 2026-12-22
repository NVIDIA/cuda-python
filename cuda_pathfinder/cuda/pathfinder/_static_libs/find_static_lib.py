# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from cuda.pathfinder._static_libs.locate_file import locate_file
from cuda.pathfinder._utils.platform_aware import LINUX, WINDOWS_ARM64, WINDOWS_X64, Platform, current_platform


class StaticLibNotFoundError(RuntimeError):
    """Raised when a static library cannot be found."""


@dataclass(frozen=True)
class LocatedStaticLib:
    """Information about a located static library."""

    name: str
    abs_path: str
    filename: str
    found_via: str


class _StaticLibInfo(TypedDict):
    """Static-library metadata with ordered alternatives searched first-to-last."""

    ctk_rel_paths: tuple[str, ...]
    conda_rel_paths: tuple[str, ...]
    site_packages_dirs: tuple[str, ...]


_CUDADEVRT_INFO: dict[Platform, _StaticLibInfo] = {
    LINUX: {
        "ctk_rel_paths": ("lib64", "lib"),
        "conda_rel_paths": ("lib",),
        "site_packages_dirs": ("nvidia/cu13/lib", "nvidia/cuda_runtime/lib"),
    },
    WINDOWS_X64: {
        "ctk_rel_paths": (str(Path("lib", "x64")),),
        "conda_rel_paths": (str(Path("lib", "x64")), "lib"),
        "site_packages_dirs": ("nvidia/cu13/lib/x64", "nvidia/cuda_runtime/lib/x64"),
    },
    WINDOWS_ARM64: {
        "ctk_rel_paths": (str(Path("lib", "arm64")),),
        "conda_rel_paths": (str(Path("lib", "arm64")),),
        "site_packages_dirs": ("nvidia/cu13/lib/arm64",),
    },
}

# cuFFT ships no static library on Windows.
_CUFFT_STATIC_INFO: dict[Platform, _StaticLibInfo] = {
    LINUX: {
        "ctk_rel_paths": ("lib64", "lib"),
        # conda-forge installs the archive only under targets/<triple>/lib, with no lib/ symlink.
        "conda_rel_paths": ("targets/x86_64-linux/lib", "targets/sbsa-linux/lib", "targets/ppc64le-linux/lib"),
        # No cuFFT wheel ships the static library.
        "site_packages_dirs": (),
    },
}

_STATIC_LIBS_INFO: dict[str, dict[Platform, _StaticLibInfo]] = {
    "cudadevrt": _CUDADEVRT_INFO,
    # cudart_static ships next to cudadevrt in every layout.
    "cudart_static": _CUDADEVRT_INFO,
    "cufft_static": _CUFFT_STATIC_INFO,
}


def _supported_static_libs(platform: Platform) -> tuple[str, ...]:
    return tuple(sorted(name for name, info in _STATIC_LIBS_INFO.items() if platform in info))


SUPPORTED_STATIC_LIBS: tuple[str, ...] = _supported_static_libs(current_platform())


def locate_static_lib(name: str) -> LocatedStaticLib:
    """Locate a static library by name, returning its resolved absolute path.

    Raises:
        ValueError: If ``name`` is not a static library supported on this platform.
        StaticLibNotFoundError: If the static library cannot be found.
    """
    return _locate_static_lib(name, current_platform())


def _locate_static_lib(name: str, platform: Platform) -> LocatedStaticLib:
    """Search for *name* as :func:`locate_static_lib` documents, targeting *platform*."""
    supported = ", ".join(_supported_static_libs(platform))
    if name not in _STATIC_LIBS_INFO:
        raise ValueError(f"Unknown static library: '{name}'. Supported: {supported}")
    info = _STATIC_LIBS_INFO[name].get(platform)
    if info is None:
        raise ValueError(
            f"Static library {name!r} is known but not available on {platform.display_name}. Supported: {supported}"
        )
    filename = platform.static_lib_filename_format.format(name=name)

    abs_path, found_via = locate_file(
        filename,
        site_packages_dirs=info["site_packages_dirs"],
        conda_rel_paths=info["conda_rel_paths"],
        ctk_rel_paths=info["ctk_rel_paths"],
        platform=platform,
        not_found_error=StaticLibNotFoundError,
    )
    return LocatedStaticLib(name=name, abs_path=abs_path, filename=filename, found_via=found_via)


@functools.cache
def find_static_lib(name: str) -> str:
    """Find the resolved absolute path to a static library.

    Raises:
        ValueError: If ``name`` is not a static library supported on this platform.
        StaticLibNotFoundError: If the static library cannot be found.

    Windows on ARM (WoA) Note:
        On Windows, this API aims to return the path to a static library whose
        architecture matches the Python interpreter architecture. For example,
        x64 Python running on an Arm64 machine targets the x64 library, while
        native Arm64 Python targets the Arm64 library. This differs from
        ``find_nvidia_binary_utility``, which targets the native machine
        architecture when selecting architecture-specific executables.
    """
    return locate_static_lib(name).abs_path
