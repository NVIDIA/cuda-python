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

    filename: str
    ctk_rel_paths: tuple[str, ...]
    conda_rel_paths: tuple[str, ...]
    site_packages_dirs: tuple[str, ...]


def _key(platform: Platform) -> tuple[str, str | None]:
    """Identify *platform* by OS and architecture, whatever its other fields hold."""
    return (platform.os, platform.windows_arch)


_CUDADEVRT_INFO: dict[tuple[str, str | None], _StaticLibInfo] = {
    _key(LINUX): {
        "filename": "libcudadevrt.a",
        "ctk_rel_paths": ("lib64", "lib"),
        "conda_rel_paths": ("lib",),
        "site_packages_dirs": ("nvidia/cu13/lib", "nvidia/cuda_runtime/lib"),
    },
    _key(WINDOWS_X64): {
        "filename": "cudadevrt.lib",
        "ctk_rel_paths": (str(Path("lib", "x64")),),
        "conda_rel_paths": (str(Path("lib", "x64")), "lib"),
        "site_packages_dirs": ("nvidia/cu13/lib/x64", "nvidia/cuda_runtime/lib/x64"),
    },
    _key(WINDOWS_ARM64): {
        "filename": "cudadevrt.lib",
        "ctk_rel_paths": (str(Path("lib", "arm64")),),
        "conda_rel_paths": (str(Path("lib", "arm64")),),
        "site_packages_dirs": ("nvidia/cu13/lib/arm64",),
    },
}

_STATIC_LIBS_INFO: dict[str, dict[tuple[str, str | None], _StaticLibInfo]] = {
    "cudadevrt": _CUDADEVRT_INFO,
}

SUPPORTED_STATIC_LIBS: tuple[str, ...] = tuple(sorted(_STATIC_LIBS_INFO.keys()))


def locate_static_lib(name: str) -> LocatedStaticLib:
    """Locate a static library by name, returning its resolved absolute path.

    Raises:
        ValueError: If ``name`` is not a supported static library.
        StaticLibNotFoundError: If the static library cannot be found.
    """
    return _locate_static_lib(name, current_platform())


def _locate_static_lib(name: str, platform: Platform) -> LocatedStaticLib:
    """Search for *name* as :func:`locate_static_lib` documents, targeting *platform*."""
    if name not in _STATIC_LIBS_INFO:
        raise ValueError(f"Unknown static library: '{name}'. Supported: {', '.join(SUPPORTED_STATIC_LIBS)}")
    info = _STATIC_LIBS_INFO[name][_key(platform)]
    filename = info["filename"]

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
        ValueError: If ``name`` is not a supported static library.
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
