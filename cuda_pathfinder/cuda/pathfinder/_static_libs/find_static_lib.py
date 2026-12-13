# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from cuda.pathfinder._static_libs.locate_file import locate_file
from cuda.pathfinder._utils.platform_aware import IS_WINDOWS
from cuda.pathfinder._utils.windows_arch import windows_python_arch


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


def _cuda_runtime_static_lib_info(stem: str) -> _StaticLibInfo:
    if not IS_WINDOWS:
        return {
            "filename": f"lib{stem}.a",
            "ctk_rel_paths": ("lib64", "lib"),
            "conda_rel_paths": ("lib",),
            "site_packages_dirs": ("nvidia/cu13/lib", "nvidia/cuda_runtime/lib"),
        }

    arch_dir = windows_python_arch()
    component_wheel_dirs = ("nvidia/cuda_runtime/lib/x64",) if arch_dir == "x64" else ()
    conda_fallback_dirs = ("lib",) if arch_dir == "x64" else ()
    return {
        "filename": f"{stem}.lib",
        "ctk_rel_paths": (str(Path("lib", arch_dir)),),
        "conda_rel_paths": (str(Path("lib", arch_dir)), *conda_fallback_dirs),
        "site_packages_dirs": (f"nvidia/cu13/lib/{arch_dir}", *component_wheel_dirs),
    }


def _cufft_static_info() -> _StaticLibInfo:
    machine = platform.machine()
    # conda-forge installs the archive only under targets/<triple>/lib, with no
    # lib/ symlink, and names the aarch64 triple "sbsa-linux".
    conda_target = "sbsa-linux" if machine == "aarch64" else f"{machine}-linux"
    return {
        "filename": "libcufft_static.a",
        "ctk_rel_paths": ("lib64", "lib"),
        "conda_rel_paths": (f"targets/{conda_target}/lib",),
        # No cuFFT wheel ships the static library.
        "site_packages_dirs": (),
    }


_SUPPORTED_STATIC_LIBS_INFO: dict[str, _StaticLibInfo] = {
    "cudadevrt": _cuda_runtime_static_lib_info("cudadevrt"),
    "cudart_static": _cuda_runtime_static_lib_info("cudart_static"),
}
# cuFFT does not ship a static library on Windows.
if not IS_WINDOWS:
    _SUPPORTED_STATIC_LIBS_INFO["cufft_static"] = _cufft_static_info()

SUPPORTED_STATIC_LIBS: tuple[str, ...] = tuple(sorted(_SUPPORTED_STATIC_LIBS_INFO.keys()))


def locate_static_lib(name: str) -> LocatedStaticLib:
    """Locate a static library by name, returning its resolved absolute path.

    Raises:
        ValueError: If ``name`` is not a supported static library.
        StaticLibNotFoundError: If the static library cannot be found.
    """
    if name not in _SUPPORTED_STATIC_LIBS_INFO:
        raise ValueError(f"Unknown static library: '{name}'. Supported: {', '.join(SUPPORTED_STATIC_LIBS)}")
    info = _SUPPORTED_STATIC_LIBS_INFO[name]
    filename = info["filename"]

    abs_path, found_via = locate_file(
        filename,
        site_packages_dirs=info["site_packages_dirs"],
        conda_rel_paths=info["conda_rel_paths"],
        ctk_rel_paths=info["ctk_rel_paths"],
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
