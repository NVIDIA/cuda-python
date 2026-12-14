# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
from dataclasses import dataclass
from typing import TypedDict

from cuda.pathfinder._static_libs.locate_file import locate_file
from cuda.pathfinder._utils.errors import PathfinderError, UnknownNameError
from cuda.pathfinder._utils.platform_aware import OsName, Platform, current_platform


class _UnknownBitcodeLibError(UnknownNameError, ValueError):
    """An unknown bitcode library name; a ``ValueError``, as before :class:`UnknownNameError` existed."""


class BitcodeLibNotFoundError(PathfinderError, RuntimeError):
    """Raised when a bitcode library cannot be found."""


@dataclass(frozen=True)
class LocatedBitcodeLib:
    """Information about a located bitcode library."""

    name: str
    abs_path: str
    filename: str
    found_via: str


class _BitcodeLibInfo(TypedDict):
    """Bitcode-library metadata with ordered alternatives searched first-to-last."""

    filename: str
    rel_path: str
    site_packages_dirs: tuple[str, ...]
    available_on: tuple[OsName, ...]


_SUPPORTED_BITCODE_LIBS_INFO: dict[str, _BitcodeLibInfo] = {
    "device": {
        "filename": "libdevice.10.bc",
        "rel_path": "nvvm/libdevice",
        "site_packages_dirs": (
            "nvidia/cu13/nvvm/libdevice",
            "nvidia/cuda_nvcc/nvvm/libdevice",
        ),
        "available_on": ("linux", "windows"),
    },
    "nccl_device": {
        "filename": "libnccl_device.bc",
        "rel_path": "lib",
        "site_packages_dirs": ("nvidia/nccl/lib",),
        "available_on": ("linux",),
    },
    "nvshmem_device": {
        "filename": "libnvshmem_device.bc",
        "rel_path": "lib",
        "site_packages_dirs": ("nvidia/nvshmem/lib",),
        "available_on": ("linux",),
    },
}


def _supported_bitcode_libs(platform: Platform) -> tuple[str, ...]:
    return tuple(
        sorted(name for name, info in _SUPPORTED_BITCODE_LIBS_INFO.items() if platform.os in info["available_on"])
    )


# Public API: just the supported library names
SUPPORTED_BITCODE_LIBS: tuple[str, ...] = _supported_bitcode_libs(current_platform())


def locate_bitcode_lib(name: str) -> LocatedBitcodeLib:
    """Locate a bitcode library by name, returning its resolved absolute path.

    Raises:
        UnknownNameError: If ``name`` is not a supported bitcode library. The error is also a ``ValueError``.
        BitcodeLibNotFoundError: If the bitcode library cannot be found.
    """
    return _locate_bitcode_lib(name, current_platform())


def _locate_bitcode_lib(name: str, platform: Platform) -> LocatedBitcodeLib:
    """Search for *name* as :func:`locate_bitcode_lib` documents, targeting *platform*."""
    if name not in _SUPPORTED_BITCODE_LIBS_INFO:
        raise _UnknownBitcodeLibError(
            f"Unknown bitcode library: '{name}'. Supported: {', '.join(_supported_bitcode_libs(platform))}"
        )
    info = _SUPPORTED_BITCODE_LIBS_INFO[name]
    filename = info["filename"]
    rel_paths = (info["rel_path"],)

    abs_path, found_via = locate_file(
        filename,
        site_packages_dirs=info["site_packages_dirs"],
        conda_rel_paths=rel_paths,
        ctk_rel_paths=rel_paths,
        platform=platform,
        not_found_error=BitcodeLibNotFoundError,
    )
    return LocatedBitcodeLib(name=name, abs_path=abs_path, filename=filename, found_via=found_via)


@functools.cache
def find_bitcode_lib(name: str) -> str:
    """Find the resolved absolute path to a bitcode library.

    Raises:
        UnknownNameError: If ``name`` is not a supported bitcode library. The error is also a ``ValueError``.
        BitcodeLibNotFoundError: If the bitcode library cannot be found.
    """
    return locate_bitcode_lib(name).abs_path
