# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The platform that a search targets.

Search code takes a :class:`Platform` as an argument instead of reading
``sys.platform``. Production passes :func:`current_platform`. A test passes
any platform it likes, so Windows search rules can be tested on Linux.
"""

import dataclasses
import os
import sys
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True, kw_only=True)
class Platform:
    """One supported platform and the search rules that differ between platforms.

    The rules are data, so search code reads a field instead of branching on the OS.
    """

    os: Literal["linux", "windows"]
    #: Architecture of the Python process on Windows, not of the machine:
    #: ``"x64"`` or ``"arm64"``. ``None`` on Linux.
    windows_arch: Literal["x64", "arm64"] | None = None
    #: Name of the OS in messages.
    display_name: str
    #: Path from a conda prefix to the directory that holds ``bin``, ``lib`` and ``include``.
    conda_root_parts: tuple[str, ...]
    #: Directories under a CUDA Toolkit root that hold binary utilities, in search order.
    ctk_bin_subdirs: tuple[tuple[str, ...], ...]
    #: A utility name that ends in one of these is used as given.
    executable_suffixes: tuple[str, ...]
    #: Added to a utility name that has none of ``executable_suffixes``.
    default_executable_suffix: str
    #: Whether a file must have the execute permission bit to count as a utility.
    executables_need_execute_bit: bool

    def __post_init__(self) -> None:
        if (self.os == "windows") != (self.windows_arch is not None):
            raise ValueError(f"windows_arch is required on Windows and only there: {self!r}")

    @property
    def is_windows(self) -> bool:
        return self.os == "windows"

    def conda_root(self, conda_prefix: str) -> str:
        """Return the directory in a conda environment that holds ``bin``, ``lib`` and ``include``."""
        return os.path.join(conda_prefix, *self.conda_root_parts)


LINUX = Platform(
    os="linux",
    display_name="Linux",
    conda_root_parts=(),
    ctk_bin_subdirs=(("bin",),),
    executable_suffixes=(),
    default_executable_suffix="",
    executables_need_execute_bit=True,
)
WINDOWS_X64 = Platform(
    os="windows",
    windows_arch="x64",
    display_name="Windows",
    conda_root_parts=("Library",),
    ctk_bin_subdirs=(("bin", "x64"), ("bin", "x86_64"), ("bin",)),
    executable_suffixes=(".exe", ".bat", ".cmd"),
    default_executable_suffix=".exe",
    executables_need_execute_bit=False,
)
WINDOWS_ARM64 = dataclasses.replace(WINDOWS_X64, windows_arch="arm64")

_WINDOWS_PLATFORMS = {"x64": WINDOWS_X64, "arm64": WINDOWS_ARM64}


def _detect_current_platform() -> Platform:
    if sys.platform != "win32":
        return LINUX
    from cuda.pathfinder._utils.windows_arch import windows_python_arch

    return _WINDOWS_PLATFORMS[windows_python_arch()]


# Detected at import, so an unsupported Windows Python fails when the package loads.
_CURRENT_PLATFORM = _detect_current_platform()


def current_platform() -> Platform:
    """Return the platform this process runs on."""
    return _CURRENT_PLATFORM


IS_WINDOWS = _CURRENT_PLATFORM.is_windows
# These describe the Python process ABI, not the Windows host architecture.
IS_WINDOWS_X64 = _CURRENT_PLATFORM == WINDOWS_X64
IS_WINDOWS_ARM64 = _CURRENT_PLATFORM == WINDOWS_ARM64
