# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The platform that a search targets.

Search code takes a :class:`Platform` as an argument instead of reading
``sys.platform``. Production passes :func:`current_platform`. A test passes
any platform it likes, so Windows search rules can be tested on Linux.
"""

import os
import sys
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Platform:
    os: Literal["linux", "windows"]
    #: Architecture of the Python process on Windows, not of the machine:
    #: ``"x64"`` or ``"arm64"``. ``None`` on Linux.
    windows_arch: Literal["x64", "arm64"] | None = None

    def __post_init__(self) -> None:
        if (self.os == "windows") != (self.windows_arch is not None):
            raise ValueError(f"windows_arch is required on Windows and only there: {self!r}")

    @property
    def is_windows(self) -> bool:
        return self.os == "windows"

    def conda_root(self, conda_prefix: str) -> str:
        """Return the directory in a conda environment that holds ``bin``, ``lib`` and ``include``."""
        return os.path.join(conda_prefix, "Library") if self.is_windows else conda_prefix


LINUX = Platform("linux")
WINDOWS_X64 = Platform("windows", "x64")
WINDOWS_ARM64 = Platform("windows", "arm64")


def _detect_current_platform() -> Platform:
    if sys.platform != "win32":
        return LINUX
    from cuda.pathfinder._utils.windows_arch import windows_python_arch

    return WINDOWS_X64 if windows_python_arch() == "x64" else WINDOWS_ARM64


# Detected at import, so an unsupported Windows Python fails when the package loads.
_CURRENT_PLATFORM = _detect_current_platform()


def current_platform() -> Platform:
    """Return the platform this process runs on."""
    return _CURRENT_PLATFORM


# For tests and for code that calls the operating system. Search code takes a Platform.
IS_WINDOWS = _CURRENT_PLATFORM.is_windows
