# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The platform that a search targets.

:class:`Platform` names one supported platform. :func:`current_platform`
returns the one this process runs on.
"""

import dataclasses
import sys
from dataclasses import dataclass
from typing import Literal

from cuda.pathfinder._utils import windows_arch


@dataclass(frozen=True, slots=True, kw_only=True)
class Platform:
    """One supported platform."""

    os: Literal["linux", "windows"]
    #: Architecture of the Python process on Windows, not of the machine:
    #: ``"x64"`` or ``"arm64"``. ``None`` on Linux.
    windows_arch: Literal["x64", "arm64"] | None = None

    def __post_init__(self) -> None:
        if (self.os == "windows") != (self.windows_arch is not None):
            raise ValueError(f"windows_arch is required on Windows and only there: {self!r}")


LINUX = Platform(os="linux")
WINDOWS_X64 = Platform(os="windows", windows_arch="x64")
WINDOWS_ARM64 = dataclasses.replace(WINDOWS_X64, windows_arch="arm64")

#: The Windows platform for each Python process architecture.
WINDOWS_PLATFORM_BY_ARCH = {"x64": WINDOWS_X64, "arm64": WINDOWS_ARM64}


def _detect_current_platform() -> Platform:
    if sys.platform != "win32":
        return LINUX
    return WINDOWS_PLATFORM_BY_ARCH[windows_arch.windows_python_arch()]


# Detected at import, so an unsupported Windows Python fails when the package loads.
_CURRENT_PLATFORM = _detect_current_platform()


def current_platform() -> Platform:
    """Return the platform this process runs on."""
    return _CURRENT_PLATFORM


# Older flags, derived from the platform.
IS_WINDOWS = _CURRENT_PLATFORM.os == "windows"
# These describe the Python process ABI, not the Windows host architecture.
IS_WINDOWS_X64 = _CURRENT_PLATFORM is WINDOWS_X64
IS_WINDOWS_ARM64 = _CURRENT_PLATFORM is WINDOWS_ARM64
