# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The platform that a search targets.

:class:`Platform` describes one supported platform. Code that needs to know
the platform takes one as an argument instead of reading ``sys.platform``:
production passes :func:`current_platform`, and a test passes any platform it
likes, so Windows rules can be tested on Linux.
"""

import dataclasses
import sys
from dataclasses import dataclass
from typing import Literal

from cuda.pathfinder._utils import windows_arch

OsName = Literal["linux", "windows"]
WindowsArch = Literal["x64", "arm64"]


IS_WINDOWS = sys.platform == "win32"
_WINDOWS_PYTHON_ARCH: str | None

if IS_WINDOWS:
    from cuda.pathfinder._utils.windows_arch import windows_python_arch

    _WINDOWS_PYTHON_ARCH = windows_python_arch()
else:
    _WINDOWS_PYTHON_ARCH = None

# These describe the Python process ABI, not the Windows host architecture.
IS_WINDOWS_X64 = _WINDOWS_PYTHON_ARCH == "x64"
IS_WINDOWS_ARM64 = _WINDOWS_PYTHON_ARCH == "arm64"


@dataclass(frozen=True, slots=True, kw_only=True)
class Platform:
    """One supported platform.

    A rule that differs between platforms is a field here, so code reads the
    field instead of branching on the OS.
    """

    os: OsName
    #: Architecture of the Python process on Windows, not of the machine:
    #: ``"x64"`` or ``"arm64"``. ``None`` on Linux.
    windows_arch: WindowsArch | None = None

    def __post_init__(self) -> None:
        if (self.os == "windows") != (self.windows_arch is not None):
            raise ValueError(f"windows_arch is required on Windows and only there: {self!r}")


LINUX = Platform(
    os="linux",
)
WINDOWS_X64 = Platform(
    os="windows",
    windows_arch="x64",
)
WINDOWS_ARM64 = dataclasses.replace(
    WINDOWS_X64,
    windows_arch="arm64",
)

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
