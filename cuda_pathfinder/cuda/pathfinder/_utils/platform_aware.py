# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The platform that a search targets.

:class:`Platform` describes one supported platform. Code that needs to know
the platform takes one as an argument instead of reading ``sys.platform``:
production passes :func:`current_platform`, and a test passes any platform it
likes, so Windows rules can be tested on Linux.
"""

import dataclasses
import os
import sys
from collections.abc import Callable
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
    #: Name of the OS in messages.
    display_name: str
    #: Path from a conda prefix to the directory that holds ``bin``, ``lib`` and ``include``.
    conda_root_parts: tuple[str, ...]
    #: Whether conda keeps CUDA Toolkit headers under ``targets/<arch>/include``.
    conda_ctk_headers_in_targets: bool
    #: How a not-found message names a dynamic library; takes ``name`` and ``filenames``.
    lib_searched_for_format: str
    #: Tests that a library file is built for this platform's architecture.
    #: Applied to the libraries whose catalog entry asks for them.
    lib_arch_checks: tuple[Callable[[str], bool], ...] = ()
    #: The not-found message when ``lib_arch_checks`` applied; takes ``lib``.
    lib_arch_miss_format: str = ""
    #: Directories under a CUDA Toolkit root that hold binary utilities, in search order.
    ctk_bin_subdirs: tuple[tuple[str, ...], ...]
    #: Added to a utility name to get its file name.
    executable_suffix: str
    #: Whether a file must have the execute permission bit to count as a utility.
    executables_need_execute_bit: bool

    def __post_init__(self) -> None:
        if (self.os == "windows") != (self.windows_arch is not None):
            raise ValueError(f"windows_arch is required on Windows and only there: {self!r}")

    def conda_root(self, conda_prefix: str) -> str:
        """Return the directory in a conda environment that holds ``bin``, ``lib`` and ``include``."""
        return os.path.join(conda_prefix, *self.conda_root_parts)


LINUX = Platform(
    os="linux",
    display_name="Linux",
    conda_root_parts=(),
    conda_ctk_headers_in_targets=True,
    lib_searched_for_format="{filenames}",
    ctk_bin_subdirs=(("bin",),),
    executable_suffix="",
    executables_need_execute_bit=True,
)
WINDOWS_X64 = Platform(
    os="windows",
    windows_arch="x64",
    display_name="Windows",
    conda_root_parts=("Library",),
    conda_ctk_headers_in_targets=False,
    lib_searched_for_format="known {name} DLL",
    # The function is looked up at call time, so a test can replace it.
    lib_arch_checks=(lambda path: windows_arch.windows_pe_matches_arch(path, "x64"),),
    lib_arch_miss_format="No x64-compatible PE file: {lib}",
    ctk_bin_subdirs=(("bin", "x64"), ("bin", "x86_64"), ("bin",)),
    executable_suffix=".exe",
    executables_need_execute_bit=False,
)
WINDOWS_ARM64 = dataclasses.replace(
    WINDOWS_X64,
    windows_arch="arm64",
    lib_arch_checks=(lambda path: windows_arch.windows_pe_matches_arch(path, "arm64"),),
    lib_arch_miss_format="No arm64-compatible PE file: {lib}",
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
