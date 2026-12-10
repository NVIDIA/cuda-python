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
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from cuda.pathfinder._utils import windows_arch


@dataclass(frozen=True, slots=True)
class LibFileCheck:
    """An extra test that a library file must pass, and how a miss is worded."""

    accepts: Callable[[str], bool]
    #: Takes ``lib``: the wording that names the library.
    miss_format: str


def _accept_any_file(_path: str) -> bool:
    return True


#: No extra test: any file with the right name is accepted.
ANY_LIB_FILE = LibFileCheck(accepts=_accept_any_file, miss_format="No such file: {lib}")


def _windows_arch_check(arch: str) -> LibFileCheck:
    return LibFileCheck(
        # Looked up at call time, so a test can replace the function.
        accepts=lambda path: windows_arch.windows_pe_matches_arch(path, arch),
        miss_format=f"No {arch}-compatible PE file: {{lib}}",
    )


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
    #: Whether conda keeps CUDA Toolkit headers under ``targets/<arch>/include``.
    conda_ctk_headers_in_targets: bool
    #: How a not-found message names a dynamic library; takes ``name`` and ``filenames``.
    lib_searched_for_format: str
    #: Tells whether a library file is built for this platform's architecture.
    #: Applied to the libraries whose catalog entry asks for it.
    lib_arch_check: LibFileCheck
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

    def conda_root(self, conda_prefix: str) -> str:
        """Return the directory in a conda environment that holds ``bin``, ``lib`` and ``include``."""
        return os.path.join(conda_prefix, *self.conda_root_parts)


LINUX = Platform(
    os="linux",
    display_name="Linux",
    conda_root_parts=(),
    conda_ctk_headers_in_targets=True,
    lib_searched_for_format="{filenames}",
    lib_arch_check=ANY_LIB_FILE,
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
    conda_ctk_headers_in_targets=False,
    lib_searched_for_format="known {name} DLL",
    lib_arch_check=_windows_arch_check("x64"),
    ctk_bin_subdirs=(("bin", "x64"), ("bin", "x86_64"), ("bin",)),
    executable_suffixes=(".exe", ".bat", ".cmd"),
    default_executable_suffix=".exe",
    executables_need_execute_bit=False,
)
WINDOWS_ARM64 = dataclasses.replace(WINDOWS_X64, windows_arch="arm64", lib_arch_check=_windows_arch_check("arm64"))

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
