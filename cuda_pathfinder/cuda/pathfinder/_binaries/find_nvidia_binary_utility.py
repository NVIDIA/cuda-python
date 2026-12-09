# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cuda.pathfinder._binaries import supported_nvidia_binaries, windows_nsight
from cuda.pathfinder._dynamic_libs.canary_probe import resolve_ctk_root_via_canary
from cuda.pathfinder._utils.ctk_root_canary import CTK_ROOT_CANARY_ANCHOR_LIBNAMES
from cuda.pathfinder._utils.env_vars import get_cuda_path_or_home
from cuda.pathfinder._utils.find_sub_dirs import find_sub_dirs_all_sitepackages
from cuda.pathfinder._utils.platform_aware import Platform, current_platform

from .._utils.resolve_path import resolve_path


class UnsupportedBinaryError(Exception):
    def __init__(self, utility: str) -> None:
        super().__init__(utility)
        self.utility = utility

    def __str__(self) -> str:
        supported_utilities = ", ".join(supported_nvidia_binaries.SUPPORTED_BINARIES)
        return f"Binary '{self.utility}' is not supported. Supported utilities are: {supported_utilities}"


def _normalize_utility_name(utility_name: str, platform: Platform) -> str:
    """Add the platform's executable suffix unless the name already has one."""
    if utility_name.lower().endswith(platform.executable_suffixes):
        return utility_name
    return utility_name + platform.default_executable_suffix


def _is_executable_candidate(path: str, platform: Platform) -> bool:
    if not os.path.isfile(path):
        return False
    return not platform.executables_need_execute_bit or os.access(path, os.X_OK)


def _ctk_bin_subdirs(root: str, platform: Platform) -> list[str]:
    return [os.path.join(root, *parts) for parts in platform.ctk_bin_subdirs]


def _resolve_candidate_paths(candidates: Iterable[str], platform: Platform) -> str | None:
    """Return the first executable candidate, preserving candidate order."""
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _is_executable_candidate(candidate, platform):
            return resolve_path(candidate)
    return None


@dataclass(frozen=True)
class _UtilityRules:
    """How the search for one utility differs from the default on one OS."""

    #: File names tried before the default name in the wheel and conda directories.
    names_tried_first: tuple[str, ...] = ()
    #: Candidate paths of a standalone install. When set, the search ends with them.
    #: This step reads the running machine (registry, machine architecture), not the Platform.
    standalone_candidates: Callable[[], Iterable[str]] | None = None
    #: Paths under a CUDA Toolkit root. When set, they replace the search of its bin directories.
    ctk_rel_paths: tuple[tuple[str, ...], ...] = ()


_DEFAULT_RULES = _UtilityRules()

# Keyed by (Platform.os, utility name). The lambdas look the function up at call time.
_UTILITY_RULES: dict[tuple[str, str], _UtilityRules] = {
    ("windows", "compute-sanitizer"): _UtilityRules(
        names_tried_first=("compute-sanitizer.bat",),
        ctk_rel_paths=(("bin", "compute-sanitizer.bat"), ("compute-sanitizer", "compute-sanitizer.exe")),
    ),
    ("windows", "ncu"): _UtilityRules(
        names_tried_first=("ncu.bat",),
        standalone_candidates=lambda: windows_nsight.ncu_candidate_paths(),
    ),
    ("windows", "nsys"): _UtilityRules(standalone_candidates=lambda: windows_nsight.nsys_candidate_paths()),
}


def _find_in_ctk_root(ctk_root: str, normalized_name: str, rules: _UtilityRules, platform: Platform) -> str | None:
    if rules.ctk_rel_paths:
        return _resolve_candidate_paths((os.path.join(ctk_root, *parts) for parts in rules.ctk_rel_paths), platform)
    return _resolve_names_in_trusted_dirs((normalized_name,), _ctk_bin_subdirs(ctk_root, platform), platform)


def _resolve_ctk_root_via_canary() -> str | None:
    ctk_root: str | None = resolve_ctk_root_via_canary(CTK_ROOT_CANARY_ANCHOR_LIBNAMES[0])
    return ctk_root


def _resolve_names_in_trusted_dirs(candidate_names: tuple[str, ...], dirs: list[str], platform: Platform) -> str | None:
    """Resolve ordered candidate names within each trusted directory."""
    seen: set[str] = set()
    for directory in dirs:
        if directory in seen:
            continue
        assert directory
        seen.add(directory)
        found = _resolve_candidate_paths((os.path.join(directory, name) for name in candidate_names), platform)
        if found is not None:
            return found
    return None


@functools.cache
def find_nvidia_binary_utility(utility_name: str) -> str | None:
    """Locate a CUDA binary utility executable.

    Args:
        utility_name (str): The name of the binary utility to find
            (e.g., ``"nvdisasm"``, ``"cuobjdump"``). On Windows, the ``.exe``
            extension will be automatically appended if not present. The function
            also recognizes ``.bat`` and ``.cmd`` files on Windows.

    Returns:
        str or None: Resolved absolute path to the discovered executable, or
        ``None`` if the utility cannot be found. Symlinks and parent-directory
        components are resolved to identify the selected executable.

    Raises:
        UnsupportedBinaryError: If ``utility_name`` is not in the supported set
            (see ``SUPPORTED_BINARY_UTILITIES``).
        RuntimeError: If a native Windows architecture needed for an
            architecture-specific utility layout cannot be determined, or an
            installed Nsight product has incomplete or invalid registry data.

    Windows on ARM (WoA) Note:
        Binary utilities execute in separate processes and do not need to match
        the Python process architecture. When choosing among architecture-specific
        Windows layouts, this API deliberately targets the native machine
        architecture rather than the Python interpreter architecture. For
        example, standalone ``nsys`` and ``ncu`` discovery under x64 Python on an
        Arm64 machine selects the Arm64 target. This differs from
        ``load_nvidia_dynamic_lib`` and ``find_static_lib``, which target the
        Python interpreter architecture.

    Search order:
        1. **NVIDIA Python wheels**

           - Scan installed distributions (``site-packages``) for binary layouts
             shipped in NVIDIA wheels (e.g., ``cuda-nvcc``).

        2. **Conda environments**

           - Check Conda-style installation prefixes via ``CONDA_PREFIX``
             environment variable, which use platform-specific bin directory
             layouts (``Library/bin`` on Windows, ``bin`` on Linux).

        3. **Library-specific standalone installations**

           - Search the installation paths for the CUDA Toolkit, Nsight Systems,
             and Nsight Compute.

           3.1. **Nsight installations**: On Windows, locate Nsight Systems and
                Nsight Compute from their installer registry entries. Select
                architecture-specific binaries using the native machine
                architecture, independent of Python. Lookup of the standalone
                ``nsys`` and ``ncu`` CLIs is terminal; a miss does not fall
                through to CUDA Toolkit locations.

           3.2. **CUDA Toolkit installation**: Use ``CUDA_PATH`` or ``CUDA_HOME``
                (in that order), searching ``bin/x64``, ``bin/x86_64``, and
                ``bin`` subdirectories on Windows, or just ``bin`` on Linux.

        4. **CTK-root canary fallback**

           - For utilities that reach this step after the earlier searches miss,
             resolve the ``cudart`` library through the OS dynamic loader, derive
             the CUDA Toolkit root from it, and search that root's bin layout.

    Note:
        Results are cached using ``@functools.cache`` for performance. The cache
        persists for the lifetime of the process.

        On Windows, the search looks for ``<utility_name>.exe``. For
        ``compute-sanitizer`` and ``ncu`` it tries ``<utility_name>.bat``
        first. On Unix-like systems, a file counts only if it has the
        ``X_OK`` (execute) permission bit.

        Lookup is restricted to the trusted directories and the canary-derived
        CTK root listed above.

    Example:
        >>> from cuda.pathfinder import find_nvidia_binary_utility
        >>> nvdisasm = find_nvidia_binary_utility("nvdisasm")
        >>> if nvdisasm:
        ...     print(f"Found nvdisasm at: {nvdisasm}")
    """
    return _find_binary_utility(utility_name, current_platform())


def _find_binary_utility(utility_name: str, platform: Platform) -> str | None:
    """Search for *utility_name* as :func:`find_nvidia_binary_utility` documents, targeting *platform*.

    The standalone Nsight step is the exception: it always reads the running machine.
    """
    if utility_name not in supported_nvidia_binaries.SUPPORTED_BINARIES:
        raise UnsupportedBinaryError(utility_name)

    # 1. Search in site-packages (NVIDIA wheels)
    candidate_dirs = supported_nvidia_binaries.SITE_PACKAGES_BINDIRS.get(utility_name, ())
    dirs = []

    for sub_dir in candidate_dirs:
        dirs.extend(find_sub_dirs_all_sitepackages(sub_dir.split(os.sep)))

    # 2. Search in Conda environment
    if (conda_prefix := os.environ.get("CONDA_PREFIX")) is not None:
        dirs.append(os.path.join(platform.conda_root(conda_prefix), "bin"))

    rules = _UTILITY_RULES.get((platform.os, utility_name), _DEFAULT_RULES)
    normalized_name = _normalize_utility_name(utility_name, platform)
    found = _resolve_names_in_trusted_dirs((*rules.names_tried_first, normalized_name), dirs, platform)
    if found is not None:
        return found

    # 3. Search library-specific standalone installations.
    # 3.1. Standalone Nsight CLI lookup is terminal; CTK does not contain nsys/ncu.
    if rules.standalone_candidates is not None:
        return _resolve_candidate_paths(rules.standalone_candidates(), platform)

    # 3.2. Search in CUDA Toolkit (CUDA_PATH/CUDA_HOME).
    if (cuda_path := get_cuda_path_or_home()) is not None:
        found = _find_in_ctk_root(cuda_path, normalized_name, rules, platform)
        if found is not None:
            return found

    # 4. CTK-root canary fallback.
    ctk_root = _resolve_ctk_root_via_canary()
    if ctk_root is not None:
        return _find_in_ctk_root(ctk_root, normalized_name, rules, platform)
    return None
