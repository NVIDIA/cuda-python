# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Library-name sets derived from the authored descriptor catalog.

The canonical data entry point is :mod:`descriptor_catalog`. This module
derives the name sets from it.
"""

from __future__ import annotations

from cuda.pathfinder._dynamic_libs.descriptor_catalog import DESCRIPTOR_CATALOG
from cuda.pathfinder._utils.platform_aware import LINUX, WINDOWS_ARM64, WINDOWS_X64, Platform, current_platform

_CTK_DESCRIPTORS = tuple(desc for desc in DESCRIPTOR_CATALOG if desc.packaged_with == "ctk")


def available_libnames(platform: Platform) -> frozenset[str]:
    """Every library name (CTK, third-party, driver) that *platform* can load."""
    return frozenset(desc.name for desc in DESCRIPTOR_CATALOG if desc.on(platform).is_available)


SUPPORTED_LIBNAMES_COMMON = tuple(desc.name for desc in _CTK_DESCRIPTORS if desc.linux.sonames and desc.windows.dlls)
SUPPORTED_LIBNAMES_LINUX_ONLY = tuple(
    desc.name for desc in _CTK_DESCRIPTORS if desc.linux.sonames and not desc.windows.dlls
)
SUPPORTED_LIBNAMES_LINUX = SUPPORTED_LIBNAMES_COMMON + SUPPORTED_LIBNAMES_LINUX_ONLY
SUPPORTED_LIBNAMES_WINDOWS_X64 = tuple(desc.name for desc in _CTK_DESCRIPTORS if desc.on(WINDOWS_X64).is_available)
SUPPORTED_LIBNAMES_WINDOWS_ARM64 = tuple(desc.name for desc in _CTK_DESCRIPTORS if desc.on(WINDOWS_ARM64).is_available)

_SUPPORTED_LIBNAMES_BY_PLATFORM = {
    LINUX: SUPPORTED_LIBNAMES_LINUX,
    WINDOWS_X64: SUPPORTED_LIBNAMES_WINDOWS_X64,
    WINDOWS_ARM64: SUPPORTED_LIBNAMES_WINDOWS_ARM64,
}

ALL_AVAILABLE_LIBNAMES = available_libnames(current_platform())
SUPPORTED_LIBNAMES = _SUPPORTED_LIBNAMES_BY_PLATFORM[current_platform()]
