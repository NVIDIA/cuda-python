# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-header descriptor, registry, and platform-aware accessors.

The canonical authored data lives in :mod:`header_descriptor_catalog`. This
module provides a name-keyed registry and platform-dispatch helpers consumed
by the runtime search path — keeping the search code itself platform-agnostic.
"""

from __future__ import annotations

import glob
import os
import sysconfig
from pathlib import Path
from typing import TypeAlias

from cuda.pathfinder._headers.header_descriptor_catalog import (
    HEADER_DESCRIPTOR_CATALOG,
    HeaderDescriptorSpec,
)
from cuda.pathfinder._utils.platform_aware import Platform
from cuda.pathfinder._utils.pycompat import is_dir

HeaderDescriptor: TypeAlias = HeaderDescriptorSpec

#: Canonical registry of all known header libraries.
HEADER_DESCRIPTORS: dict[str, HeaderDescriptor] = {desc.name: desc for desc in HEADER_DESCRIPTOR_CATALOG}


def platform_include_subdirs(desc: HeaderDescriptor, platform: Platform) -> tuple[str, ...]:
    """Return the include subdirectories to check on *platform*, in order."""
    return desc.on(platform).include_subdirs


def system_install_dir_patterns(desc: HeaderDescriptor, platform: Platform) -> tuple[str, ...]:
    """Return the expanded system include-directory patterns for *platform*."""
    rules = desc.on(platform)
    patterns: list[str] = []
    if rules.use_multiarch_include_dir:
        multiarch = sysconfig.get_config_var("MULTIARCH")
        if isinstance(multiarch, str) and multiarch:
            patterns.append(str(Path("/usr/include", multiarch)))
    patterns.extend(os.path.expandvars(pattern) for pattern in rules.system_install_dirs)
    return tuple(patterns)


def resolve_conda_anchor(desc: HeaderDescriptor, conda_prefix: str, platform: Platform) -> Path | None:
    """Resolve the conda anchor point for header search on *platform*.

    Returns the directory that ``_locate_in_anchor_layout`` should use as
    *anchor_point*, or ``None`` if the conda layout is not usable.
    """
    if desc.conda_targets_layout and platform.conda_ctk_headers_in_targets:
        targets_include_path = list(map(Path, glob.glob(str(Path(conda_prefix, "targets", "*", "include")))))
        if len(targets_include_path) != 1:
            return None
        return targets_include_path[0].parent
    anchor = platform.conda_root(conda_prefix)
    if is_dir(anchor):
        return anchor
    return None
