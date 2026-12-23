# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import site
import sys
from collections.abc import Sequence
from pathlib import Path

from cuda.pathfinder._utils.pycompat import is_dir


@functools.cache
def find_sub_dirs_cached(parent_dirs: Sequence[str], sub_dirs: Sequence[str]) -> list[Path]:
    """Return ``parent_dir/<sub_dirs>`` for each parent directory that has it, in parent order."""
    candidates = (Path(parent_dir, *sub_dirs) for parent_dir in parent_dirs)
    return [path for path in candidates if is_dir(path)]


def find_sub_dirs(parent_dirs: Sequence[str], sub_dirs: Sequence[str]) -> list[Path]:
    return find_sub_dirs_cached(tuple(parent_dirs), tuple(sub_dirs))


def find_sub_dirs_all_sitepackages(sub_dirs: Sequence[str]) -> list[Path]:
    parent_dirs = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        user_site = site.getusersitepackages()
        if user_site:
            # Determine insertion index based on whether we're in a virtual environment (fixes #1716):
            # - In venv (PEP 405): venv site-packages should come first, then user-site-packages,
            #   then system site-packages. Insert at index 1 (after venv, before system).
            # - Not in venv (PEP 370): user-site-packages should come before system site-packages.
            #   Insert at index 0.
            # Detect venv by checking if sys.prefix differs from sys.base_prefix
            insert_idx = 1 if sys.prefix != sys.base_prefix else 0
            parent_dirs.insert(insert_idx, user_site)
    return find_sub_dirs(parent_dirs, sub_dirs)
