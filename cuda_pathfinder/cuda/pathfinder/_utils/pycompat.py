# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python-version compatibility helpers for search code (filesystem predicates).

Before Python 3.14, ``Path.is_file()``, ``Path.is_dir()`` and ``Path.exists()``
raise ``PermissionError`` when a path cannot be examined, where ``os.path.isfile()``
and friends return ``False``. A search that probes several candidate locations
must move on to the next one, so it uses these instead. Only ``PermissionError``
is absorbed; any other ``OSError`` still propagates.
"""

from pathlib import Path


def is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except PermissionError:
        return False


def is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except PermissionError:
        return False


def exists(path: Path) -> bool:
    try:
        return path.exists()
    except PermissionError:
        return False
