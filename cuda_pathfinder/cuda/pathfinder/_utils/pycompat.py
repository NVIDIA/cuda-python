# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python-version compatibility helpers for search code (filesystem predicates).

``os.path.isfile()`` and ``os.path.isdir()`` return ``False`` for a path that
cannot be examined. ``Path.is_file()`` and ``Path.is_dir()`` do the same from
Python 3.14, but before that they raise ``PermissionError`` (and other
``OSError`` subclasses) for some paths. A search that probes several candidate
locations must move on to the next one, so it uses these helpers, which behave
like ``os.path`` on every supported version.
"""

from pathlib import Path


def is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False
