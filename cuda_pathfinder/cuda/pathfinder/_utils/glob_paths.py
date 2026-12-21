# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Glob helpers for patterns that arrive as one absolute string."""

from pathlib import Path, PurePath


def glob_absolute(pattern: str | PurePath) -> list[Path]:
    """Return the paths matching the absolute glob *pattern*.

    ``Path.glob`` rejects absolute patterns, so the pattern is split into its
    anchor (drive and root) and the relative remainder. Wildcards are only
    supported in the remainder.

    Raises:
        ValueError: If *pattern* is relative.
    """
    pattern_path = Path(pattern)
    if not pattern_path.anchor:
        raise ValueError(f"pattern must be absolute: {pattern!r}")
    anchor = Path(pattern_path.anchor)
    relative_parts = pattern_path.parts[1:]
    if not relative_parts:
        return [anchor]
    return list(anchor.glob(str(PurePath(*relative_parts))))
