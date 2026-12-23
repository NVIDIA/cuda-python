# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Filesystem helpers shared by the cuda.bindings test suites."""

import logging
import os
import subprocess

__all__ = ["filesystem_type"]


def filesystem_type(path: str | os.PathLike) -> str | None:
    """Return the type of the filesystem containing ``path`` (e.g. ``"ext4"``).

    This uses ``findmnt`` so the kernel's mount table logic owns the decoding
    of the filesystem type. Returns ``None``, and logs a warning, when
    ``findmnt`` is not installed or cannot resolve ``path``, so callers can
    skip filesystem-dependent tests instead of failing test collection.
    """
    try:
        fs_type = subprocess.check_output(  # noqa: S603
            ["findmnt", "-no", "FSTYPE", "-T", os.fspath(path)],  # noqa: S607
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as e:
        logging.warning(f"Could not determine the filesystem type of {path!s} with findmnt: {e}")
        return None
    logging.info(f"Filesystem type of {path!s} (findmnt): {fs_type}")
    return fs_type
