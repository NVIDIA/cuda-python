# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for IPC file-descriptor leak tests (test_leaks.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""


def child_main_bad():
    """Fails when passed arguments."""
