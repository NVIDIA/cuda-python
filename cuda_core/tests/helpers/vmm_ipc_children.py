# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for VMM IPC tests (test_vmm_ipc.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""


def _close_argument(buffer):
    buffer.close()
