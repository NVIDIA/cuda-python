# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for IPC duplicate-import tests (test_ipc_duplicate_import.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""

import contextlib

from cuda.core import Buffer, Device
from helpers.logging import TimestampedLogger
from helpers.memory import drain_on_exit


def ipc_duplicate_import_child(log_enabled, queue):
    log = TimestampedLogger(prefix=" child: ", enabled=log_enabled)
    log("ready")
    device = Device()
    device.set_current()
    mr = queue.get()
    buffer_desc1 = queue.get()
    buffer_desc2 = queue.get()

    # The closes below are the sequence under test; the stack repeats them as
    # no-ops, and releases the first import if the second fails.
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, device)
        # Import the same buffer twice - should return same handle due to cache
        buffer1 = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_desc1, stream=device.default_stream))
        buffer2 = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_desc2, stream=device.default_stream))

        log(f"buffer1.handle = {buffer1.handle}")
        log(f"buffer2.handle = {buffer2.handle}")
        log(f"same handle: {buffer1.handle == buffer2.handle}")

        # Close both - should not crash
        buffer1.close()
        log("buffer1 closed")

        buffer2.close()
        log("buffer2 closed")
    log("done")
