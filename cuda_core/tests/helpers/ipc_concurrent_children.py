# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for IPC concurrent-import tests (test_ipc_concurrent_import.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""

import threading

from cuda.core import Buffer, Device
from helpers.misc import run_in_threads

THREADS = 4


def ipc_concurrent_import_child(queue):
    device = Device()
    device.set_current()
    mr = queue.get()
    descriptor = queue.get()

    # One descriptor for every thread is enough: the mutex is taken before the
    # pointer cache is consulted, so a thread that would have been a cache hit
    # still blocks on the lock while holding the GIL.
    barrier = threading.Barrier(THREADS)

    def importer():
        # A current context, so the import succeeds and nothing is reported.
        Device().set_current()
        barrier.wait()
        Buffer.from_ipc_descriptor(mr, descriptor, stream=device.default_stream).close()

    try:
        run_in_threads([importer] * THREADS, barrier=barrier)
    finally:
        # Drain the imported frees before the exporter frees its allocation.
        device.sync()
