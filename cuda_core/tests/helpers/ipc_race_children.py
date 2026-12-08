# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for IPC import-release race tests (test_ipc_import_release_race.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""

import functools
import threading
import time

from cuda.core import Buffer, Device
from helpers.misc import run_in_threads

THREADS = 4
DURATION_SEC = 1.0


def ipc_import_race_child(queue):
    device = Device()
    device.set_current()
    mr = queue.get()
    descriptor = queue.get()
    # A VirtualMemoryResource rounds the allocation up to its granularity.
    nbytes = queue.get()

    barrier = threading.Barrier(THREADS)
    iterations = [0] * THREADS

    def worker(index):
        Device().set_current()
        stream = Device().create_stream()
        local = Device().memory_resource.allocate(nbytes, stream=stream)
        try:
            barrier.wait()
            deadline = time.monotonic() + DURATION_SEC
            # A failing worker aborts the barrier, which stops the others early.
            while time.monotonic() < deadline and not barrier.broken:
                with Buffer.from_ipc_descriptor(mr, descriptor, stream=stream) as buffer:
                    local.copy_from(buffer, stream=stream)
                    stream.sync()
                iterations[index] += 1
        finally:
            local.close(stream)
            stream.sync()

    run_in_threads([functools.partial(worker, i) for i in range(THREADS)], barrier=barrier)
    assert all(iterations), iterations
    device.sync()
