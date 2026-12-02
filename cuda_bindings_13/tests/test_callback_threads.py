# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import threading

import pytest

from cuda.bindings._v2 import driver
from cuda_python_test_helpers import driver_version_less_than

NUM_THREADS = 16
NUM_ITERATIONS = 500


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.skipif(
    driver_version_less_than(12090),
    reason="cuLogs* functions were introduced in CUDA 12.9",
)
@pytest.mark.thread_unsafe(reason="starts its own threads and needs them to overlap")
def test_culogs_register_unregister_from_many_threads():
    driver.init(0)

    # A real C callback is needed: _v2 passes the function pointer to CUDA unchanged.
    @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t)
    def callback(user_data, level, message, length):
        pass

    callback_address = ctypes.cast(callback, ctypes.c_void_p).value

    barrier = threading.Barrier(NUM_THREADS)
    failures = []

    def worker():
        try:
            barrier.wait()
            for _ in range(NUM_ITERATIONS):
                handle = driver.logs_register_callback(callback_address, 0)
                driver.logs_unregister_callback(handle)
        except BaseException as e:
            failures.append(e)

    threads = [threading.Thread(target=worker) for _ in range(NUM_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not failures, failures
