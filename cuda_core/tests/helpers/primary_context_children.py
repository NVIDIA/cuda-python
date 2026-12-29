# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for primary-context lifetime tests (test_context.py).

These functions are used as ``multiprocessing.spawn`` targets by
``test_context.py`` and must be importable by spawned child processes.  They
live here rather than in the test module because ``--import-mode=importlib``
assigns the test module a name relative to the rootdir (``tests.test_context``),
which a spawned child cannot import when the working directory is not
``cuda_core/``.  Any helper that is pickled as a ``run_child`` target or as an
*argument* to such a target must be in ``helpers/`` for the same reason.
"""

import gc
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from cuda.bindings import driver
from cuda.core import Device, Stream
from cuda.core._utils.cuda_utils import handle_return
from helpers.child_processes import child_timeout_sec
from helpers.contexts import assert_no_cuda_warning
from helpers.misc import run_in_threads


def _primary_active(device_id):
    _, active = handle_return(driver.cuDevicePrimaryCtxGetState(device_id))
    return bool(active)


def _lookup_foreign_stream_context(dev):
    return Stream.from_handle(int(driver.CU_STREAM_LEGACY)).context


def _use_context(dev, ctx):
    dev.set_current(ctx)
    dev.create_stream().sync()


def _lookup_default_stream_event(dev):
    return dev.default_stream.record()


def _use_event(dev, event):
    event.sync()


def _primary_context_across_threads_child(device_id, lookup, use):
    def retain():
        Device(device_id).set_current()

    # CUDAWarnings are reported from threads where a warning filter cannot
    # fail the test, so the block asserts that none was issued.
    with assert_no_cuda_warning():
        with ThreadPoolExecutor(max_workers=1) as thread_a:
            thread_a.submit(retain).result()
            # B must retain the primary context after A.
            with ThreadPoolExecutor(max_workers=1) as thread_b:
                thread_b.submit(retain).result()
            time.sleep(1.0)
            obj = thread_a.submit(lambda: lookup(Device(device_id))).result()
        time.sleep(1.0)

        assert _primary_active(device_id), "primary context destroyed while a cuda.core object still refers to it"
        use(Device(device_id), obj)


def _concurrent_primary_retains_child(device_id):
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    contexts = []

    def worker():
        dev = Device(device_id)
        barrier.wait()
        dev.set_current()
        contexts.append(dev.context)

    with assert_no_cuda_warning():
        run_in_threads([worker] * num_threads, barrier=barrier, timeout=child_timeout_sec())
        assert len(contexts) == num_threads
        assert all(ctx == contexts[0] for ctx in contexts)

        held = contexts[0]
        contexts.clear()
        gc.collect()
        assert _primary_active(device_id), "primary context destroyed while a Context is held"
        del held
