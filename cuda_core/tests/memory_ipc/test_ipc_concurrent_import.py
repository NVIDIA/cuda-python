# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression test for #2840: concurrent IPC imports must not deadlock.

``deviceptr_import_ipc()`` took ``ipc_import_mutex`` while still holding the
GIL and released the GIL only inside the critical section. Because destruction
runs in reverse declaration order, the importing thread reacquired the GIL
before dropping the mutex, while a second thread blocked on the mutex holding
the GIL.

Every import here succeeds and nothing is reported, so a hang indicates the
lock ordering rather than anything on an error path. A deadlocked child is
detected by the parent's join timeout; the per-directory conftest timeout is
the final backstop.
"""

import contextlib
import multiprocessing as mp

import pytest
from helpers.child_processes import child_timeout_sec, kill_subprocesses
from helpers.ipc_concurrent_children import ipc_concurrent_import_child

CHILD_TIMEOUT_SEC = child_timeout_sec()
NBYTES = 64

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


class TestIpcConcurrentImport:
    """Importing one descriptor from several threads at once must not hang."""

    @pytest.fixture(autouse=True)
    def _set_start_method(self):
        # Ensure spawn is used for multiprocessing
        with contextlib.suppress(RuntimeError):
            mp.set_start_method("spawn", force=True)

    def test_main(self, ipc_device, ipc_memory_resource):
        ipc_device.set_current()
        mr = ipc_memory_resource

        stream = ipc_device.default_stream
        buffer = mr.allocate(NBYTES, stream=stream)
        stream.sync()

        queue = mp.Queue()
        process = mp.Process(target=ipc_concurrent_import_child, args=(queue,))
        process.start()
        queue.put(mr)
        queue.put(buffer.ipc_descriptor)

        process.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(process)
        assert not survivors, "concurrent importers deadlocked (see #2840)"
        assert process.exitcode == 0, f"child process failed with exit code {process.exitcode}"
