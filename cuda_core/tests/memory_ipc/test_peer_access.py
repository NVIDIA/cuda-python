# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import multiprocessing as mp

import pytest
from helpers.buffers import PatternGen
from helpers.child_processes import CHILD_TIMEOUT_SEC, kill_subprocesses
from helpers.constants import POOL_SIZE
from helpers.ipc_buffer_children import buffer_peer_access_child, peer_access_not_preserved_child

from cuda.core import Device, DeviceMemoryResource, DeviceMemoryResourceOptions

NBYTES = 64

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


class TestPeerAccessNotPreservedOnImport:
    """
    Verify that peer access settings are not preserved when a memory resource
    is sent to another process via IPC, and that peer access can be set after import.
    """

    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_mempool_device_x2):
        dev0, dev1 = ipc_mempool_device_x2

        # Parent Process - Create and Configure MR
        dev1.set_current()
        options = DeviceMemoryResourceOptions(max_size=POOL_SIZE, ipc_enabled=True)
        mr = DeviceMemoryResource(dev1, options=options)
        mr.peer_accessible_by = [dev0]
        assert mr.peer_accessible_by == {dev0}

        # Spawn child process
        process = mp.Process(target=peer_access_not_preserved_child, args=(mr,))
        process.start()
        process.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode == 0

        # Verify parent's MR still has peer access set (independent state)
        assert mr.peer_accessible_by == {dev0}
        mr.close()


class TestBufferPeerAccessAfterImport:
    """
    Verify that buffers imported via IPC can be accessed from peer devices after
    setting peer access on the imported memory resource, and that access can be revoked.
    """

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("grant_access_in_parent", [True, False])
    def test_main(self, ipc_mempool_device_x2, grant_access_in_parent):
        dev0, dev1 = ipc_mempool_device_x2

        # Parent Process - Create MR and Buffer
        dev1.set_current()
        options = DeviceMemoryResourceOptions(max_size=POOL_SIZE, ipc_enabled=True)
        mr = DeviceMemoryResource(dev1, options=options)
        if grant_access_in_parent:
            mr.peer_accessible_by = [dev0]
            assert mr.peer_accessible_by == {dev0}
        else:
            assert mr.peer_accessible_by == set()
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = dev1.create_stream()
        buffer = mr.allocate(NBYTES, stream=stream)
        pgen = PatternGen(dev1, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=False)
        # IPC import does not carry the exporting process's stream ordering.
        stream.sync()

        # Spawn child process
        process = mp.Process(target=buffer_peer_access_child, args=(mr, buffer))
        process.start()
        process.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode == 0

        buffer.close()
        # TODO(seberg): 2026-06: mr close may be unsafe with incomplete `buf.close()`
        # Make dev0 current; Device.sync() must act on dev1 and leave dev0 current.
        dev0.set_current()
        assert Device().device_id == dev0.device_id
        dev1.sync()
        assert Device().device_id == dev0.device_id
        mr.close()
