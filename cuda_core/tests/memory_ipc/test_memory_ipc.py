# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import multiprocessing as mp
from contextlib import ExitStack

import pytest
from helpers.buffers import PatternGen
from helpers.child_processes import CHILD_TIMEOUT_SEC, kill_subprocesses
from helpers.constants import POOL_SIZE
from helpers.ipc_buffer_children import (
    FILL_VALUE,
    imported_buffer_access_child,
    mempool_child,
    mempool_multiple_child,
    pinned_buffer_second_device_child,
    pinned_pool_access_child,
    shared_handle_buffer_child,
    shared_handle_descriptor_child,
)
from helpers.memory import (
    is_pool_resource,
    pool_access_by_device,
    share_token,
    skip_if_host_numa_pinned_memory_unsupported,
)

from cuda.bindings import driver
from cuda.core import (
    Device,
    PinnedMemoryResource,
    PinnedMemoryResourceOptions,
)

NBYTES = 64
NWORKERS = 2
NTASKS = 2

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


@pytest.mark.imported_ipc_device_access
class TestIpcMempool:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """Test IPC with memory pools."""
        # Set up the IPC-enabled memory pool and share it.
        device = ipc_device
        mr = ipc_memory_resource
        if is_pool_resource(mr):
            assert not mr.is_mapped
        stream = device.default_stream
        pgen = PatternGen(device, NBYTES, stream=stream)

        # Start the child process.
        queue = mp.Queue()
        process = mp.Process(target=mempool_child, args=(device, mr, queue))
        process.start()

        # Allocate and fill memory.
        buffer = mr.allocate(NBYTES, stream=stream)
        assert not buffer.is_mapped
        pgen.fill_buffer(buffer, seed=False)
        stream.sync()

        # Export the buffer via IPC.
        queue.put(buffer)

        # Wait for the child process.
        process.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode == 0

        # Verify that the buffer was modified.
        pgen.verify_buffer(buffer, seed=True)
        buffer.close()
        stream.sync()


@pytest.mark.imported_ipc_device_access
class TestIPCMempoolMultiple:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """Test IPC with memory pools using multiple processes."""
        # Construct an IPC-enabled memory resource and share it with two children.
        device = ipc_device
        mr = ipc_memory_resource
        q1, q2 = (mp.Queue() for _ in range(2))
        stream = device.default_stream

        # Allocate memory buffers and export them to each child.
        buffer1 = mr.allocate(NBYTES, stream=stream)
        q1.put(buffer1)
        q2.put(buffer1)
        buffer2 = mr.allocate(NBYTES, stream=stream)
        q1.put(buffer2)
        q2.put(buffer2)
        stream.sync()

        # Start the child processes.
        p1 = mp.Process(target=mempool_multiple_child, args=(device, mr, 1, q1))
        p2 = mp.Process(target=mempool_multiple_child, args=(device, mr, 2, q2))
        p1.start()
        p2.start()

        # Wait for the child processes.
        p1.join(timeout=CHILD_TIMEOUT_SEC)
        p2.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(p1, p2)
        assert not survivors, f"timed out waiting on: {[p.name for p in survivors]}"
        assert p1.exitcode == 0
        assert p2.exitcode == 0

        # Verify that the buffers were modified.
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.verify_buffer(buffer1, seed=1)
        pgen.verify_buffer(buffer2, seed=2)
        buffer1.close()
        buffer2.close()
        stream.sync()


@pytest.mark.imported_ipc_device_access
class TestIPCSharedAllocationHandleAndBufferDescriptors:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """
        Demonstrate that a memory pool allocation handle can be reused for IPC
        with multiple processes. Uses buffer descriptors.
        """
        # Set up the IPC-enabled memory resource and share it using one token.
        device = ipc_device
        mr = ipc_memory_resource
        token = share_token(mr)
        stream = device.default_stream

        # Start children.
        q1, q2 = (mp.Queue() for _ in range(2))
        p1 = mp.Process(target=shared_handle_descriptor_child, args=(device, token, False, q1))
        p2 = mp.Process(target=shared_handle_descriptor_child, args=(device, token, True, q2))
        p1.start()
        p2.start()

        # Allocate and share memory.
        buffer1 = mr.allocate(NBYTES, stream=stream)
        buffer2 = mr.allocate(NBYTES, stream=stream)
        stream.sync()
        q1.put(buffer1.ipc_descriptor)
        q2.put(buffer2.ipc_descriptor)

        # Wait for children.
        p1.join(timeout=CHILD_TIMEOUT_SEC)
        p2.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(p1, p2)
        assert not survivors, f"timed out waiting on: {[p.name for p in survivors]}"
        assert p1.exitcode == 0
        assert p2.exitcode == 0

        # Verify results.
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.verify_buffer(buffer1, seed=False)
        pgen.verify_buffer(buffer2, seed=True)
        buffer1.close()
        buffer2.close()
        stream.sync()


@pytest.mark.imported_ipc_device_access
class TestIPCSharedAllocationHandleAndBufferObjects:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """
        Demonstrate that a memory pool allocation handle can be reused for IPC
        with multiple processes. Uses buffer objects (not descriptors).
        """
        device = ipc_device
        mr = ipc_memory_resource
        token = share_token(mr)
        stream = device.default_stream

        # Start children.
        q1, q2 = (mp.Queue() for _ in range(2))
        p1 = mp.Process(target=shared_handle_buffer_child, args=(device, token, False, q1))
        p2 = mp.Process(target=shared_handle_buffer_child, args=(device, token, True, q2))
        p1.start()
        p2.start()

        # Allocate and share memory.
        buffer1 = mr.allocate(NBYTES, stream=stream)
        buffer2 = mr.allocate(NBYTES, stream=stream)
        stream.sync()
        q1.put(buffer1)
        q2.put(buffer2)

        # Wait for children.
        p1.join(timeout=CHILD_TIMEOUT_SEC)
        p2.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(p1, p2)
        assert not survivors, f"timed out waiting on: {[p.name for p in survivors]}"
        assert p1.exitcode == 0
        assert p2.exitcode == 0

        # Verify results.
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.verify_buffer(buffer1, seed=False)
        pgen.verify_buffer(buffer2, seed=True)
        buffer1.close()
        buffer2.close()
        stream.sync()


@pytest.mark.imported_ipc_device_access
class TestIpcImportedBufferDeviceAccess:
    """
    Check that the importing process's device can access an imported buffer.

    The other tests in this module fill and verify buffers with copies, which
    succeed even when the device cannot access the memory. A memset is executed
    by the device and fails in that case.
    """

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        device = ipc_device
        mr = ipc_memory_resource
        stream = device.default_stream
        with ExitStack() as stack:
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()

            queue = mp.Queue()
            stack.callback(queue.join_thread)
            stack.callback(queue.close)
            process = mp.Process(target=imported_buffer_access_child, args=(device, mr, queue))
            process.start()
            # The child must be gone before the buffer closes; it may still write to the allocation.
            stack.callback(kill_subprocesses, process)
            queue.put(buffer)
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.verify_buffer(buffer, value=FILL_VALUE)
        stream.sync()


def _expected_pinned_pool_access():
    """The access that an IPC-enabled pinned pool, which is always NUMA-placed, grants each device."""
    return {
        device.device_id: (
            driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            if device.properties.host_numa_memory_pools_supported
            else driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_NONE
        )
        for device in Device.get_all_devices()
    }


class TestIpcPinnedPoolAccess:
    """
    Check that the creating and the importing process grant pinned pool access to every supporting device.

    Pool access is per process (#3501). The child imports the pool while no
    device is current, as unpickling in a spawned child does.
    """

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("import_from", ["resource", "raw_handle"])
    def test_main(self, ipc_device, import_from):
        skip_if_host_numa_pinned_memory_unsupported(ipc_device)
        expected = _expected_pinned_pool_access()
        with ExitStack() as stack:
            mr = PinnedMemoryResource(PinnedMemoryResourceOptions(max_size=POOL_SIZE, ipc_enabled=True))
            stack.callback(mr.close)
            assert pool_access_by_device(mr) == expected

            queue = mp.Queue()
            stack.callback(queue.join_thread)
            stack.callback(queue.close)
            # A raw handle carries no UUID, so its import cannot hit the registry.
            source = mr if import_from == "resource" else mr.allocation_handle
            process = mp.Process(target=pinned_pool_access_child, args=(source, queue))
            process.start()
            stack.callback(kill_subprocesses, process)
            child_access = queue.get(timeout=CHILD_TIMEOUT_SEC)
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0
        assert child_access == expected


class TestIpcImportedPinnedBufferOnSecondDevice:
    """
    Check that device 1 can access an imported pinned buffer.

    A spawned child unpickles its arguments before its code makes a device
    current, so an import that granted only the current device covered
    device 0 but not device 1.
    """

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_mempool_device_x2):
        dev0, dev1 = ipc_mempool_device_x2
        for device in (dev0, dev1):
            skip_if_host_numa_pinned_memory_unsupported(device)
        stream = dev1.default_stream
        with ExitStack() as stack:
            stack.callback(dev0.set_current)
            dev1.set_current()
            mr = PinnedMemoryResource(PinnedMemoryResourceOptions(max_size=POOL_SIZE, ipc_enabled=True))
            stack.callback(mr.close)
            stack.callback(stream.sync)
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()

            process = mp.Process(target=pinned_buffer_second_device_child, args=(buffer,))
            process.start()
            # The child must be gone before the buffer closes; it may still write to the allocation.
            stack.callback(kill_subprocesses, process)
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            PatternGen(dev1, NBYTES, stream=stream).verify_buffer(buffer, value=FILL_VALUE)
