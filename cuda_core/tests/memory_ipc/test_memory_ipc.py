# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import multiprocessing as mp
from contextlib import ExitStack

import pytest
from helpers.buffers import PatternGen, prefix_view
from helpers.child_processes import child_timeout_sec, ipc_send_scope, kill_subprocesses, receive_with_timeout
from helpers.constants import POOL_SIZE
from helpers.memory import (
    close_ipc_descriptor_on_exit,
    drain_on_exit,
    import_pool_resource,
    is_pool_resource,
    pool_access_flags,
    skip_if_host_numa_pinned_memory_unsupported,
)

from cuda.core import (
    Buffer,
    Device,
    PinnedMemoryResource,
    PinnedMemoryResourceOptions,
    VirtualMemoryResource,
)

CHILD_TIMEOUT_SEC = child_timeout_sec()
NBYTES = 64
NWORKERS = 2
NTASKS = 2

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


def _share_token(mr):
    """What a child needs to rebuild ``mr``: a pool's class and allocation handle, or the VMM resource itself."""
    return (type(mr), mr.allocation_handle) if is_pool_resource(mr) else mr


def _import_token(device, token):
    """Rebuild a memory resource in a child from :func:`_share_token`'s result."""
    if isinstance(token, VirtualMemoryResource):
        return token
    cls, alloc_handle = token
    return import_pool_resource(cls, device, alloc_handle)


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

        # Stop children before closing their shared buffers, including on failure.
        with ExitStack() as stack, ipc_send_scope() as send_ipc, ExitStack() as children:
            drain_on_exit(stack, stream)
            # Start the child process.
            recv, send = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            process = mp.Process(target=self.child_main, args=(device, mr, recv))
            children.callback(process.close)
            children.callback(kill_subprocesses, process)
            process.start()
            recv.close()

            # Allocate and fill memory.
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            assert not buffer.is_mapped
            pgen.fill_buffer(buffer, seed=False)
            stream.sync()

            # Export the buffer via IPC.
            send_ipc(send, buffer)

            # Wait for the child process.
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            # Verify that the buffer was modified.
            pgen.verify_buffer(buffer, seed=True)

    def child_main(self, device, mr, connection):
        device.set_current()
        if is_pool_resource(mr):
            assert mr.is_mapped
        stream = device.default_stream
        with ExitStack() as stack:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(receive_with_timeout(connection))
            assert buffer.is_mapped
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.verify_buffer(buffer, seed=False)
            pgen.fill_buffer(buffer, seed=True)


class TestIPCMempoolMultiple:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """Test IPC with memory pools using multiple processes."""
        # Construct an IPC-enabled memory resource and share it with two children.
        device = ipc_device
        mr = ipc_memory_resource
        stream = device.default_stream

        # Stop children before closing their shared buffers, including on failure.
        with ExitStack() as stack, ipc_send_scope() as send_ipc, ExitStack() as children:
            drain_on_exit(stack, stream)
            # Allocate memory buffers and export them to each child.
            buffer1 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer2 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()

            # Pipe.send serializes in this thread, before failure cleanup can close a buffer.
            recv1, send1 = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            recv2, send2 = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))

            # Start the child processes.
            p1 = mp.Process(target=self.child_main, args=(device, mr, 1, recv1))
            p2 = mp.Process(target=self.child_main, args=(device, mr, 2, recv2))
            children.callback(p1.close)
            children.callback(p2.close)
            children.callback(kill_subprocesses, p1, p2)
            p1.start()
            p2.start()
            recv1.close()
            recv2.close()

            send_ipc(send1, buffer1)
            send_ipc(send2, buffer1)
            send_ipc(send1, buffer2)
            send_ipc(send2, buffer2)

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

    def child_main(self, device, mr, seed, connection):
        # Note: passing the mr registers it so that buffers can be passed
        # directly.
        device.set_current()
        stream = device.default_stream
        with ExitStack() as stack:
            drain_on_exit(stack, stream)
            buffer1 = stack.enter_context(receive_with_timeout(connection))
            buffer2 = stack.enter_context(receive_with_timeout(connection))
            pgen = PatternGen(device, NBYTES, stream=stream)
            if seed == 1:
                pgen.fill_buffer(buffer1, seed=1)
            elif seed == 2:
                pgen.fill_buffer(buffer2, seed=2)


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
        token = _share_token(mr)
        stream = device.default_stream

        # Stop children before closing their shared buffers, including on failure.
        with ExitStack() as stack, ipc_send_scope() as send_ipc, ExitStack() as children:
            drain_on_exit(stack, stream)
            # Start children.
            recv1, send1 = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            recv2, send2 = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            p1 = mp.Process(target=self.child_main, args=(device, token, False, recv1))
            p2 = mp.Process(target=self.child_main, args=(device, token, True, recv2))
            children.callback(p1.close)
            children.callback(p2.close)
            children.callback(kill_subprocesses, p1, p2)
            p1.start()
            p2.start()
            recv1.close()
            recv2.close()

            # Allocate and share memory.
            buffer1 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer2 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()
            descriptor1 = close_ipc_descriptor_on_exit(stack, buffer1.ipc_descriptor)
            send_ipc(send1, descriptor1)
            descriptor2 = close_ipc_descriptor_on_exit(stack, buffer2.ipc_descriptor)
            send_ipc(send2, descriptor2)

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

    def child_main(self, device, token, seed, connection):
        """Fills a shared memory buffer."""
        # In this case, the device needs to be set up (passing the mr does it
        # implicitly in other tests).
        device.set_current()
        mr = _import_token(device, token)
        buffer_descriptor = receive_with_timeout(connection)
        stream = device.default_stream
        with ExitStack() as stack:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_descriptor, stream=stream))
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer, seed=seed)


class TestIPCSharedAllocationHandleAndBufferObjects:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """
        Demonstrate that a memory pool allocation handle can be reused for IPC
        with multiple processes. Uses buffer objects (not descriptors).
        """
        device = ipc_device
        mr = ipc_memory_resource
        token = _share_token(mr)
        stream = device.default_stream

        # Stop children before closing their shared buffers, including on failure.
        with ExitStack() as stack, ipc_send_scope() as send_ipc, ExitStack() as children:
            drain_on_exit(stack, stream)
            # Start children.
            recv1, send1 = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            recv2, send2 = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            p1 = mp.Process(target=self.child_main, args=(device, token, False, recv1))
            p2 = mp.Process(target=self.child_main, args=(device, token, True, recv2))
            children.callback(p1.close)
            children.callback(p2.close)
            children.callback(kill_subprocesses, p1, p2)
            p1.start()
            p2.start()
            recv1.close()
            recv2.close()

            # Allocate and share memory.
            buffer1 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer2 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()
            send_ipc(send1, buffer1)
            send_ipc(send2, buffer2)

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

    def child_main(self, device, token, seed, connection):
        """Fills a shared memory buffer."""
        device.set_current()

        # Register the memory resource (a pool); a VirtualMemoryResource needs
        # no registration because a buffer carries it.
        _import_token(device, token)

        # Now get buffers.
        stream = device.default_stream
        with ExitStack() as stack:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(receive_with_timeout(connection))
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer, seed=seed)


class TestIpcImportedBufferDeviceAccess:
    """
    Check that the importing process's device can access an imported buffer.

    The other tests in this module fill and verify buffers with copies, which
    succeed even when the device cannot access the memory. A memset is executed
    by the device and fails in that case.
    """

    FILL_VALUE = 7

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
            process = mp.Process(target=self.child_main, args=(device, mr, queue))
            process.start()
            # The child must be gone before the buffer closes; it may still write to the allocation.
            stack.callback(kill_subprocesses, process)
            queue.put(buffer)
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.verify_buffer(buffer, value=self.FILL_VALUE)
        stream.sync()

    def child_main(self, device, mr, queue):
        device.set_current()
        stream = device.default_stream
        with ExitStack() as stack:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(queue.get(timeout=CHILD_TIMEOUT_SEC))
            prefix_view(buffer, NBYTES).fill(self.FILL_VALUE, stream=stream)


def _pinned_pool_access(mr):
    """Map each device ID to the name of its access flags on the pinned pool of ``mr``."""
    return {device.device_id: pool_access_flags(mr, device).name for device in Device.get_all_devices()}


def _expected_pinned_pool_access():
    """The access that an IPC-enabled pinned pool, which is always NUMA-placed, grants each device."""
    return {
        device.device_id: (
            "CU_MEM_ACCESS_FLAGS_PROT_READWRITE"
            if device.properties.host_numa_memory_pools_supported
            else "CU_MEM_ACCESS_FLAGS_PROT_NONE"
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
            assert _pinned_pool_access(mr) == expected

            queue = mp.Queue()
            stack.callback(queue.join_thread)
            stack.callback(queue.close)
            # A raw handle carries no UUID, so its import cannot hit the registry.
            source = mr if import_from == "resource" else mr.allocation_handle
            process = mp.Process(target=self.child_main, args=(source, queue))
            process.start()
            stack.callback(kill_subprocesses, process)
            child_access = queue.get(timeout=CHILD_TIMEOUT_SEC)
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0
        assert child_access == expected

    def child_main(self, source, queue):
        if isinstance(source, PinnedMemoryResource):
            mr = source
        else:
            mr = PinnedMemoryResource.from_allocation_handle(int(source))
        queue.put(_pinned_pool_access(mr))
        mr.close()


class TestIpcImportedPinnedBufferOnSecondDevice:
    """
    Check that device 1 can access an imported pinned buffer.

    A spawned child unpickles its arguments before its code makes a device
    current, so an import that granted only the current device covered
    device 0 but not device 1.
    """

    FILL_VALUE = 7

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

            process = mp.Process(target=self.child_main, args=(buffer,))
            process.start()
            # The child must be gone before the buffer closes; it may still write to the allocation.
            stack.callback(kill_subprocesses, process)
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            PatternGen(dev1, NBYTES, stream=stream).verify_buffer(buffer, value=self.FILL_VALUE)

    def child_main(self, buffer):
        with ExitStack() as stack:
            # Unpickling bound the buffer's free to the default stream of device
            # 0, current at the time, so drain device 0, not the stream used here.
            drain_on_exit(stack, Device(0))
            stack.enter_context(buffer)
            device = Device(1)
            device.set_current()
            stream = device.default_stream
            prefix_view(buffer, NBYTES).fill(self.FILL_VALUE, stream=stream)
            stream.sync()
