# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import multiprocessing as mp
import multiprocessing.reduction
import os
import pickle
from contextlib import closing

import pytest
from helpers.buffers import PatternGen, read_device_bytes
from helpers.child_processes import (
    child_exporter,
    child_timeout_sec,
    child_with_process,
    ipc_send_scope,
    kill_subprocesses,
    receive_with_timeout,
)
from helpers.constants import POOL_SIZE
from helpers.contexts import current_context_handle, no_current_context
from helpers.memory import close_ipc_descriptor_on_exit, drain_on_exit, import_pool_resource, is_pool_resource

from cuda.core import (
    Buffer,
    Device,
    DeviceMemoryResource,
    DeviceMemoryResourceOptions,
    PinnedMemoryResource,
    VirtualMemoryResource,
)

CHILD_TIMEOUT_SEC = child_timeout_sec()
NBYTES = 64

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


class TestObjectSerializationDirect:
    """
    Test the low-level interface for sharing memory resources.

    Send a memory resource over a connection via Python's `send_handle`. Reconstruct
    it on the other end and demonstrate buffer sharing.
    """

    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        device = ipc_device
        mr = ipc_memory_resource
        stream = device.default_stream

        with contextlib.ExitStack() as stack:
            buffer1 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer2 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()

            # The child is gone, killed if need be, before the buffers close.
            with child_with_process(self.child_main) as (conn, process):
                # Send a memory resource: a pool by its allocation handle over the raw
                # fd channel, a VirtualMemoryResource as the object itself (it holds no
                # driver object; a VMM descriptor carries its fds per allocation).
                conn.send(type(mr) if is_pool_resource(mr) else None)
                if is_pool_resource(mr):
                    alloc_handle = mr.allocation_handle
                    mp.reduction.send_handle(conn, alloc_handle.handle, process.pid)
                else:
                    conn.send(mr)

                # Send the buffers.
                conn.send(buffer1)  # directly
                conn.send(buffer2.ipc_descriptor)  # by descriptor

                # Wait for the child to modify the buffers.
                assert receive_with_timeout(conn) == "filled"

            # Confirm buffers were modified.
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.verify_buffer(buffer1, seed=True)
            pgen.verify_buffer(buffer2, seed=True)
        stream.sync()

    def child_main(self, conn):
        # Set up the device.
        device = Device()
        device.set_current()

        # Receive the memory resource.
        pool_cls = receive_with_timeout(conn)
        if pool_cls is not None:
            handle = mp.reduction.recv_handle(conn)
            mr = import_pool_resource(pool_cls, device, handle)
            os.close(handle)
        else:
            mr = receive_with_timeout(conn)
            assert isinstance(mr, VirtualMemoryResource)

        stream = device.default_stream
        with contextlib.ExitStack() as stack:
            drain_on_exit(stack, stream)
            # Receive the buffers.
            buffer1 = stack.enter_context(receive_with_timeout(conn))  # directly
            buffer_desc = receive_with_timeout(conn)
            buffer2 = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_desc, stream=stream))  # by descriptor

            # Modify the buffers.
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer1, seed=True)
            pgen.fill_buffer(buffer2, seed=True)
        # The buffers are closed and the stream drained; the parent may now verify.
        conn.send("filled")


class TestObjectSerializationWithMR:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """Test sending IPC memory objects to a child through a pipe."""
        device = ipc_device
        mr = ipc_memory_resource
        stream = device.default_stream

        # Stop children before closing their shared buffers, including on failure.
        with contextlib.ExitStack() as stack, ipc_send_scope() as send_ipc, contextlib.ExitStack() as children:
            drain_on_exit(stack, stream)
            # Start the child process. Sending the memory resource registers it so
            # that buffers can be handled automatically.
            parent, child = (stack.enter_context(conn) for conn in mp.Pipe())
            process = mp.Process(target=self.child_main, args=(child, mr))
            children.callback(process.close)
            children.callback(kill_subprocesses, process)
            process.start()
            child.close()

            # Send a memory resource directly. This relies on the mr already
            # being passed when spawning the child.
            send_ipc(parent, mr)
            uuid = receive_with_timeout(parent)
            assert uuid == getattr(mr, "uuid", None)

            # Send a buffer.
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()
            send_ipc(parent, buffer)

            # Wait for the child process.
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            # Confirm buffer was modified.
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.verify_buffer(buffer, seed=True)

    def child_main(self, connection, _):
        device = Device()
        device.set_current()

        # Memory resource.
        mr = receive_with_timeout(connection)
        connection.send(getattr(mr, "uuid", None))

        stream = device.default_stream
        with contextlib.ExitStack() as stack:
            drain_on_exit(stack, stream)
            # Buffer.
            buffer = stack.enter_context(receive_with_timeout(connection))
            if is_pool_resource(mr):
                assert buffer.memory_resource.handle == mr.handle
            else:
                # A VMM resource pickles as (device, options); the buffer's rebuilt
                # resource is equivalent, not identical.
                assert buffer.memory_resource.config == mr.config
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer, seed=True)


class TestObjectPassing:
    """
    Test sending objects as arguments when starting a process.

    True pickling of allocation handles and memory resources is enabled only
    when spawning a process. This is similar to the way sockets and various objects
    in multiprocessing (e.g., Queue) work.
    """

    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        # Define the objects.
        device = ipc_device
        mr = ipc_memory_resource
        alloc_handle = mr.allocation_handle if is_pool_resource(mr) else None
        stream = device.default_stream
        # Stop children before closing their shared buffers, including on failure.
        with contextlib.ExitStack() as stack, contextlib.ExitStack() as children:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer_desc = close_ipc_descriptor_on_exit(stack, buffer.ipc_descriptor)

            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer, seed=False)
            stream.sync()

            # Start the child process.
            process = mp.Process(target=self.child_main, args=(alloc_handle, mr, buffer_desc, buffer))
            children.callback(process.close)
            children.callback(kill_subprocesses, process)
            process.start()
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            pgen.verify_buffer(buffer, seed=True)

    def child_main(self, alloc_handle, mr1, buffer_desc, buffer):
        device = Device()
        device.set_current()
        stream = device.default_stream
        with contextlib.ExitStack() as stack:
            # The buffer argument was unpickled with this device current, so its
            # free is on this default stream too.
            drain_on_exit(stack, stream)
            stack.enter_context(buffer)
            if isinstance(mr1, PinnedMemoryResource):
                with pytest.raises(TypeError):
                    DeviceMemoryResource.from_allocation_handle(device, alloc_handle)
                mr2 = PinnedMemoryResource.from_allocation_handle(alloc_handle)
            elif isinstance(mr1, DeviceMemoryResource):
                with pytest.raises(TypeError):
                    PinnedMemoryResource.from_allocation_handle(alloc_handle)
                mr2 = DeviceMemoryResource.from_allocation_handle(device, alloc_handle)
            else:
                # A VirtualMemoryResource has no allocation handle; the resource
                # argument itself is the rebuilt resource.
                assert alloc_handle is None
                assert isinstance(mr1, VirtualMemoryResource)
                mr2 = mr1
            pgen = PatternGen(device, NBYTES, stream=stream)

            # Import the allocation again, from the descriptor through the resource
            # rebuilt from the allocation handle. Both buffers alias the same memory.
            buffer2 = stack.enter_context(Buffer.from_ipc_descriptor(mr2, buffer_desc, stream=stream))

            # Verify initial content
            pgen.verify_buffer(buffer, seed=False)
            pgen.verify_buffer(buffer2, seed=False)

            # Modify the buffer and verify through both imports
            pgen.fill_buffer(buffer, seed=True)
            pgen.verify_buffer(buffer, seed=True)
            pgen.verify_buffer(buffer2, seed=True)


def _export_buffer(connection, device_id):
    device = Device(device_id)
    device.set_current()
    options = DeviceMemoryResourceOptions(max_size=POOL_SIZE, ipc_enabled=True)
    with (
        connection,
        closing(DeviceMemoryResource(device, options)) as mr,
        mr.allocate(NBYTES, stream=device.default_stream) as buffer,
    ):
        buffer.fill(0x35, stream=device.default_stream)
        device.default_stream.sync()
        # Transfer the MR first so ordinary Buffer pickle can find its UUID.
        connection.send(mr)
        connection.send_bytes(pickle.dumps(buffer))
        assert receive_with_timeout(connection) == "buffer-updated"
        assert read_device_bytes(buffer, size=NBYTES) == b"\x6b" * NBYTES
        connection.send("update-verified")
        assert receive_with_timeout(connection) == "resource-closed"


@pytest.mark.thread_unsafe(reason="spawns an IPC exporter and changes the receiving CUDA context")
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_buffer_unpickle_initializes_missing_current_context(ipc_device):
    """Unpickling without a current context initializes it and preserves shared buffer contents."""
    with child_exporter(_export_buffer, ipc_device.device_id) as connection:
        with closing(receive_with_timeout(connection)) as mapped_mr:
            payload = receive_with_timeout(connection, raw=True)
            original_context = current_context_handle()
            # Deserialize the MR beforehand so only Buffer restoration can initialize the context.
            with no_current_context():
                assert current_context_handle() == 0
                with closing(pickle.loads(payload)) as buffer:  # noqa: S301 - bytes from our own child
                    assert current_context_handle() != 0
                    assert buffer.memory_resource is mapped_mr
                    assert buffer.device_id == ipc_device.device_id
                    assert read_device_bytes(buffer, size=NBYTES) == b"\x35" * NBYTES
                    buffer.fill(0x6B, stream=ipc_device.default_stream)
                    ipc_device.default_stream.sync()
                # Complete the imported free before allowing exporter teardown.
                ipc_device.default_stream.sync()
            assert current_context_handle() == original_context
            connection.send("buffer-updated")
            assert receive_with_timeout(connection) == "update-verified"
        connection.send("resource-closed")
