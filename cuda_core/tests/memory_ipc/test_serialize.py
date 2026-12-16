# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import multiprocessing as mp
import multiprocessing.reduction
import pickle
from contextlib import closing

import pytest
from helpers.buffers import PatternGen, read_device_bytes
from helpers.child_processes import (
    CHILD_TIMEOUT_SEC,
    child_exporter,
    child_with_process,
    ipc_send_scope,
    kill_subprocesses,
    receive_with_timeout,
)
from helpers.contexts import current_context_handle, no_current_context
from helpers.ipc_buffer_children import (
    export_buffer,
    object_passing_child,
    serialization_direct_child,
    serialization_with_mr_child,
)
from helpers.memory import close_ipc_descriptor_on_exit, drain_on_exit, is_pool_resource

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
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = device.create_stream()

        with contextlib.ExitStack() as stack, ipc_send_scope() as send_ipc:
            drain_on_exit(stack, stream)
            buffer1 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer2 = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            stream.sync()

            # Stop the child before releasing exported handles and buffers.
            with child_with_process(serialization_direct_child) as (conn, process):
                # Send a memory resource: a pool by its allocation handle over the raw
                # fd channel, a VirtualMemoryResource as the object itself (it holds no
                # driver object; a VMM descriptor carries its fds per allocation).
                send_ipc(conn, type(mr) if is_pool_resource(mr) else None)
                if is_pool_resource(mr):
                    alloc_handle = mr.allocation_handle
                    mp.reduction.send_handle(conn, alloc_handle.handle, process.pid)
                else:
                    send_ipc(conn, mr)

                # Send the buffers.
                send_ipc(conn, buffer1)  # directly
                descriptor2 = close_ipc_descriptor_on_exit(stack, buffer2.ipc_descriptor)
                send_ipc(conn, descriptor2)  # by descriptor

                # Wait for the child to modify the buffers.
                assert receive_with_timeout(conn) == "filled"

            # Confirm buffers were modified.
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.verify_buffer(buffer1, seed=True)
            pgen.verify_buffer(buffer2, seed=True)


class TestObjectSerializationWithMR:
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_memory_resource):
        """Test sending IPC memory objects to a child through a pipe."""
        device = ipc_device
        mr = ipc_memory_resource
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = device.create_stream()

        # Stop children before closing their shared buffers, including on failure.
        with contextlib.ExitStack() as stack, ipc_send_scope() as send_ipc, contextlib.ExitStack() as children:
            drain_on_exit(stack, stream)
            # Start the child process. Sending the memory resource registers it so
            # that buffers can be handled automatically.
            parent, child = (stack.enter_context(conn) for conn in mp.Pipe())
            process = mp.Process(target=serialization_with_mr_child, args=(child, mr))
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
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = device.create_stream()
        # Stop children before closing their shared buffers, including on failure.
        with contextlib.ExitStack() as stack, contextlib.ExitStack() as children:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            buffer_desc = close_ipc_descriptor_on_exit(stack, buffer.ipc_descriptor)

            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer, seed=False)
            stream.sync()

            # Start the child process.
            process = mp.Process(target=object_passing_child, args=(alloc_handle, mr, buffer_desc, buffer))
            children.callback(process.close)
            children.callback(kill_subprocesses, process)
            process.start()
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            pgen.verify_buffer(buffer, seed=True)


@pytest.mark.thread_unsafe(reason="spawns an IPC exporter and changes the receiving CUDA context")
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_buffer_unpickle_initializes_missing_current_context(ipc_device):
    """Unpickling without a current context initializes it and preserves shared buffer contents."""
    with child_exporter(export_buffer, ipc_device.device_id) as connection:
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
