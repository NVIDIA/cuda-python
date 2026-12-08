# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import multiprocessing as mp
from itertools import cycle

import pytest
from helpers.buffers import PatternGen
from helpers.child_processes import child_timeout_sec, ipc_send_scope, kill_subprocesses, receive_with_timeout
from helpers.memory import drain_on_exit

from cuda.core import Device

CHILD_TIMEOUT_SEC = child_timeout_sec()
NBYTES = 64
NMRS = 3
NTASKS = 7

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


class TestIpcSendBuffers:
    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("nmrs", (1, NMRS))
    def test_main(self, ipc_device, ipc_memory_resource_factory, nmrs):
        """Test passing buffers sourced from multiple memory resources."""
        # Set up several IPC-enabled memory resources.
        device = ipc_device
        mrs = [ipc_memory_resource_factory() for _ in range(nmrs)]
        buffers = []
        stream = device.default_stream

        try:
            # Allocate and fill memory.
            buffers = [mr.allocate(NBYTES, stream=stream) for mr, _ in zip(cycle(mrs), range(NTASKS))]
            pgen = PatternGen(device, NBYTES, stream=stream)
            for buffer in buffers:
                pgen.fill_buffer(buffer, seed=False)
            stream.sync()

            # Start the child process.
            process = mp.Process(target=self.child_main, args=(device, buffers))
            process.start()

            # Wait for the child process, then kill any survivor so subsequent
            # asserts cannot block on a held IPC handle.
            process.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(process)
            assert not survivors, "child did not exit within timeout"
            assert process.exitcode == 0

            # Verify that the buffers were modified.
            pgen = PatternGen(device, NBYTES, stream=stream)
            for buffer in buffers:
                pgen.verify_buffer(buffer, seed=True)
                buffer.close()
        finally:
            for buffer in buffers:
                buffer.close()
            stream.sync()

    def child_main(self, device, buffers):
        device.set_current()
        stream = device.default_stream
        with contextlib.ExitStack() as stack:
            drain_on_exit(stack, stream)
            for buffer in buffers:
                stack.enter_context(buffer)
            pgen = PatternGen(device, NBYTES, stream=stream)
            for buffer in buffers:
                pgen.verify_buffer(buffer, seed=False)
                pgen.fill_buffer(buffer, seed=True)


class TestIpcReexport:
    """
    Test re-export of an IPC-enabled memory allocation.

    Work is done by three processes as follows:

        - Process A allocates a buffer and shares it with process B.
        - Process B shares it with process C.
        - Process C receives the buffer, fills it, and signals completion.

    This test checks that a buffer allocated in A can be exported to B and then
    re-exported from B to C.
    """

    # An imported VirtualMemoryBuffer cannot be exported again: the driver does
    # not export imported allocations. test_vmm_ipc.py::TestReexport checks
    # that this raises a clear error.
    @pytest.mark.flaky(reruns=2)
    def test_main(self, ipc_device, ipc_pool_memory_resource):
        # Set up the device.
        device = ipc_device
        device.set_current()

        # Allocate, fill a buffer.
        mr = ipc_pool_memory_resource
        stream = device.default_stream
        pgen = PatternGen(device, NBYTES, stream=stream)
        # Stop children before closing their shared buffers, including on failure.
        with contextlib.ExitStack() as stack, contextlib.ExitStack() as children:
            drain_on_exit(stack, stream)
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream))
            pgen.fill_buffer(buffer, seed=0)
            stream.sync()

            # Set up communication.
            recv_bc, send_bc = (stack.enter_context(conn) for conn in mp.Pipe(duplex=False))
            event_b, event_c = [mp.Event() for _ in range(2)]

            # Spawn B and C.
            proc_b = mp.Process(target=self.process_b_main, args=(buffer, send_bc, event_b))
            proc_c = mp.Process(target=self.process_c_main, args=(recv_bc, event_c))
            children.callback(proc_b.close)
            children.callback(proc_c.close)
            children.callback(kill_subprocesses, proc_b, proc_c)
            proc_b.start()
            proc_c.start()
            send_bc.close()
            recv_bc.close()

            # Wait for C to signal completion, then let B finish and join both.
            # Gather all state (event result + joins + survivor kills) before
            # asserting so cleanup happens regardless of which check fires.
            completed = event_c.wait(timeout=CHILD_TIMEOUT_SEC)
            event_b.set()  # b can finish now
            proc_b.join(timeout=CHILD_TIMEOUT_SEC)
            proc_c.join(timeout=CHILD_TIMEOUT_SEC)
            survivors = kill_subprocesses(proc_b, proc_c)
            assert completed, "process C did not signal completion within timeout"
            assert not survivors, f"timed out waiting on: {[p.name for p in survivors]}"
            assert proc_b.exitcode == 0
            assert proc_c.exitcode == 0

            # Verify that C’s operations are visible.
            pgen.verify_buffer(buffer, seed=1)

    def process_b_main(self, buffer, connection, event_b):
        # Process B: receive buffer from A then forward it to C.
        device = Device()
        device.set_current()
        stream = device.default_stream
        with contextlib.ExitStack() as stack, ipc_send_scope() as send_ipc:
            drain_on_exit(stack, stream)
            stack.enter_context(buffer)
            stack.enter_context(connection)
            send_ipc(connection, buffer)

            # Keep the exporter alive during the bounded wait for C.
            event_b.wait(timeout=CHILD_TIMEOUT_SEC)

    def process_c_main(self, connection, event_c):
        # Process C: receive buffer from B then fill it.
        device = Device()
        device.set_current()
        stream = device.default_stream
        with contextlib.ExitStack() as stack:
            drain_on_exit(stack, stream)
            stack.enter_context(connection)
            buffer = stack.enter_context(receive_with_timeout(connection))
            pgen = PatternGen(device, NBYTES, stream=stream)
            pgen.fill_buffer(buffer, seed=1)

        # Signal A that the work is complete.
        event_c.set()
