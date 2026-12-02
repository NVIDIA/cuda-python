# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack, closing

import pytest
from helpers.buffers import compare_equal_buffers, make_scratch_buffer, prefix_view
from helpers.child_processes import child_exporter, child_timeout_sec, receive_with_timeout
from helpers.latch import LatchKernel
from helpers.logging import TimestampedLogger

from cuda.core import Device, EventOptions

ENABLE_LOGGING = False  # Set True for test debugging and development
CHILD_TIMEOUT_SEC = child_timeout_sec()
NBYTES = 64


# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


@pytest.mark.skipif(Device().compute_capability.major < 7, reason="__nanosleep is only available starting Volta (sm70)")
class TestEventIpc:
    """Check the basic usage of IPC-enabled events with a latch kernel."""

    def test_main(self, ipc_device, ipc_memory_resource):
        log = TimestampedLogger(prefix="parent: ", enabled=ENABLE_LOGGING)
        device = ipc_device
        mr = ipc_memory_resource
        stream1 = device.create_stream()
        # The child's reply releases the latch. The timeout must outlast the parent's
        # waits below, so that it can only expire after the parent has given up.
        latch = LatchKernel(device, timeout_sec=4 * CHILD_TIMEOUT_SEC)

        # Prepare scratch buffers.
        target = make_scratch_buffer(device, 0, NBYTES)
        ones = make_scratch_buffer(device, 1, NBYTES)
        twos = make_scratch_buffer(device, 2, NBYTES)

        with ExitStack() as stack:
            # Allocate the buffer and send it to the child.
            buffer = stack.enter_context(mr.allocate(NBYTES, stream=stream1))

            # The child must be gone before the buffer closes; it may still write to the allocation.
            with child_exporter(self.child_main, log) as conn:
                log("sending buffer")
                conn.send(buffer)

                # The latch timeout must cover only the child's event wait and copy, not
                # its startup and buffer import, which can be slow.
                log("waiting for child to be ready")
                assert receive_with_timeout(conn) == "ready"

                # Stream 1:
                log("enqueuing latch kernel on stream1")
                latch.launch(stream1)
                # A failed run must not leave the latch spinning into teardown and later tests.
                stack.callback(latch.release)
                log("enqueuing copy on stream1")
                prefix_view(buffer, NBYTES).copy_from(ones, stream=stream1)

                ipc_event_options = EventOptions(ipc_enabled=True)
                e = stream1.record(options=ipc_event_options)
                log(f"recorded event ({hex(e.handle)})")
                conn.send(e)
                log("sent event")

                # Wait on the child.
                log("waiting for child")
                assert receive_with_timeout(conn) is None

                log("releasing stream1")
                latch.release()
            log("done")

            # Finish up.
            target.copy_from(prefix_view(buffer, NBYTES), stream=stream1)
            stream1.sync()
            assert compare_equal_buffers(target, twos)
            assert not latch.timed_out, "the latch timed out instead of being released after the child replied"

    def child_main(self, conn, log):
        log.prefix = " child: "
        device = Device()
        device.set_current()
        stream2 = device.create_stream()
        twos = make_scratch_buffer(device, 2, NBYTES)
        buffer = receive_with_timeout(conn)
        log("got buffer")
        log("ready")
        conn.send("ready")
        e = receive_with_timeout(conn)
        log(f"got event ({hex(e.handle)})")
        stream2.wait(e)
        log("enqueuing copy on stream2")
        prefix_view(buffer, NBYTES).copy_from(twos, stream=stream2)
        log("signaling parent")
        conn.send(None)
        # Free the imported buffer after the copy; the sync drains both before
        # the exporter frees its allocation.
        buffer.close(stream2)
        log("waiting")
        stream2.sync()
        log("done")


@pytest.mark.flaky(reruns=2)
def test_event_is_monadic(ipc_event_device):
    """Check that IPC-enabled events are always bound and cannot be reset."""
    device = ipc_event_device
    with pytest.raises(TypeError, match=r"^IPC-enabled events must be bound; use Stream.record for creation\.$"):
        device.create_event(EventOptions(ipc_enabled=True))

    stream = device.create_stream()
    e = stream.record(options=EventOptions(ipc_enabled=True))
    with pytest.raises(
        TypeError,
        match=r"^IPC-enabled events should not be re-recorded, instead create a new event by supplying options\.$",
    ):
        stream.record(e)


@pytest.mark.flaky(reruns=2)
@pytest.mark.parametrize(
    "options", [{"ipc_enabled": True, "timing_enabled": True}, EventOptions(ipc_enabled=True, timing_enabled=True)]
)
def test_event_timing_disabled(ipc_event_device, options):
    """Check that IPC-enabled events cannot be created with timing enabled."""
    device = ipc_event_device
    stream = device.create_stream()
    with pytest.raises(TypeError, match=r"^IPC-enabled events cannot use timing\.$"):
        stream.record(options=options)


class TestIpcEventProperties:
    """
    Check that an imported event preserves its properties and can be
    synchronized and queried in the child process.
    """

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("blocking_sync", [True, False])
    @pytest.mark.parametrize("use_options_cls", [True, False])
    @pytest.mark.parametrize("use_option_kw", [True, False])
    def test_main(self, ipc_event_device, blocking_sync, use_options_cls, use_option_kw):
        device = ipc_event_device
        stream = device.create_stream()

        # Create an event and send it.
        options = (
            EventOptions(ipc_enabled=True, blocking_sync=blocking_sync)
            if use_options_cls
            else {"ipc_enabled": True, "blocking_sync": blocking_sync}
        )
        e = stream.record(options=options) if use_option_kw else stream.record(None, options)
        with child_exporter(self.child_main) as conn:
            conn.send(e)

            # Check its properties.
            props = receive_with_timeout(conn)
        assert props == {
            "ipc_descriptor": e.ipc_descriptor,
            "is_ipc_enabled": True,
            "is_timing_enabled": False,
            "is_blocking_sync": blocking_sync,
            "device": None,
            "context": None,
            "is_done": True,
        }
        # Verify that an IPC-enabled event can gate a stream in this process.
        stream.wait(e)
        stream.sync()

    def child_main(self, conn):
        device = Device()
        device.set_current()

        # Get the event. The parent keeps the original alive until the child exits.
        e = receive_with_timeout(conn)
        # The imported event can gate a stream here, not only synchronize the host.
        with closing(device.create_stream()) as stream:
            stream.wait(e)
            stream.sync()
        e.sync()

        # Send its properties.
        conn.send(
            {
                "ipc_descriptor": e.ipc_descriptor,
                "is_ipc_enabled": e.is_ipc_enabled,
                "is_timing_enabled": e.is_timing_enabled,
                "is_blocking_sync": e.is_blocking_sync,
                "device": e.device,
                "context": e.context,
                "is_done": e.is_done,
            }
        )
