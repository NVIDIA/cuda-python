# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for the IPC memory tests in ``memory_ipc/``.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

import contextlib
import multiprocessing as mp
import multiprocessing.reduction
import os
import pickle
from contextlib import ExitStack

import pytest

from cuda.core import (
    Buffer,
    Device,
    DeviceMemoryResource,
    PinnedMemoryResource,
    VirtualMemoryResource,
)
from cuda.core._utils.cuda_utils import CUDAError
from helpers.buffers import PatternGen, make_scratch_buffer, prefix_view
from helpers.child_processes import CHILD_TIMEOUT_SEC, receive_with_timeout
from helpers.memory import (
    drain_on_exit,
    import_pool_resource,
    is_pool_resource,
    pool_access_flags,
)

NBYTES = 64
FILL_VALUE = 7

# Set in each pool worker by descriptor_pool_init_worker.
_descriptor_pool_mrs = None


def share_token(mr):
    """What a child needs to rebuild ``mr``: a pool's class and allocation handle, or the VMM resource itself."""
    return (type(mr), mr.allocation_handle) if is_pool_resource(mr) else mr


def import_token(device, token):
    """Rebuild a memory resource in a child from :func:`share_token`'s result."""
    if isinstance(token, VirtualMemoryResource):
        return token
    cls, alloc_handle = token
    return import_pool_resource(cls, device, alloc_handle)


def pinned_pool_access(mr):
    """Map each device ID to the name of its access flags on the pinned pool of ``mr``."""
    return {device.device_id: pool_access_flags(mr, device).name for device in Device.get_all_devices()}


def mempool_child(device, mr, queue):
    device.set_current()
    if is_pool_resource(mr):
        assert mr.is_mapped
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(queue.get(timeout=CHILD_TIMEOUT_SEC))
        assert buffer.is_mapped
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.verify_buffer(buffer, seed=False)
        pgen.fill_buffer(buffer, seed=True)


def mempool_multiple_child(device, mr, seed, queue):
    # Note: passing the mr registers it so that buffers can be passed
    # directly.
    device.set_current()
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer1 = stack.enter_context(queue.get(timeout=CHILD_TIMEOUT_SEC))
        buffer2 = stack.enter_context(queue.get(timeout=CHILD_TIMEOUT_SEC))
        pgen = PatternGen(device, NBYTES, stream=stream)
        if seed == 1:
            pgen.fill_buffer(buffer1, seed=1)
        elif seed == 2:
            pgen.fill_buffer(buffer2, seed=2)


def shared_handle_descriptor_child(device, token, seed, queue):
    """Fills a shared memory buffer."""
    # In this case, the device needs to be set up (passing the mr does it
    # implicitly in other tests).
    device.set_current()
    mr = import_token(device, token)
    buffer_descriptor = queue.get(timeout=CHILD_TIMEOUT_SEC)
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_descriptor, stream=stream))
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=seed)


def shared_handle_buffer_child(device, token, seed, queue):
    """Fills a shared memory buffer."""
    device.set_current()

    # Register the memory resource (a pool); a VirtualMemoryResource needs
    # no registration because a buffer carries it.
    import_token(device, token)

    # Now get buffers.
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(queue.get(timeout=CHILD_TIMEOUT_SEC))
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=seed)


def imported_buffer_access_child(device, mr, queue):
    device.set_current()
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(queue.get(timeout=CHILD_TIMEOUT_SEC))
        prefix_view(buffer, NBYTES).fill(FILL_VALUE, stream=stream)


def pinned_pool_access_child(source, queue):
    if isinstance(source, PinnedMemoryResource):
        mr = source
    else:
        mr = PinnedMemoryResource.from_allocation_handle(int(source))
    queue.put(pinned_pool_access(mr))
    mr.close()


def pinned_buffer_second_device_child(buffer):
    with ExitStack() as stack:
        # Unpickling bound the buffer's free to the default stream of device
        # 0, current at the time, so drain device 0, not the stream used here.
        drain_on_exit(stack, Device(0))
        stack.enter_context(buffer)
        device = Device(1)
        device.set_current()
        stream = device.default_stream
        prefix_view(buffer, NBYTES).fill(FILL_VALUE, stream=stream)
        stream.sync()


def send_buffers_child(device, buffers):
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


def reexport_process_b(buffer, q_bc, event_b):
    # Process B: receive buffer from A then forward it to C.
    device = Device()
    device.set_current()
    stream = device.default_stream

    # Forward the buffer to C.
    q_bc.put(buffer)

    # Queue serialization runs in a feeder thread. Keep the buffer open
    # until C has received it and the parent releases this process.
    event_b.wait(timeout=CHILD_TIMEOUT_SEC)
    buffer.close()
    stream.sync()


def reexport_process_c(q_bc, event_c):
    # Process C: receive buffer from B then fill it.
    device = Device()
    device.set_current()

    # Get the buffer and fill it.
    buffer = q_bc.get(timeout=CHILD_TIMEOUT_SEC)
    stream = device.default_stream
    pgen = PatternGen(device, NBYTES, stream=stream)
    pgen.fill_buffer(buffer, seed=1)
    buffer.close()
    stream.sync()

    # Signal A that the work is complete.
    event_c.set()


def peer_access_not_preserved_child(mr):
    Device(1).set_current()
    assert mr.is_mapped is True
    assert mr.device_id == 1
    assert mr.peer_accessible_by == set()
    mr.peer_accessible_by = [0]
    assert mr.peer_accessible_by == {Device(0)}
    mr.peer_accessible_by = []
    assert mr.peer_accessible_by == set()
    mr.close()


def buffer_peer_access_child(mr, buffer):
    dev1 = Device(1)
    try:
        # Verify MR and buffer are mapped
        dev1.set_current()
        assert mr.is_mapped is True
        assert buffer.is_mapped is True
        assert mr.device_id == 1
        assert buffer.device_id == 1

        # Test 1: Buffer accessible from resident device (dev1) - should always work
        stream1 = dev1.default_stream
        PatternGen(dev1, NBYTES, stream=stream1).verify_buffer(buffer, seed=False)

        # Test 2: Buffer NOT accessible from dev0 initially (peer access not preserved)
        dev0 = Device(0)
        dev0.set_current()
        stream0 = dev0.default_stream
        with pytest.raises(CUDAError, match="CUDA_ERROR_INVALID_VALUE"):
            PatternGen(dev0, NBYTES, stream=stream0).verify_buffer(buffer, seed=False)

        # Test 3: Set peer access and verify buffer becomes accessible
        dev1.set_current()
        mr.peer_accessible_by = [0]
        assert mr.peer_accessible_by == {dev0}
        dev0.set_current()
        PatternGen(dev0, NBYTES, stream=stream0).verify_buffer(buffer, seed=False)

        # Test 4: Revoke peer access and verify buffer becomes inaccessible
        dev1.set_current()
        mr.peer_accessible_by = []
        assert mr.peer_accessible_by == set()
        dev0.set_current()
        with pytest.raises(CUDAError, match="CUDA_ERROR_INVALID_VALUE"):
            PatternGen(dev0, NBYTES, stream=stream0).verify_buffer(buffer, seed=False)
    finally:
        # Also when a check failed: unpickling bound the buffer's free to
        # dev1, so close and drain it there before the exporter frees it.
        dev1.set_current()
        buffer.close()
        # TODO(seberg): 2026-06: mr close may be unsafe with incomplete `buf.close()`
        dev1.sync()
        mr.close()


def serialization_with_mr_child(pipe, _):
    device = Device()
    device.set_current()

    # Memory resource.
    mr = pipe[0].get(timeout=CHILD_TIMEOUT_SEC)
    pipe[1].put(getattr(mr, "uuid", None))

    stream = device.default_stream
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        # Buffer.
        buffer = stack.enter_context(pipe[0].get(timeout=CHILD_TIMEOUT_SEC))
        if is_pool_resource(mr):
            assert buffer.memory_resource.handle == mr.handle
        else:
            # A VMM resource pickles as (device, options); the buffer's rebuilt
            # resource is equivalent, not identical.
            assert buffer.memory_resource.config == mr.config
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=True)


def object_passing_child(alloc_handle, mr1, buffer_desc, buffer):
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


def pool_process_buffer(buffer):
    device = Device(buffer.memory_resource.device_id)
    device.set_current()
    stream = device.default_stream
    # Drain the import's free after the buffer closes, also if the fill fails.
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        stack.enter_context(buffer)
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=True)


def descriptor_pool_init_worker(mrs):
    """Called during child process initialization to store received memory resources."""
    global _descriptor_pool_mrs
    _descriptor_pool_mrs = mrs


def descriptor_pool_process_buffer(mr_idx, buffer_desc):
    mr = _descriptor_pool_mrs[mr_idx]
    device = Device(mr.device_id)
    device.set_current()
    stream = device.default_stream
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_desc, stream=stream))
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=True)


def registry_pool_init_worker(mrs):
    # Passing mrs implicitly registers them.
    pass


def registry_pool_process_buffer(device, buffer_s):
    device.set_current()
    stream = device.default_stream
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(pickle.loads(buffer_s))  # noqa: S301
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=True)


def event_ipc_child(conn, log):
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


def event_properties_child(conn):
    device = Device()
    device.set_current()

    # Get the event. The parent keeps the original alive until the child exits.
    e = receive_with_timeout(conn)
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


def serialization_direct_child(conn):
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
