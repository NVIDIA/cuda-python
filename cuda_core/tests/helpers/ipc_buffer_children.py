# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for sharing buffers across processes with any IPC-enabled memory resource.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

import contextlib
import multiprocessing as mp
import multiprocessing.reduction
import os
import pickle
from contextlib import ExitStack, closing

import pytest

from cuda.core import (
    Buffer,
    Device,
    DeviceMemoryResource,
    DeviceMemoryResourceOptions,
    PinnedMemoryResource,
    VirtualMemoryResource,
)
from cuda.core._device import _device_from_uuid
from cuda.core._utils.cuda_utils import CUDAError
from helpers.buffers import PatternGen, prefix_view, read_device_bytes
from helpers.child_processes import (
    CHILD_TIMEOUT_SEC,
    child_timeout_sec,
    ipc_send_scope,
    receive_with_timeout,
)
from helpers.constants import POOL_SIZE
from helpers.memory import (
    buffer_access_flags,
    drain_on_exit,
    import_pool_resource,
    import_token,
    is_pool_resource,
    pool_access_by_device,
)

NBYTES = 64
PATTERN = 0x5A
FILL_VALUE = 7

# Set in each pool worker by descriptor_pool_init_worker.
_descriptor_pool_mrs = None


def _receive(obj):
    """Describe the received object in terms of device UUIDs, which do not depend on the ordinals."""
    if isinstance(obj, Device):
        return {"device_id": obj.device_id, "device_uuid": obj.uuid}
    if not isinstance(obj, Buffer):
        return {"received": type(obj).__name__}
    try:
        mr = obj.memory_resource
        report = {"device_id": obj.device_id, "device_uuid": Device(obj.device_id).uuid}
        report["data"] = read_device_bytes(obj, size=NBYTES)
        if isinstance(mr, VirtualMemoryResource):
            report["peer_uuids"] = [Device(peer).uuid for peer in mr.config.peers]
            report["peer_access"] = [buffer_access_flags(obj, peer) for peer in mr.config.peers]
        return report
    finally:
        obj.close()
        # Unpickling bound the free to the default stream of the device it made
        # current; drain it before the exporter frees its allocation.
        Device().sync()


def device_uuid_child_main(inbox, outbox):
    try:
        report = _receive(inbox.get(timeout=child_timeout_sec()))
    except Exception as exc:  # report every failure to the parent, which asserts on it
        report = {"error": type(exc).__name__, "message": str(exc)}
    outbox.put(report)


def check_device_pool_import_owner(alloc_handle, owner_uuid, exporter_id):
    with closing(alloc_handle):
        owner = _device_from_uuid(owner_uuid)
        wrong_id = exporter_id
        assert owner.device_id != wrong_id, "CUDA_VISIBLE_DEVICES did not reorder the devices in the child"

        # The wrong ordinal must fail before publication, and must still fail
        # after a successful retry has registered the imported resource.
        with pytest.raises(ValueError, match="does not match the owning device"):
            DeviceMemoryResource.from_allocation_handle(wrong_id, alloc_handle)
        with closing(DeviceMemoryResource.from_allocation_handle(owner, alloc_handle)) as mr:
            assert mr.device_id == owner.device_id
            with pytest.raises(ValueError, match="does not match the owning device"):
                DeviceMemoryResource.from_allocation_handle(wrong_id, alloc_handle)
            assert DeviceMemoryResource.from_allocation_handle(owner, alloc_handle) is mr


def export_buffer(connection, device_id):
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


def fill_imported_buffer(device, open_buffer, seed):
    """Fill the buffer returned by ``open_buffer(stream)`` with the ``seed`` pattern.

    The caller must make ``device`` current before calling this helper.
    The buffer is closed and its free drained on exit, also if the import or the fill fails.
    """
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(open_buffer(stream))
        # Keep the copy's source alive through buffer close and stream sync.
        pgen = PatternGen(device, NBYTES, stream=stream)
        pgen.fill_buffer(buffer, seed=seed)


def mempool_child(device, mr, connection):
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


def mempool_multiple_child(device, mr, seed, connection):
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


def shared_handle_descriptor_child(device, token, seed, connection):
    """Fills a shared memory buffer imported by descriptor."""
    # In this case, the device needs to be set up (passing the mr does it
    # implicitly in other tests).
    device.set_current()
    mr = import_token(device, token)
    buffer_descriptor = receive_with_timeout(connection)
    fill_imported_buffer(device, lambda stream: Buffer.from_ipc_descriptor(mr, buffer_descriptor, stream=stream), seed)


def shared_handle_buffer_child(device, token, seed, connection):
    """Fills a shared memory buffer received as an object."""
    device.set_current()

    # Register the memory resource (a pool); a VirtualMemoryResource needs
    # no registration because a buffer carries it.
    import_token(device, token)

    fill_imported_buffer(device, lambda _stream: receive_with_timeout(connection), seed)


def imported_buffer_access_child(device, mr, connection):
    device.set_current()
    stream = device.default_stream
    with ExitStack() as stack:
        drain_on_exit(stack, stream)
        buffer = stack.enter_context(receive_with_timeout(connection))
        prefix_view(buffer, NBYTES).fill(FILL_VALUE, stream=stream)


def pinned_pool_access_child(source, queue):
    if isinstance(source, PinnedMemoryResource):
        mr = source
    else:
        mr = PinnedMemoryResource.from_allocation_handle(int(source))
    queue.put(pool_access_by_device(mr))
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


def reexport_process_b(buffer, connection, event_b):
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


def reexport_process_c(connection):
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


def serialization_with_mr_child(connection, _):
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
    fill_imported_buffer(device, lambda _stream: buffer, True)


def descriptor_pool_init_worker(mrs):
    """Called during child process initialization to store received memory resources."""
    global _descriptor_pool_mrs
    _descriptor_pool_mrs = mrs


def descriptor_pool_process_buffer(mr_idx, buffer_desc):
    mr = _descriptor_pool_mrs[mr_idx]
    device = Device(mr.device_id)
    device.set_current()
    fill_imported_buffer(device, lambda stream: Buffer.from_ipc_descriptor(mr, buffer_desc, stream=stream), True)


def registry_pool_init_worker(mrs):
    # Passing mrs implicitly registers them.
    pass


def registry_pool_process_buffer(device, buffer_s):
    device.set_current()
    fill_imported_buffer(device, lambda _stream: pickle.loads(buffer_s), True)  # noqa: S301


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
