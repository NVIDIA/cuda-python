# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for the ``memory_ipc/`` tests.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

import contextlib
import functools
import gc
import json
import os
import pickle
import socket
import threading
import time
from contextlib import closing

import pytest

from cuda.bindings import driver
from cuda.core import (
    Buffer,
    Device,
    DeviceMemoryResource,
    DeviceMemoryResourceOptions,
    VirtualMemoryResource,
    VirtualMemoryResourceOptions,
)
from cuda.core._device import _device_from_uuid
from cuda.core._memory._ipc import (
    VirtualMemoryFabricBufferDescriptor,
    VirtualMemoryFdBufferDescriptor,
)
from cuda.core._memory._virtual_memory_resource import VirtualMemoryBuffer
from cuda.core._utils.cuda_utils import CUDAError, handle_return
from cuda.core.utils import StridedMemoryView
from helpers.buffers import fill_device_bytes, read_device_bytes
from helpers.child_processes import (
    CHILD_TIMEOUT_SEC,
    child_timeout_sec,
    receive_with_timeout,
)
from helpers.constants import CHILD_THREADS, POOL_SIZE
from helpers.contexts import assert_no_cuda_warning
from helpers.memory import buffer_access_flags, drain_on_exit
from helpers.misc import run_in_threads

DURATION_SEC = 1.0
NBYTES = 64
PATTERN = 0x5A


def ipc_concurrent_import_child(queue):
    device = Device()
    device.set_current()
    mr = queue.get()
    descriptor = queue.get()

    # One descriptor for every thread is enough: the mutex is taken before the
    # pointer cache is consulted, so a thread that would have been a cache hit
    # still blocks on the lock while holding the GIL.
    barrier = threading.Barrier(CHILD_THREADS)

    def importer():
        # A current context, so the import succeeds and nothing is reported.
        Device().set_current()
        barrier.wait()
        Buffer.from_ipc_descriptor(mr, descriptor, stream=device.default_stream).close()

    try:
        run_in_threads([importer] * CHILD_THREADS, barrier=barrier)
    finally:
        # Drain the imported frees before the exporter frees its allocation.
        device.sync()


def ipc_import_race_child(queue):
    device = Device()
    device.set_current()
    mr = queue.get()
    descriptor = queue.get()
    # A VirtualMemoryResource rounds the allocation up to its granularity.
    nbytes = queue.get()

    barrier = threading.Barrier(CHILD_THREADS)
    iterations = [0] * CHILD_THREADS

    def worker(index):
        Device().set_current()
        stream = Device().create_stream()
        local = Device().memory_resource.allocate(nbytes, stream=stream)
        try:
            barrier.wait()
            deadline = time.monotonic() + DURATION_SEC
            # A failing worker aborts the barrier, which stops the others early.
            while time.monotonic() < deadline and not barrier.broken:
                with Buffer.from_ipc_descriptor(mr, descriptor, stream=stream) as buffer:
                    local.copy_from(buffer, stream=stream)
                    stream.sync()
                iterations[index] += 1
        finally:
            local.close(stream)
            stream.sync()

    run_in_threads([functools.partial(worker, i) for i in range(CHILD_THREADS)], barrier=barrier)
    assert all(iterations), iterations
    device.sync()


def ipc_duplicate_import_child(log, queue):
    log.prefix = " child: "
    log("ready")
    device = Device()
    device.set_current()
    mr = queue.get()
    buffer_desc1 = queue.get()
    buffer_desc2 = queue.get()

    # The closes below are the sequence under test; the stack repeats them as
    # no-ops, and releases the first import if the second fails.
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, device)
        # Import the same buffer twice - should return same handle due to cache
        buffer1 = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_desc1, stream=device.default_stream))
        buffer2 = stack.enter_context(Buffer.from_ipc_descriptor(mr, buffer_desc2, stream=device.default_stream))

        log(f"buffer1.handle = {buffer1.handle}")
        log(f"buffer2.handle = {buffer2.handle}")
        log(f"same handle: {buffer1.handle == buffer2.handle}")

        # Close both - should not crash
        buffer1.close()
        log("buffer1 closed")

        buffer2.close()
        log("buffer2 closed")
    log("done")


def check_import_error(exc):
    # The driver's status for a bad handle varies with the IMEX setup; the note is cuda.core's and does not.
    notes = " ".join(exc.__notes__)
    for detail in ("stale", "exporting buffer was closed", "forged", "different IMEX channel"):
        assert detail in notes


def exchange(owner_uuid, payload):
    device = _device_from_uuid(owner_uuid)
    device.set_current()
    buf = (
        Buffer.from_ipc_descriptor(
            VirtualMemoryResource(device, VirtualMemoryResourceOptions(handle_type="fabric")),
            payload,
            stream=device.default_stream,
        )
        if isinstance(payload, VirtualMemoryFabricBufferDescriptor)
        else payload
    )
    with buf:
        seen = read_device_bytes(buf, size=16)
        fill_device_bytes(buf, 0x62)
    return seen


def child_exchange(owner_uuid, mode, incoming, outgoing):
    timeout = child_timeout_sec()
    if mode == "queue":
        payload = incoming.get(timeout=timeout)
    elif mode == "pipe":
        assert incoming.poll(timeout), "no payload from parent"
        payload = incoming.recv()
    else:
        payload = incoming
    outgoing.send(exchange(owner_uuid, payload))
    outgoing.close()


def child_stale_queue(queue, ready, outgoing):
    timeout = child_timeout_sec()
    assert ready.wait(timeout), "parent did not release the export"
    try:
        buf = queue.get(timeout=timeout)
    except CUDAError as exc:
        check_import_error(exc)
        outgoing.send("stale")
    else:
        buf.close()
        raise AssertionError("queued fabric buffer pinned the allocation")
    assert queue.get(timeout=timeout) == "next item"
    outgoing.close()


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


def many_chunk_child(device_id, desc, gran, queue):
    device = Device(device_id)
    device.set_current()
    mr = vmm_resource(device)
    with assert_no_cuda_warning():
        imported = Buffer.from_ipc_descriptor(mr, desc, stream=device.default_stream)
        assert isinstance(imported, VirtualMemoryBuffer)
        assert imported.is_mapped
        assert imported.size == 3 * gran
        chunks = [read_device_bytes(imported, offset=i * gran, size=16) for i in range(3)]
        fill_device_bytes(imported, 0x44, offset=2 * gran, size=gran)
        ptr = int(imported.handle)
        imported.close()
        released = not is_mapped(ptr)
    queue.put({"chunks": chunks, "released": released})


def second_device_import_child(id0, id1, desc, peers_possible, queue):
    dev0, dev1 = Device(id0), Device(id1)
    dev1.set_current()
    result = {}

    # A resource for the wrong device: refused with the device ids named.
    with pytest.raises(ValueError) as info:
        Buffer.from_ipc_descriptor(vmm_resource(dev0), desc, stream=dev0.default_stream)
    result["wrong_device"] = str(info.value)

    # The owning device, without peers: only that device can reach the memory.
    imported = Buffer.from_ipc_descriptor(vmm_resource(dev1), desc, stream=dev1.default_stream)
    result["device_id"] = imported.device_id
    result["access_without_peers"] = (buffer_access_flags(imported, id1), buffer_access_flags(imported, id0))
    result["data"] = read_device_bytes(imported, offset=0, size=16)
    imported.close()

    # With the other device as a peer, it can read the import directly.
    if peers_possible:
        imported = Buffer.from_ipc_descriptor(vmm_resource(dev1, peers=[id0]), desc, stream=dev1.default_stream)
        result["access_with_peers"] = (buffer_access_flags(imported, id1), buffer_access_flags(imported, id0))
        dev0.set_current()
        result["peer_read"] = read_device_bytes(imported, offset=0, size=16)
        dev1.set_current()
        imported.close()
    queue.put(result)


def fd_lifetime_child(device_id, to_child, from_child):
    device = Device(device_id)
    device.set_current()
    mr = vmm_resource(device)
    desc = to_child.get(timeout=CHILD_TIMEOUT_SEC)
    # A first import lets the driver finish any lazy initialization before counting.
    Buffer.from_ipc_descriptor(mr, desc, stream=device.default_stream).close()
    counts = {"with_descriptor": settled_open_fds()}
    imported = Buffer.from_ipc_descriptor(mr, desc, stream=device.default_stream)
    counts["after_import"] = open_fds()
    del desc
    gc.collect()
    counts["after_release"] = open_fds()
    counts["data"] = read_device_bytes(
        imported, offset=0, size=16
    )  # the import, not the descriptor, holds the memory now
    imported.close()
    counts["after_close"] = open_fds()
    from_child.put(counts)


def forkserver_queue_child(device_id, to_child, from_child):
    device = Device(device_id)
    device.set_current()
    buffer = to_child.get(timeout=CHILD_TIMEOUT_SEC)
    from_child.put(read_device_bytes(buffer, offset=0, size=16))
    fill_device_bytes(buffer, 0x6D)
    buffer.close()


def raw_fd_transport_child(device_id, sock, queue):
    device = Device(device_id)
    device.set_current()
    with sock:
        msg, fds, _flags, _addr = socket.recv_fds(sock, 4096, 16)
    header = json.loads(msg)
    desc = VirtualMemoryFdBufferDescriptor.from_fds(fds, header["sizes"], size=header["size"])
    for fd in fds:
        os.close(fd)  # from_fds duplicated them; the received ones are ours to close
    imported = Buffer.from_ipc_descriptor(vmm_resource(device), desc, stream=device.default_stream)
    gran = header["sizes"][0]
    result = {
        "low": read_device_bytes(imported, offset=0, size=16),
        "high": read_device_bytes(imported, offset=gran, size=16),
        "sizes": list(desc.sizes),
        "size": desc.size,
    }
    fill_device_bytes(imported, 0x75, size=gran)
    imported.close()
    queue.put(result)


def empty_buffer_child(device_id, desc, queue):
    device = Device(device_id)
    device.set_current()
    imported = Buffer.from_ipc_descriptor(vmm_resource(device), desc, stream=device.default_stream)
    queue.put({"size": imported.size, "is_mapped": imported.is_mapped})
    imported.close()


def dlpack_consumer_child(device_id, imported, queue):
    Device(device_id).set_current()
    assert isinstance(imported, VirtualMemoryBuffer)
    assert imported.is_mapped
    view = StridedMemoryView.from_dlpack(imported, stream_ptr=-1)
    result = {
        "dl_device": tuple(imported.__dlpack_device__()),
        "shape": tuple(view.shape),
        "device_id": view.device_id,
        "is_device_accessible": view.is_device_accessible,
        "ptr_matches": view.ptr == int(imported.handle),
        "first_bytes": read_device_bytes(imported, offset=0, size=16),
    }
    del view
    imported.close()
    queue.put(result)


def forkserver_child(device_id, buffer, report):
    """Read the parent's pattern from the imported buffer, then write a new one."""
    device = Device(device_id)
    device.set_current()
    report.put(read_device_bytes(buffer, offset=0, size=16))
    fill_device_bytes(buffer, 0x6C)
    buffer.close()


def vmm_resource(device, **options):
    options.setdefault("handle_type", "posix_fd")
    return VirtualMemoryResource(device, config=VirtualMemoryResourceOptions(**options))


def is_mapped(ptr):
    """Whether the driver still has a mapping at ``ptr``."""
    status, handle = driver.cuMemRetainAllocationHandle(ptr)
    if status == driver.CUresult.CUDA_SUCCESS:
        handle_return(driver.cuMemRelease(handle))
        return True
    return False


def open_fds():
    return len(os.listdir("/proc/self/fd"))


def settled_open_fds():
    """The open file descriptor count after a garbage collection.

    Objects left by earlier tests may still hold file descriptors (child
    pipes, queues, descriptors), and ``init_cuda`` no longer collects at
    every teardown. Collecting here keeps a baseline stable against a
    collection that the test itself triggers later.
    """
    gc.collect()
    return open_fds()
