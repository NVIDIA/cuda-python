# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for virtual memory (VMM) IPC over file descriptors and fabric handles.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

import gc
import json
import os
import socket

import pytest

from cuda.core import (
    Buffer,
    Device,
    VirtualMemoryResource,
    VirtualMemoryResourceOptions,
)
from cuda.core._device import _device_from_uuid
from cuda.core._memory._ipc import (
    VirtualMemoryFabricBufferDescriptor,
    VirtualMemoryFdBufferDescriptor,
)
from cuda.core._memory._virtual_memory_resource import VirtualMemoryBuffer
from cuda.core._utils.cuda_utils import CUDAError
from cuda.core.utils import StridedMemoryView
from helpers.buffers import fill_device_bytes, read_device_bytes
from helpers.child_processes import (
    CHILD_TIMEOUT_SEC,
    child_timeout_sec,
    open_fds,
    settled_open_fds,
)
from helpers.contexts import assert_no_cuda_warning
from helpers.memory import buffer_access_flags, is_mapped, vmm_resource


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
