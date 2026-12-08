# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for VMM fabric tests (test_vmm_fabric.py).

Defined here rather than in the test module so that multiprocessing.spawn
and mp.Pool can import them regardless of the working directory.  Note that
``_exchange`` is used as both a direct child target (via ``mp.Pool.apply_async``)
and called from within ``_child_exchange``, so it must be here too.
"""

from cuda.core import Buffer, VirtualMemoryResource, VirtualMemoryResourceOptions
from cuda.core._device import _device_from_uuid
from cuda.core._memory._ipc import VirtualMemoryFabricBufferDescriptor
from cuda.core._utils.cuda_utils import CUDAError
from helpers.buffers import fill_device_bytes, read_device_bytes
from helpers.child_processes import child_timeout_sec


def _check_import_error(exc):
    # The driver's status for a bad handle varies with the IMEX setup; the note is cuda.core's and does not.
    notes = " ".join(exc.__notes__)
    for detail in ("stale", "exporting buffer was closed", "forged", "different IMEX channel"):
        assert detail in notes


def _exchange(owner_uuid, payload):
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


def _child_exchange(owner_uuid, mode, incoming, outgoing):
    timeout = child_timeout_sec()
    if mode == "queue":
        payload = incoming.get(timeout=timeout)
    elif mode == "pipe":
        assert incoming.poll(timeout), "no payload from parent"
        payload = incoming.recv()
    else:
        payload = incoming
    outgoing.send(_exchange(owner_uuid, payload))
    outgoing.close()


def _child_stale_queue(queue, ready, outgoing):
    timeout = child_timeout_sec()
    assert ready.wait(timeout), "parent did not release the export"
    try:
        buf = queue.get(timeout=timeout)
    except CUDAError as exc:
        _check_import_error(exc)
        outgoing.send("stale")
    else:
        buf.close()
        raise AssertionError("queued fabric buffer pinned the allocation")
    assert queue.get(timeout=timeout) == "next item"
    outgoing.close()
