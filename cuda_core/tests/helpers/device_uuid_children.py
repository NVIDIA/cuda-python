# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for device-UUID round-trip tests (test_device_uuid.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""

from cuda.bindings import driver
from cuda.core import Buffer, Device, VirtualMemoryResource
from cuda.core._utils.cuda_utils import handle_return
from helpers.buffers import read_device_bytes
from helpers.child_processes import child_timeout_sec

NBYTES = 64
PATTERN = 0x5A


def _access_flags(buf, device_id):
    """The access a device has to ``buf``: 0 for none, 3 for read-write."""
    location = driver.CUmemLocation()
    location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    location.id = device_id
    return int(handle_return(driver.cuMemGetAccess(location, int(buf.handle))))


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
            report["peer_access"] = [_access_flags(obj, peer) for peer in mr.config.peers]
        return report
    finally:
        obj.close()
        # Unpickling bound the free to the default stream of the device it made
        # current; drain it before the exporter frees its allocation.
        Device().sync()


def _child_main(inbox, outbox):
    try:
        report = _receive(inbox.get(timeout=child_timeout_sec()))
    except Exception as exc:  # report every failure to the parent, which asserts on it
        report = {"error": type(exc).__name__, "message": str(exc)}
    outbox.put(report)
