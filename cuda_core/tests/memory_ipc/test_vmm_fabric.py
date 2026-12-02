# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-node VMM sharing with plain fabric handles (issue #2980)."""

import gc
import multiprocessing as mp
import os
import pickle
from contextlib import ExitStack, closing

import pytest
from helpers.buffers import fill_device_bytes, read_device_bytes
from helpers.child_processes import child_timeout_sec, kill_subprocesses, warmup_multiprocessing

from cuda.bindings import driver
from cuda.core import Buffer, Device, VirtualMemoryResource, VirtualMemoryResourceOptions
from cuda.core._device import _device_from_uuid
from cuda.core._memory._ipc import VirtualMemoryFabricBufferDescriptor
from cuda.core._utils.cuda_utils import CUDAError
from cuda_python_test_helpers import IS_WINDOWS, IS_WSL

CHILD_TIMEOUT_SEC = child_timeout_sec()
pytestmark = pytest.mark.parallel_threads_limit(4)


def _resource(device, **options):
    options.setdefault("handle_type", "fabric")
    return VirtualMemoryResource(device, VirtualMemoryResourceOptions(**options))


def _check_import_error(exc):
    # The driver's status for a bad handle varies with the IMEX setup; the note is cuda.core's and does not.
    notes = " ".join(exc.__notes__)
    for detail in ("stale", "exporting buffer was closed", "forged", "different IMEX channel"):
        assert detail in notes


def _exchange(owner_uuid, payload):
    device = _device_from_uuid(owner_uuid)
    device.set_current()
    buf = (
        Buffer.from_ipc_descriptor(_resource(device), payload, stream=device.default_stream)
        if isinstance(payload, VirtualMemoryFabricBufferDescriptor)
        else payload
    )
    with buf:
        seen = read_device_bytes(buf, size=16)
        fill_device_bytes(buf, 0x62)
    return seen


def _child_exchange(owner_uuid, mode, incoming, outgoing):
    if mode == "queue":
        payload = incoming.get(timeout=CHILD_TIMEOUT_SEC)
    elif mode == "pipe":
        assert incoming.poll(CHILD_TIMEOUT_SEC), "no payload from parent"
        payload = incoming.recv()
    else:
        payload = incoming
    outgoing.send(_exchange(owner_uuid, payload))
    outgoing.close()


def _round_trip(mode, owner_uuid, payload):
    if mode == "pool":
        with mp.Pool(1) as pool:
            return pool.apply_async(_exchange, (owner_uuid, payload)).get(timeout=CHILD_TIMEOUT_SEC)
    with ExitStack() as stack:
        receive, send = mp.Pipe(duplex=False)
        stack.enter_context(receive)
        stack.enter_context(send)
        if mode == "queue":
            incoming = mp.Queue()
            stack.callback(incoming.join_thread)
            stack.callback(incoming.close)
            child_input = incoming
        elif mode == "pipe":
            child_input, incoming = mp.Pipe(duplex=False)
            stack.enter_context(child_input)
            stack.enter_context(incoming)
        else:
            child_input = payload
        process = stack.enter_context(
            closing(mp.Process(target=_child_exchange, args=(owner_uuid, mode, child_input, send)))
        )
        try:
            process.start()
            send.close()
            if mode == "queue":
                incoming.put(payload)
            elif mode == "pipe":
                child_input.close()
                incoming.send(payload)
            assert receive.poll(CHILD_TIMEOUT_SEC), "child did not respond"
            result = receive.recv()
            process.join(timeout=CHILD_TIMEOUT_SEC)
        finally:
            survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode == 0
        return result


# This test is not currently run in any CI job
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_export_shape(vmm_fabric_device):
    device = vmm_fabric_device
    mr = _resource(device)
    with mr.allocate(1) as first, mr.modify_allocation(first, 2 * first.size) as grown:
        desc = grown.ipc_descriptor
        assert desc.handle_type == "fabric"
        assert desc.owner_uuid == device.uuid
        assert desc.sizes == (first.size, first.size)
        assert desc.size == grown.size == sum(desc.sizes)
        assert all(isinstance(handle, bytes) and len(handle) == 64 for handle in desc.handles)
        assert len(desc.handles) == 2
        assert desc.handles[0] != desc.handles[1]
        assert (
            desc == grown.ipc_descriptor
        )  # the driver caches the packet per allocation; the export zeroes its padding
        assert pickle.loads(pickle.dumps(desc)) == desc  # noqa: S301  our own plain data
        prefix = VirtualMemoryFabricBufferDescriptor.from_handles(desc.handles, desc.sizes, size=1)
        with Buffer.from_ipc_descriptor(mr, prefix, stream=device.default_stream) as alias:
            assert alias.size == 1 < sum(prefix.sizes)
        assert not hasattr(desc, "fds")
    with mr.allocate(0) as empty:
        desc = empty.ipc_descriptor
        assert (desc.handles, desc.sizes, desc.size) == ((), (), 0)
        with Buffer.from_ipc_descriptor(mr, desc, stream=device.default_stream) as alias:
            assert alias.is_mapped and alias.size == 0


@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_descriptor_pickle_and_validation():
    descriptor = VirtualMemoryFabricBufferDescriptor
    with pytest.raises(RuntimeError, match="cannot be instantiated directly"):
        descriptor()
    desc = descriptor.from_handles([bytes(64)], [4096], size=2048, owner_uuid="owner")
    rebuilt = pickle.loads(pickle.dumps(desc))  # noqa: S301  our own plain data
    assert rebuilt == desc and rebuilt is not desc
    assert hash(rebuilt) == hash(desc)
    assert rebuilt.owner_uuid == "owner"
    assert desc == descriptor.from_handles(desc.handles, desc.sizes, size=desc.size, owner_uuid="other")
    assert desc != descriptor.from_handles(desc.handles, desc.sizes)
    assert desc != descriptor.from_handles([b"x" * 64], desc.sizes, size=desc.size)
    assert desc != descriptor.from_handles(desc.handles, [8192], size=desc.size)
    assert desc != object()
    assert descriptor.from_handles(desc.handles, desc.sizes).size == 4096
    for handles, sizes, size in (
        ([bytes(63)], [4096], None),
        ([bytes(65)], [4096], None),
        ([bytearray(64)], [4096], None),
        ([bytes(64)], [], None),
        ([bytes(64)], [0], None),
        ([bytes(64)], [-1], None),
        ([bytes(64)], [1.5], None),
        ([bytes(64)], [4096], 4097),
        ([bytes(64)], [4096], -1),
        ([bytes(64)], [4096], 1.5),
    ):
        with pytest.raises(ValueError):
            descriptor.from_handles(handles, sizes, size=size)


# This test is not currently run in any CI job
@pytest.mark.parametrize("mode", ["queue", "pipe", "argument", "pool"])
@pytest.mark.parametrize("send_buffer", [False, True], ids=["descriptor", "buffer"])
@pytest.mark.thread_unsafe(reason="counts process-global file descriptors")
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_cross_process(vmm_fabric_device, mode, send_buffer):
    warmup_multiprocessing()
    device = vmm_fabric_device
    with _resource(device).allocate(1) as buf:
        fill_device_bytes(buf, 0x51)
        gc.collect()
        before = len(os.listdir("/proc/self/fd"))
        payload = buf if send_buffer else buf.ipc_descriptor
        assert len(os.listdir("/proc/self/fd")) == before
        assert _round_trip(mode, device.uuid, payload) == b"\x51" * 16
        assert read_device_bytes(buf, size=16) == b"\x62" * 16
        gc.collect()
        assert len(os.listdir("/proc/self/fd")) == before


# This test is not currently run in any CI job
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_second_gpu_and_wrong_owner(vmm_fabric_device_x2):
    owner, peer = vmm_fabric_device_x2
    if not peer.can_access_peer(owner):
        pytest.skip("Second device cannot access the owner's memory")
    mr = _resource(owner, peers=[peer.device_id])
    with mr.allocate(1) as buf:
        fill_device_bytes(buf, 0x53)
        desc = buf.ipc_descriptor
        with pytest.raises(ValueError) as info:
            Buffer.from_ipc_descriptor(_resource(peer), desc, stream=peer.default_stream)
        assert f"memory belongs to the device with UUID {owner.uuid}" in str(info.value)
        assert f"which is device {owner.device_id} in this process" in str(info.value)
        hidden_owner = VirtualMemoryFabricBufferDescriptor.from_handles(
            desc.handles, desc.sizes, size=desc.size, owner_uuid="missing-owner"
        )
        with pytest.raises(ValueError, match="UUID missing-owner, which is not visible in this process"):
            Buffer.from_ipc_descriptor(_resource(peer), hidden_owner, stream=peer.default_stream)
        with Buffer.from_ipc_descriptor(mr, desc, stream=owner.default_stream) as alias:
            # set_current replaces the top of the context stack, so switch back the same way.
            peer.set_current()
            try:
                assert read_device_bytes(alias, size=16) == b"\x53" * 16
                fill_device_bytes(alias, 0x54)
            finally:
                owner.set_current()
            assert read_device_bytes(buf, size=16) == b"\x54" * 16
            buf.close()
            assert read_device_bytes(alias, size=16) == b"\x54" * 16  # the imported allocation owns a reference


@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_handle_type_mismatch(vmm_ipc_device):
    device = vmm_ipc_device
    if not device.properties.handle_type_fabric_supported:
        pytest.skip("Device does not support fabric handles")
    fabric, fd = _resource(device), _resource(device, handle_type="posix_fd")
    # Empty descriptors would need no import call; even these must reject a mismatch.
    for exporting, importing in ((fabric, fd), (fd, fabric)):
        with exporting.allocate(0) as buf, pytest.raises(ValueError, match="configured like the exporter's"):
            Buffer.from_ipc_descriptor(importing, buf.ipc_descriptor, stream=device.default_stream)


# Fixed patterns: a random first byte of 0x01 would read as the driver's own handle type and take another error path.
# This test is not currently run in any CI job
@pytest.mark.parametrize("handle", [bytes(64), b"\xff" * 64], ids=["zero", "ones"])
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_garbage(vmm_fabric_device, handle):
    device = vmm_fabric_device
    mr = _resource(device)
    with mr.allocate(1) as buf:
        desc = VirtualMemoryFabricBufferDescriptor.from_handles([handle], [buf.size])
        with pytest.raises(CUDAError) as info:
            Buffer.from_ipc_descriptor(mr, desc, stream=device.default_stream)
        _check_import_error(info.value)


# This test is not currently run in any CI job
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_stale_descriptor(vmm_fabric_device):
    device = vmm_fabric_device
    mr = _resource(device)
    with mr.allocate(1) as buf:
        desc = buf.ipc_descriptor
    with pytest.raises(CUDAError) as info:
        Buffer.from_ipc_descriptor(mr, desc, stream=device.default_stream)
    _check_import_error(info.value)


# This test is not currently run in any CI job
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_reexport_imported_derivatives(vmm_fabric_device):
    device = vmm_fabric_device
    mr = _resource(device)
    with ExitStack() as stack:
        buf = stack.enter_context(mr.allocate(1))
        alias = stack.enter_context(Buffer.from_ipc_descriptor(mr, buf.ipc_descriptor, stream=device.default_stream))
        same = stack.enter_context(mr.modify_allocation(alias, alias.size))
        smaller_request = stack.enter_context(mr.modify_allocation(alias, 1))
        grown = stack.enter_context(mr.modify_allocation(alias, 2 * alias.size))
        for imported in (alias, same, smaller_request, grown):
            with pytest.raises(RuntimeError, match="imported from another process"):
                _ = imported.ipc_descriptor
            with pytest.raises(RuntimeError, match="imported from another process"):
                pickle.dumps(imported)


# This test is not currently run in any CI job
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_buffer_pickle(vmm_fabric_device):
    device = vmm_fabric_device
    mr = _resource(device)
    with mr.allocate(1) as buf:
        fill_device_bytes(buf, 0x55)
        with pickle.loads(pickle.dumps(buf)) as alias:  # noqa: S301  our own live buffer
            assert alias.is_mapped
            assert read_device_bytes(alias, size=16) == b"\x55" * 16
            fill_device_bytes(alias, 0x56)
        assert read_device_bytes(buf, size=16) == b"\x56" * 16


def _child_stale_queue(queue, ready, outgoing):
    assert ready.wait(CHILD_TIMEOUT_SEC), "parent did not release the export"
    try:
        buf = queue.get(timeout=CHILD_TIMEOUT_SEC)
    except CUDAError as exc:
        _check_import_error(exc)
        outgoing.send("stale")
    else:
        buf.close()
        raise AssertionError("queued fabric buffer pinned the allocation")
    assert queue.get(timeout=CHILD_TIMEOUT_SEC) == "next item"
    outgoing.close()


# This test is not currently run in any CI job
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_queued_buffer_does_not_pin(vmm_fabric_device):
    device = vmm_fabric_device
    mr = _resource(device)
    with ExitStack() as stack:
        buf = stack.enter_context(mr.allocate(1))
        unaffected = stack.enter_context(mr.allocate(1))
        fill_device_bytes(unaffected, 0x57)
        queue = mp.Queue()
        stack.callback(queue.join_thread)
        stack.callback(queue.close)
        ready = mp.Event()
        receive, send = mp.Pipe(duplex=False)
        stack.enter_context(receive)
        stack.enter_context(send)
        process = stack.enter_context(closing(mp.Process(target=_child_stale_queue, args=(queue, ready, send))))
        try:
            process.start()
            send.close()
            queue.put(buf)
            queue.put("next item")
            # Finish pickling before close, but hold the child before unpickling.
            queue.close()
            queue.join_thread()
            buf.close()
            ready.set()
            assert receive.poll(CHILD_TIMEOUT_SEC), "child did not report the stale import"
            assert receive.recv() == "stale"
            process.join(timeout=CHILD_TIMEOUT_SEC)
        finally:
            survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode == 0
        assert read_device_bytes(unaffected, size=16) == b"\x57" * 16
        with mr.allocate(1) as fresh:
            fill_device_bytes(fresh, 0x58)
            assert read_device_bytes(fresh, size=16) == b"\x58" * 16


class _PropertiesWithoutFabricSupport:
    """Device properties that report no fabric handle support and delegate everything else."""

    handle_type_fabric_supported = False

    def __init__(self, properties):
        self._properties = properties

    def __getattr__(self, name):
        return getattr(self._properties, name)


@pytest.mark.skipif(IS_WINDOWS or IS_WSL, reason="Fabric IPC requires Linux")
@pytest.mark.thread_unsafe(reason="patches Device.properties for the whole process")
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_unsupported_fabric_construction(init_cuda, monkeypatch):
    # Every CI GPU supports fabric handles, so make the device report none.
    # Only the property value is faked; the constructor's check and error run.
    device = Device()
    if not device.properties.virtual_memory_management_supported:
        pytest.skip("Device does not support virtual memory management")
    properties = Device.properties
    monkeypatch.setattr(
        Device, "properties", property(lambda self: _PropertiesWithoutFabricSupport(properties.__get__(self)))
    )
    assert not device.properties.handle_type_fabric_supported
    with pytest.raises(RuntimeError) as info:
        _resource(device)
    message = str(info.value)
    assert "NVLink fabric" in message
    assert "accessible IMEX channel (/dev/nvidia-caps-imex-channels/channel*)" in message
    assert f"device {device.device_id} reports no fabric handle support" in message
