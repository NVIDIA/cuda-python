# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from cuda_python_test_helpers.arch_check import (
    skip_if_nvml_device_apis_unsupported,
    skip_if_nvml_unsupported,
    unsupported_before,
)

# Keep the broader device-API gate on individual tests so supported queries
# can still run on platforms with partial NVML support.
pytestmark = skip_if_nvml_unsupported

import array
import multiprocessing
import os
import re
from uuid import UUID

import helpers
import pytest

from cuda.bindings import nvml
from cuda.bindings.nvml import DeviceArch
from cuda.core import Device as CudaDevice
from cuda.core import system
from cuda.core.system import _device, typing


@pytest.fixture(autouse=True, scope="module")
def check_gpu_available():
    if system.get_num_devices() == 0:
        pytest.skip("No GPUs available to run device tests", allow_module_level=True)


def test_device_count():
    assert system.Device.get_device_count() == system.get_num_devices()


@pytest.mark.agent_authored(model="gpt-6")
def test_to_cuda_device(init_cuda, subtests):
    cuda_uuids = {device.uuid for device in CudaDevice.get_all_devices()}
    for device in system.Device.get_all_devices():
        if device.uuid_without_prefix not in cuda_uuids:
            # A physical MIG device may have no CUDA-visible counterpart.
            with pytest.raises(RuntimeError):
                device.to_cuda_device()
            continue
        cuda_device = device.to_cuda_device()
        with subtests.test(device_index=device.index, operation="uuid_mapping"):
            assert isinstance(cuda_device, CudaDevice)
            assert cuda_device.uuid == device.uuid_without_prefix

        with subtests.test(device_index=device.index, operation="pci_mapping"):
            with unsupported_before(device, None):
                pci_info = device.pci_info
            # CUDA returns a 2-byte PCI bus ID domain; NVML returns 4 bytes.
            assert cuda_device.pci_bus_id == pci_info.bus_id[4:]


def test_device_architecture():
    for device in system.Device.get_all_devices():
        device_arch = device.arch
        assert isinstance(device_arch, typing.DeviceArch)


def test_device_bar1_memory(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                bar1_memory_info = device.bar1_memory_info
            free, total, used = (
                bar1_memory_info.free,
                bar1_memory_info.total,
                bar1_memory_info.used,
            )

            assert isinstance(bar1_memory_info, _device.BAR1MemoryInfo)
            assert isinstance(free, int)
            assert isinstance(total, int)
            assert isinstance(used, int)

            assert free >= 0
            assert total >= 0
            assert used >= 0
            assert free + used == total


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
@skip_if_nvml_device_apis_unsupported
@pytest.mark.agent_authored(model="gpt-6")
def test_device_cpu_affinity(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, typing.DeviceArch.KEPLER):
                affinity = device.get_cpu_affinity(typing.AffinityScope.NODE)
            assert isinstance(affinity, list)
            original_affinity = os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0, affinity)
                assert os.sched_getaffinity(0) == set(affinity)
            finally:
                os.sched_setaffinity(0, original_affinity)


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
@skip_if_nvml_device_apis_unsupported
def test_affinity(subtests):
    for device in system.Device.get_all_devices():
        for scope in typing.AffinityScope.__members__.values():
            with subtests.test(
                device_index=device.index,
                affinity_scope=scope.value,
                affinity_api="get_cpu_affinity",
            ):
                with unsupported_before(device, typing.DeviceArch.KEPLER):
                    affinity = device.get_cpu_affinity(scope)
                assert isinstance(affinity, list)

            with subtests.test(
                device_index=device.index,
                affinity_scope=scope.value,
                affinity_api="get_memory_affinity",
            ):
                with unsupported_before(device, typing.DeviceArch.KEPLER):
                    affinity = device.get_memory_affinity(scope)
                assert isinstance(affinity, list)


def test_numa_node_id(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                numa_node_id = device.numa_node_id
            assert isinstance(numa_node_id, int)
            assert numa_node_id >= -1


@skip_if_nvml_device_apis_unsupported
def test_device_cuda_compute_capability():
    for cuda_device in CudaDevice.get_all_devices():
        device = cuda_device.to_system_device()
        cuda_compute_capability = device.cuda_compute_capability
        assert isinstance(cuda_compute_capability, tuple)
        assert len(cuda_compute_capability) == 2
        assert all(isinstance(i, int) for i in cuda_compute_capability)
        assert 3 <= cuda_compute_capability[0] <= 99
        assert 0 <= cuda_compute_capability[1] <= 9


def test_device_memory(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                memory_info = device.memory_info
            free, total, used, reserved = memory_info.free, memory_info.total, memory_info.used, memory_info.reserved

            assert isinstance(memory_info, _device.MemoryInfo)
            assert isinstance(free, int)
            assert isinstance(total, int)
            assert isinstance(used, int)
            assert isinstance(reserved, int)

            assert free >= 0
            assert total >= 0
            assert used >= 0
            assert reserved >= 0
            assert free + used + reserved == total


def test_device_name():
    for device in system.Device.get_all_devices():
        name = device.name
        assert isinstance(name, str)
        assert len(name) > 0


@skip_if_nvml_device_apis_unsupported
def test_device_pci_info(subtests):
    for cuda_device in CudaDevice.get_all_devices():
        device = cuda_device.to_system_device()
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                pci_info = device.pci_info
            assert isinstance(pci_info, _device.PciInfo)

            assert isinstance(pci_info.bus_id, str)
            assert re.match("[a-f0-9]{8}:[a-f0-9]{2}:[a-f0-9]{2}.[a-f0-9]", pci_info.bus_id.lower())
            bus_id_domain = int(pci_info.bus_id.split(":")[0], 16)
            bus_id_bus = int(pci_info.bus_id.split(":")[1], 16)
            bus_id_device = int(pci_info.bus_id.split(":")[2][:2], 16)

            assert isinstance(pci_info.domain, int)
            assert 0x00 <= pci_info.domain <= 0xFFFFFFFF
            assert pci_info.domain == bus_id_domain

            assert isinstance(pci_info.bus, int)
            assert 0x00 <= pci_info.bus <= 0xFF
            assert pci_info.bus == bus_id_bus

            assert isinstance(pci_info.device, int)
            assert 0x00 <= pci_info.device <= 0xFF
            assert pci_info.device == bus_id_device

            assert isinstance(pci_info.vendor_id, int)
            assert 0x0000 <= pci_info.vendor_id <= 0xFFFF

            assert isinstance(pci_info.device_id, int)
            assert 0x0000 <= pci_info.device_id <= 0xFFFF

            assert isinstance(pci_info.subsystem_id, int)
            assert 0x00000000 <= pci_info.subsystem_id <= 0xFFFFFFFF

            assert isinstance(pci_info.base_class, int)
            assert 0x00 <= pci_info.base_class <= 0xFF

            assert isinstance(pci_info.sub_class, int)
            assert 0x00 <= pci_info.sub_class <= 0xFF

            assert isinstance(pci_info.link_generation, int)
            assert 0 <= pci_info.link_generation <= 0xFF

            assert isinstance(pci_info.max_link_generation, int)
            assert 0 <= pci_info.max_link_generation <= 0xFF

            assert isinstance(pci_info.max_link_width, int)
            assert 0 <= pci_info.max_link_width <= 0xFF

            assert isinstance(pci_info.current_link_generation, int)
            assert 0 <= pci_info.current_link_generation <= 0xFF

            assert isinstance(pci_info.current_link_width, int)
            assert 0 <= pci_info.current_link_width <= 0xFF

            with unsupported_before(device, None):
                assert isinstance(pci_info.tx_throughput, int)
                assert isinstance(pci_info.rx_throughput, int)

            assert isinstance(pci_info.replay_counter, int)


def test_device_serial(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, "HAS_INFOROM"):
                serial = device.serial
            assert isinstance(serial, str)
            assert len(serial) > 0


@pytest.mark.agent_authored(model="gpt-6")
def test_device_uuid_without_prefix():
    for device in system.Device.get_all_devices():
        uuid = device.uuid_without_prefix
        assert isinstance(uuid, str)

        assert str(UUID(uuid)) == uuid.lower()
        raw_uuid = device.uuid
        expected = raw_uuid[4:] if raw_uuid.startswith(("GPU-", "MIG-", "DLA-")) else raw_uuid
        assert uuid == expected


@pytest.mark.parametrize(
    "params",
    [
        {
            "input": [1152920405096267775, 0],
            "output": list(range(20)) + [i + 40 for i in range(20)],
        },
        {
            "input": [17293823668613283840, 65535],
            "output": [i + 20 for i in range(20)] + [i + 60 for i in range(20)],
        },
        {"input": [18446744073709551615, 0], "output": list(range(64))},
        {"input": [0, 18446744073709551615], "output": [i + 64 for i in range(64)]},
    ],
)
def test_unpack_bitmask(params):
    assert _device._unpack_bitmask(array.array("Q", params["input"])) == params["output"]


def test_unpack_bitmask_single_value():
    with pytest.raises(TypeError):
        _device._unpack_bitmask(1)


@pytest.mark.parallel_threads_limit(1)  # timeouts are slow
@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Events not supported on WSL or Windows")
@skip_if_nvml_device_apis_unsupported
def test_register_events():
    # This is not the world's greatest test.  All of the events are pretty
    # infrequent and hard to simulate.  So all we do here is register an event,
    # wait with a timeout, and ensure that we get no event (since we didn't do
    # anything to trigger one).

    # Also, some hardware doesn't support any event types.

    for device in system.Device.get_all_devices():
        supported_events = device.get_supported_event_types()
        assert isinstance(supported_events, list)
        assert all(isinstance(ev, typing.EventType) for ev in supported_events)

    for device in system.Device.get_all_devices():
        events = device.register_events(["xid_critical_error"])
        with pytest.raises(system.TimeoutError):
            events.wait(timeout_ms=500)

    for device in system.Device.get_all_devices():
        events = device.register_events([typing.EventType.XID_CRITICAL_ERROR])
        with pytest.raises(system.TimeoutError):
            events.wait(timeout_ms=500)

    for device in system.Device.get_all_devices():
        events = device.register_events([])
        with pytest.raises(system.TimeoutError):
            events.wait(timeout_ms=500)

    for device in system.Device.get_all_devices():
        with pytest.raises(TypeError):
            events = device.register_events(0)


def test_device_brand():
    for device in system.Device.get_all_devices():
        brand = device.brand
        assert isinstance(brand, str)


@skip_if_nvml_device_apis_unsupported
def test_device_pci_bus_id():
    for cuda_device in CudaDevice.get_all_devices():
        device = cuda_device.to_system_device()
        pci_bus_id = device.pci_info.bus_id
        assert isinstance(pci_bus_id, str)

        new_device = system.Device(pci_bus_id=pci_bus_id)
        assert new_device.index == device.index


@pytest.mark.known_to_never_run_in_ci
@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
def test_device_attributes(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            # Docs say this should work on AMPERE or newer, but experimentally
            # that's not the case.
            with unsupported_before(device, None):
                attributes = device.attributes
            assert isinstance(attributes, _device.DeviceAttributes)

            assert isinstance(attributes.multiprocessor_count, int)
            assert attributes.multiprocessor_count > 0

            assert isinstance(attributes.shared_copy_engine_count, int)
            assert isinstance(attributes.shared_decoder_count, int)
            assert isinstance(attributes.shared_encoder_count, int)
            assert isinstance(attributes.shared_jpeg_count, int)
            assert isinstance(attributes.shared_ofa_count, int)
            assert isinstance(attributes.gpu_instance_slice_count, int)
            assert isinstance(attributes.compute_instance_slice_count, int)
            assert isinstance(attributes.memory_size_mb, int)
            # Thor can report zero local framebuffer capacity through NVML.
            if re.search(r"\bThor\b", device.name):
                assert attributes.memory_size_mb >= 0
            else:
                assert attributes.memory_size_mb > 0


@pytest.mark.agent_authored(model="claude-opus-4.7")
def test_device_attributes_wraps_nvml_struct():
    # Use synthetic data because NVML exposes these attributes only for MIG
    # devices.
    raw = nvml.DeviceAttributes()
    raw.multiprocessor_count = 14
    raw.memory_size_mb = 9728

    attrs = _device.DeviceAttributes(raw)
    assert isinstance(attrs, _device.DeviceAttributes)
    assert attrs.multiprocessor_count == 14
    assert attrs.memory_size_mb == 9728


@pytest.mark.agent_authored(model="claude-opus-4.7")
def test_event_data_wraps_nvml_struct():
    raw = nvml.EventData()
    raw.event_type = nvml.EventType.PSTATE

    event = _device.EventData(raw)
    assert isinstance(event, _device.EventData)
    assert event.event_type is typing.EventType.PSTATE


@pytest.mark.agent_authored(model="gpt-6")
def test_event_data_device_matches_nvml_device(subtests):
    """EventData resolves the device stored in the NVML event payload."""
    for device_index in range(system.get_num_devices()):
        with subtests.test(device_index=device_index):
            try:
                device_handle = nvml.device_get_handle_by_index_v2(device_index)
                expected_index = nvml.device_get_index(device_handle)
                expected_uuid = nvml.device_get_uuid(device_handle)
            except nvml.NotSupportedError as exc:
                pytest.skip(f"NVML device identity queries are not supported: {exc}")

            raw = nvml.EventData()
            raw.device_ = device_handle

            resolved = _device.EventData(raw).device
            assert isinstance(resolved, system.Device)
            assert resolved.index == expected_index
            assert resolved.uuid == expected_uuid


def test_c2c_mode_enabled(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                is_enabled = device.is_c2c_enabled
            assert isinstance(is_enabled, bool)


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Persistence mode not supported on WSL or Windows")
@pytest.mark.thread_unsafe(reason="device persistence mode is global state")
@skip_if_nvml_device_apis_unsupported
def test_persistence_mode_enabled(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            is_enabled = device.is_persistence_mode_enabled
            assert isinstance(is_enabled, bool)
            try:
                device.is_persistence_mode_enabled = False
            except nvml.NoPermissionError as e:
                pytest.xfail(f"nvml.NoPermissionError: {e}")
            try:
                assert device.is_persistence_mode_enabled is False
            finally:
                device.is_persistence_mode_enabled = is_enabled


def test_field_values(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            # TODO: Are there any fields that return double's?  It would be good to
            # test those.

            assert len(device.get_field_values([])) == 0

            field_ids = [
                typing.FieldId.DEV_TOTAL_ENERGY_CONSUMPTION,
                typing.FieldId.DEV_PCIE_COUNT_TX_BYTES,
            ]
            field_values = device.get_field_values(field_ids)
            with unsupported_before(device, None):
                field_values.validate()

            with pytest.raises(TypeError):
                field_values["invalid_index"]

            assert isinstance(field_values, _device.FieldValues)
            assert len(field_values) == len(field_ids)

            raw_values = field_values.get_all_values()
            assert all(x == y.value for x, y in zip(raw_values, field_values))

            for field_id, field_value in zip(field_ids, field_values):
                assert field_value.field_id == field_id
                assert type(field_value.value) is int
                assert field_value.latency_usec >= 0
                assert field_value.timestamp >= 0

            orig_timestamp = field_values[0].timestamp
            field_values = device.get_field_values(field_ids)
            assert field_values[0].timestamp >= orig_timestamp

            # Test only one element, because that's weirdly a special case
            field_ids = [
                typing.FieldId.DEV_PCIE_REPLAY_COUNTER,
            ]
            field_values = device.get_field_values(field_ids)
            assert len(field_values) == 1
            field_values.validate()
            old_value = field_values[0].value

            # Test clear_field_values
            device.clear_field_values(field_ids)
            field_values = device.get_field_values(field_ids)
            field_values.validate()
            assert len(field_values) == 1
            assert field_values[0].value <= old_value


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_field_value_decodes_signed_long_long():
    """SIGNED_LONG_LONG decodes from nvmlValue_t.sll_val as a Python int."""
    field_value = nvml.FieldValue()
    field_value.nvml_return = int(nvml.Return.SUCCESS)
    field_value.value_type = int(nvml.ValueType.SIGNED_LONG_LONG)
    field_value.value.sll_val[0] = -45

    value = _device.FieldValue(field_value).value
    assert value == -45
    assert type(value) is int


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_field_value_rejects_multiple_values():
    with pytest.raises(ValueError, match="exactly one field value, got 2"):
        _device.FieldValue(nvml.FieldValue(2))


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
def test_get_all_devices_with_cpu_affinity(subtests):
    for i in range(multiprocessing.cpu_count()):
        devices = []
        with subtests.test(cpu_index=i, affinity_api="get_all_devices_with_cpu_affinity"):
            devices = list(system.Device.get_all_devices_with_cpu_affinity(i))
        for device in devices:
            with subtests.test(cpu_index=i, device_index=device.index):
                with unsupported_before(device, DeviceArch.KEPLER):
                    affinity = device.get_cpu_affinity()
                assert isinstance(affinity, list)
                assert i in affinity


def test_index():
    for i, device in enumerate(system.Device.get_all_devices()):
        index = device.index
        assert isinstance(index, int)
        assert index == i


def test_module_id(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                module_id = device.module_id
            assert isinstance(module_id, int)
            assert module_id >= 0


def test_addressing_mode(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            # By docs, should be supported on TURING or newer, but experimentally,
            # is also unsupported on other hardware.
            with unsupported_before(device, None):
                addressing_mode = device.addressing_mode
            assert addressing_mode is None or addressing_mode in typing.AddressingMode.__members__.values()


@skip_if_nvml_device_apis_unsupported
def test_display_mode():
    for device in system.Device.get_all_devices():
        is_display_connected = device.is_display_connected
        assert isinstance(is_display_connected, bool)

        is_display_active = device.is_display_active
        assert isinstance(is_display_active, bool)


def test_repair_status(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            # By docs, should be supported on AMPERE or newer, but experimentally,
            # this seems to also work on some TURING systems.
            with unsupported_before(device, None):
                repair_status = device.repair_status
            assert isinstance(repair_status, _device.RepairStatus)

            assert isinstance(repair_status.channel_repair_pending, bool)
            assert isinstance(repair_status.tpc_repair_pending, bool)


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
def test_get_topology_common_ancestor():
    # TODO: This is not a great test, and probably doesn't test much of anything
    # in practice on our CI.

    if system.Device.get_device_count() < 2:
        pytest.skip("Test requires at least 2 GPUs")
        return

    devices = list(system.Device.get_all_devices())

    ancestor = system.get_topology_common_ancestor(devices[0], devices[1])
    assert isinstance(ancestor, typing.GpuTopologyLevel)


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
def test_get_p2p_status():
    # TODO: This is not a great test, and probably doesn't test much of anything
    # in practice on our CI.

    if system.Device.get_device_count() < 2:
        pytest.skip("Test requires at least 2 GPUs")
        return

    devices = list(system.Device.get_all_devices())

    status = system.get_p2p_status(devices[0], devices[1], typing.GpuP2PCapsIndex.READ)
    assert isinstance(status, typing.GpuP2PStatus)


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
def test_get_nearest_gpus():
    # TODO: This is not a great test, and probably doesn't test much of anything
    # in practice on our CI.

    for device in system.Device.get_all_devices():
        for near_device in device.get_topology_nearest_gpus(typing.GpuTopologyLevel.SINGLE):
            assert isinstance(near_device, system.Device)


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="Device attributes not supported on WSL or Windows")
@skip_if_nvml_device_apis_unsupported
def test_get_minor_number():
    for device in system.Device.get_all_devices():
        minor_number = device.minor_number
        assert isinstance(minor_number, int)
        assert minor_number >= 0


def test_get_inforom_version(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, "HAS_INFOROM"):
                inforom = device.inforom

            with unsupported_before(device, "HAS_INFOROM"):
                inforom_image_version = inforom.image_version
            assert isinstance(inforom_image_version, str)
            assert len(inforom_image_version) > 0

            inforom_version = inforom.get_version(typing.InforomObject.OEM)
            assert isinstance(inforom_version, str)
            assert len(inforom_version) > 0

            checksum = inforom.configuration_checksum
            assert isinstance(checksum, int)

            # TODO: This is untested locally.
            try:
                timestamp, duration_us = inforom.bbx_flush_time
            except (system.NotSupportedError, system.NotReadyError):
                pass
            else:
                assert isinstance(timestamp, int)
                assert timestamp > 0
                assert isinstance(duration_us, int)
                assert duration_us > 0

            with unsupported_before(device, "HAS_INFOROM"):
                board_part_number = inforom.board_part_number
            assert isinstance(board_part_number, str)

            # Some boards (e.g. NVIDIA T4G) do not program a board part number
            assert board_part_number == "" or board_part_number.strip() == board_part_number

            inforom.validate()


@pytest.mark.known_to_never_run_in_ci
def test_auto_boosted_clocks_enabled(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            # This API is supported on KEPLER and newer, but it also seems
            # unsupported elsewhere.
            with unsupported_before(device, None):
                current, default = device.is_auto_boosted_clocks_enabled
            assert isinstance(current, bool)
            assert isinstance(default, bool)


def test_clock(subtests):
    for device in system.Device.get_all_devices():
        for clock_type in typing.ClockType:
            with subtests.test(device_index=device.index, clock_type=clock_type.value):
                clock = device.get_clock(clock_type)
                assert isinstance(clock, _device.ClockInfo)

                # These are ordered from oldest API to newest API so we test as much
                # as we can on each hardware architecture.

                with unsupported_before(device, None):
                    pstate = device.performance_state

                # Individual queries may be unsupported for a clock domain even
                # on newer devices.
                with unsupported_before(device, None):
                    min_, max_ = clock.get_min_max_clock_of_pstate_mhz(pstate)
                assert isinstance(min_, int)
                assert min_ >= 0
                assert isinstance(max_, int)
                assert max_ >= 0

                with unsupported_before(device, "FERMI"):
                    max_mhz = clock.get_max_mhz()
                assert isinstance(max_mhz, int)
                assert max_mhz >= 0

                with unsupported_before(device, None):
                    current_mhz = clock.get_current_mhz()
                assert isinstance(current_mhz, int)
                assert current_mhz >= 0

                # Clock offsets can be unsupported for individual clock domains
                # even on newer devices (for example, memory clocks on GB300).
                with unsupported_before(device, None):
                    try:
                        offsets = clock.get_offsets(pstate)
                    except (system.InvalidArgumentError, system.NotFoundError):
                        pass
                    else:
                        assert isinstance(offsets, _device.ClockOffsets)
                        assert isinstance(offsets.clock_offset_mhz, int)
                        assert isinstance(offsets.max_offset_mhz, int)
                        assert isinstance(offsets.min_offset_mhz, int)

                # By docs, should be supported on PASCAL or newer, but experimentally,
                # is also unsupported on other hardware.
                with unsupported_before(device, None):
                    max_customer_boost = clock.get_max_customer_boost_mhz()
                assert isinstance(max_customer_boost, int)
                assert max_customer_boost >= 0


def test_clock_event_reasons(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                reasons = device.current_clock_event_reasons
            assert all(isinstance(reason, typing.ClocksEventReasons) for reason in reasons)

            with unsupported_before(device, None):
                reasons = device.supported_clock_event_reasons
            assert all(isinstance(reason, typing.ClocksEventReasons) for reason in reasons)


@pytest.mark.thread_unsafe(reason="device fan settings are global state")
@skip_if_nvml_device_apis_unsupported
def test_fan(subtests):
    for cuda_device in CudaDevice.get_all_devices():
        device = cuda_device.to_system_device()
        device_index = device.index
        num_fans = None
        # The fan APIs are only supported on discrete devices with fans,
        # but when they are not available `device.num_fans` usually returns 0.
        with subtests.test(device_index=device_index, fan_api="get_num_fans"):
            with unsupported_before(device, None):
                value = device.num_fans
            assert isinstance(value, int)
            assert value >= 0
            num_fans = value
            if num_fans == 0:
                pytest.skip("Device has no fans to test")
        if not num_fans:
            continue

        for fan_idx in range(num_fans):
            with subtests.test(device_index=device_index, fan_index=fan_idx):
                fan_info = device.get_fan(fan_idx)
                assert isinstance(fan_info, _device.FanInfo)

                speed = fan_info.speed
                assert isinstance(speed, int)
                assert 0 <= speed <= 200
                try:
                    fan_info.speed = 50
                except nvml.NoPermissionError as e:
                    pytest.xfail(f"nvml.NoPermissionError: {e}")
                try:
                    fan_info.speed = speed

                    speed_rpm = fan_info.speed_rpm
                    assert isinstance(speed_rpm, int)
                    assert speed_rpm >= 0

                    target_speed = fan_info.target_speed
                    assert isinstance(target_speed, int)
                    assert speed <= target_speed * 2

                    min_, max_ = fan_info.min_max_speed
                    assert isinstance(min_, int)
                    assert isinstance(max_, int)
                    assert min_ <= max_

                    control_policy = fan_info.control_policy
                    assert isinstance(control_policy, typing.FanControlPolicy)
                finally:
                    fan_info.set_default_speed()


@skip_if_nvml_device_apis_unsupported
def test_cooler(subtests):
    for cuda_device in CudaDevice.get_all_devices():
        device = cuda_device.to_system_device()
        with subtests.test(device_index=device.index):
            # The cooler APIs are only supported on discrete devices with fans,
            # but when they are not available `device.num_fans` usually returns 0.
            with unsupported_before(device, None):
                num_fans = device.num_fans
            if num_fans == 0:
                pytest.skip("Device has no coolers to test")

            with unsupported_before(device, None):
                cooler_info = device.cooler

            assert isinstance(cooler_info, _device.CoolerInfo)

            signal_type = cooler_info.signal_type
            assert isinstance(signal_type, (typing.CoolerControl, type(None)))

            target = cooler_info.target
            assert all(isinstance(t, typing.CoolerTarget) for t in target)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@skip_if_nvml_device_apis_unsupported
def test_temperature(subtests):
    for device in system.Device.get_all_devices():
        device_index = device.index
        temperature = None
        with subtests.test(device_index=device_index, temperature_api="temperature"):
            value = device.temperature
            assert isinstance(value, _device.Temperature)
            temperature = value
        if temperature is None:
            continue

        with subtests.test(device_index=device_index, temperature_api="get_sensor"):
            sensor = temperature.get_sensor()
            assert isinstance(sensor, int)
            assert sensor >= 0

        # By docs, should be supported on KEPLER or newer, but experimentally,
        # is also unsupported on other hardware.
        # get_threshold emits DeprecationWarning for some thresholds on Ada+;
        # that behaviour is tested separately in
        # test_temperature_threshold_unrecognized_device_arch.
        for threshold in typing.TemperatureThresholds:
            with subtests.test(
                device_index=device_index,
                temperature_api="get_threshold",
                threshold=threshold.value,
            ):
                with unsupported_before(device, None):
                    t = temperature.get_threshold(threshold)
                assert isinstance(t, int)
                assert t >= 0

        with subtests.test(device_index=device_index, temperature_api="margin"):
            with unsupported_before(device, None):
                margin = temperature.margin
            assert isinstance(margin, int)

        thermals = None
        with subtests.test(device_index=device_index, temperature_api="get_thermal_settings"):
            with unsupported_before(device, None):
                value = temperature.get_thermal_settings(typing.ThermalTarget.ALL)
            assert isinstance(value, _device.ThermalSettings)
            thermals = value
        if thermals is None:
            continue

        for i, sensor in enumerate(thermals):
            with subtests.test(
                device_index=device_index,
                temperature_api="thermal_sensor",
                sensor_index=i,
            ):
                assert isinstance(sensor, _device.ThermalSensor)
                assert isinstance(sensor.target, typing.ThermalTarget)
                assert isinstance(sensor.controller, typing.ThermalController)
                assert isinstance(sensor.default_min_temp, int)
                assert sensor.default_min_temp >= 0
                assert isinstance(sensor.default_max_temp, int)
                assert sensor.default_max_temp >= sensor.default_min_temp
                assert isinstance(sensor.current_temp, int)
                assert sensor.default_min_temp <= sensor.current_temp <= sensor.default_max_temp


@pytest.mark.thread_unsafe(reason="Temporarily replaces process-global NVML functions")
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_temperature_threshold_unrecognized_device_arch(monkeypatch):
    temperature = system.Device(index=0).temperature
    unrecognized_arch = int(nvml.DeviceArch.UNKNOWN) - 1
    with pytest.raises(ValueError):
        nvml.DeviceArch(unrecognized_arch)

    monkeypatch.setattr(nvml, "device_get_architecture", lambda _handle: unrecognized_arch)
    monkeypatch.setattr(
        nvml,
        "device_get_temperature_threshold",
        lambda _handle, _threshold: 42,
    )

    with pytest.warns(DeprecationWarning, match="no longer recommended"):
        assert temperature.get_threshold(typing.TemperatureThresholds.SHUTDOWN) == 42


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_temperature_arg_validation():
    # Both getters reject an unknown key before issuing any NVML call.
    temperature = system.Device(index=0).temperature
    with pytest.raises(ValueError, match="Invalid temperature threshold type"):
        temperature.get_threshold("not-a-threshold")
    with pytest.raises(ValueError, match="Invalid thermal sensor index"):
        temperature.get_thermal_settings("not-a-sensor")


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_device_constructor_selector_validation():
    # The constructor requires exactly one selector, rejected before NVML is touched.
    with pytest.raises(ValueError, match="only one of"):
        system.Device(index=0, uuid="ignored")
    with pytest.raises(ValueError, match="either a device"):
        system.Device()


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_device_arg_validation():
    device = system.Device(index=0)
    # Each argument validator raises before reaching the driver/NVML call.
    with pytest.raises(ValueError, match="Invalid affinity scope"):
        device.get_memory_affinity("not-a-scope")
    with pytest.raises(ValueError, match="Invalid affinity scope"):
        device.get_cpu_affinity("not-a-scope")
    with pytest.raises(ValueError, match="Invalid topology level"):
        list(device.get_topology_nearest_gpus("not-a-level"))
    with pytest.raises(ValueError, match="Invalid P2P caps index"):
        system.get_p2p_status(device, device, "not-an-index")


def test_pstates(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                pstate = device.performance_state
            assert isinstance(pstate, int)

            pstates = device.supported_pstates
            assert all(isinstance(p, int) for p in pstates)

            dynamic_pstates_info = device.dynamic_pstates_info
            assert isinstance(dynamic_pstates_info, _device.GpuDynamicPstatesInfo)

            assert len(dynamic_pstates_info) == nvml.MAX_GPU_UTILIZATIONS

            for utilization in dynamic_pstates_info:
                assert isinstance(utilization.is_present, bool)
                assert isinstance(utilization.percentage, int)
                assert isinstance(utilization.inc_threshold, int)
                assert isinstance(utilization.dec_threshold, int)


@skip_if_nvml_device_apis_unsupported
def test_compute_running_processes(subtests):
    for cuda_device in CudaDevice.get_all_devices():
        device = cuda_device.to_system_device()
        with subtests.test(device_index=device.index):
            with unsupported_before(device, "FERMI"):
                processes = device.compute_running_processes
            assert isinstance(processes, list)
            for proc in processes:
                assert isinstance(proc, _device.ProcessInfo)
                assert isinstance(proc.pid, int)
                assert isinstance(proc.used_gpu_memory, int)
                if device.mig.is_mig_device:
                    assert isinstance(proc.gpu_instance_id, int)
                    assert isinstance(proc.compute_instance_id, int)
                else:
                    with pytest.raises(nvml.NotSupportedError):
                        proc.gpu_instance_id  # noqa: B018
                    with pytest.raises(nvml.NotSupportedError):
                        proc.compute_instance_id  # noqa: B018


@skip_if_nvml_device_apis_unsupported
def test_nvlink(subtests):
    for device in system.Device.get_all_devices():
        device_index = device.index
        link_count = 0
        with (
            subtests.test(device_index=device_index, nvlink_api="get_nvlink_count"),
            unsupported_before(device, None),
        ):
            value = device.get_nvlink_count()
            assert isinstance(value, int)
            assert value >= 0
            link_count = value

        for link in range(link_count):
            with subtests.test(device_index=device_index, nvlink_api="get_nvlink", link_index=link):
                with unsupported_before(device, None):
                    nvlink_info = device.get_nvlink(link)
                assert isinstance(nvlink_info, _device.NvlinkInfo)

                with unsupported_before(device, None):
                    state = nvlink_info.state
                assert isinstance(state, bool)

                if not state:
                    continue

                with unsupported_before(device, None):
                    version = nvlink_info.version
                assert isinstance(version, tuple)
                assert len(version) == 2
                assert all(isinstance(i, int) for i in version)

        nvlink_infos = []
        with (
            subtests.test(device_index=device_index, nvlink_api="get_nvlinks"),
            unsupported_before(device, None),
        ):
            nvlink_infos = list(device.get_nvlinks())

        for link, nvlink_info in enumerate(nvlink_infos):
            with subtests.test(device_index=device_index, nvlink_api="get_nvlinks", link_index=link):
                assert isinstance(nvlink_info, _device.NvlinkInfo)

                with unsupported_before(device, None):
                    state = nvlink_info.state
                assert isinstance(state, bool)

                if not state:
                    continue

                with unsupported_before(device, None):
                    version = nvlink_info.version
                assert isinstance(version, tuple)
                assert len(version) == 2
                assert all(isinstance(i, int) for i in version)


def test_nvlink_max_links_deprecated():
    with pytest.warns(DeprecationWarning, match="max_links"):
        _ = _device.NvlinkInfo.max_links


def test_utilization(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index):
            with unsupported_before(device, None):
                utilization = device.utilization
            assert isinstance(utilization, _device.Utilization)

            gpu = utilization.gpu
            assert isinstance(gpu, int)
            assert 0 <= gpu <= 100

            memory = utilization.memory
            assert isinstance(memory, int)
            assert 0 <= memory <= 100


@pytest.mark.skipif(helpers.IS_WSL or helpers.IS_WINDOWS, reason="MIG not supported on WSL or Windows")
def test_mig(subtests):
    for device in system.Device.get_all_devices():
        with subtests.test(device_index=device.index), unsupported_before(device, None):
            mig = device.mig

            assert isinstance(mig.is_mig_device, bool)
            assert isinstance(mig.mode, bool)
            assert isinstance(mig.pending_mode, bool)

            device_count = mig.device_count
            assert isinstance(device_count, int)
            assert device_count >= 0

            for mig_device in mig.get_all_devices():
                assert isinstance(mig_device, system.Device)


@pytest.mark.agent_authored(model="gpt-6")
def test_uuid():
    for device in system.Device.get_all_devices():
        uuid = device.uuid
        assert isinstance(uuid, str)
        normalized = uuid[4:] if uuid.startswith(("GPU-", "MIG-", "DLA-")) else uuid
        assert str(UUID(normalized)) == normalized.lower()
        assert uuid == device.uuid
