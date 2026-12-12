# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes
import os
import pickle
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from helpers.buffers import DummyDeviceMemoryResource
from helpers.contexts import (
    assert_device_operations_use_bound_context,
    current_context_handle,
    no_current_context,
)
from helpers.misc import run_in_threads
from helpers.nanosleep_kernel import NanosleepKernel

import cuda.core
from cuda.bindings import driver, runtime
from cuda.core import Device, StreamOptions
from cuda.core._utils.cuda_utils import ComputeCapability, CUDAError, handle_return
from cuda.core._utils.version import driver_version


def test_device_init_disabled():
    with pytest.raises(RuntimeError, match=r"^DeviceProperties cannot be instantiated directly\."):
        cuda.core._device.DeviceProperties()  # Ensure back door is locked.


@pytest.mark.agent_authored(model="gpt-6")
def test_to_system_device(init_cuda):
    device = init_cuda

    from cuda_python_test_helpers.arch_check import hardware_supports_nvml_device_apis

    if not hardware_supports_nvml_device_apis():
        pytest.skip("NVML device APIs are incomplete or unavailable on this platform")

    from cuda.core.system import Device as SystemDevice

    system_device = device.to_system_device()
    assert isinstance(system_device, SystemDevice)
    assert system_device.uuid_without_prefix == device.uuid

    # Technically, this test will only work with PCI devices, but are there
    # non-PCI devices we need to support?

    # CUDA only returns a 2-byte PCI bus ID domain, whereas NVML returns a
    # 4-byte domain
    # MIG devices don't have pci_info, so skip the bus ID check if it's missing
    with contextlib.suppress(RuntimeError):
        assert device.pci_bus_id == system_device.pci_info.bus_id[4:]


def test_device_set_current(deinit_cuda):
    device = Device()
    device.set_current()
    assert handle_return(driver.cuCtxGetCurrent()) is not None


@pytest.mark.parametrize("ordinal_kind", ["negative", "one-past-end"])
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_device_rejects_out_of_range_ordinal(init_cuda, ordinal_kind):
    """Invalid ordinals preserve the current context and cached Device."""
    device_count = len(Device.get_all_devices())
    ordinal = -1 if ordinal_kind == "negative" else device_count
    original_context = current_context_handle()
    with pytest.raises(ValueError):
        Device(ordinal)
    assert current_context_handle() == original_context
    assert Device(init_cuda.device_id) is init_cuda


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_device_context_requires_initialization_on_new_thread(init_cuda):
    """Initialization on one thread does not initialize another thread's Device."""
    device_id = init_cuda.device_id
    original_context = current_context_handle()

    def worker():
        device = Device(device_id)
        assert current_context_handle() == 0
        with pytest.raises(CUDAError):
            _ = device.context
        with pytest.raises(CUDAError):
            device.create_stream()
        device.set_current()
        stream = None
        try:
            stream = device.create_stream()
            assert int(stream.context.handle) == int(device.context.handle)
            with device.allocate(4, stream=stream) as buffer:
                stream.sync()
                handle_return(driver.cuMemsetD8(int(buffer.handle), 0x29, buffer.size))
                result = (ctypes.c_ubyte * 4)()
                handle_return(driver.cuMemcpyDtoH(ctypes.addressof(result), int(buffer.handle), 4))
                assert bytes(result) == b"\x29" * 4
            stream.sync()
        finally:
            if stream is not None:
                stream.close()
            handle_return(driver.cuCtxPopCurrent())

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(worker).result()
    assert current_context_handle() == original_context


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_device_memory_resource_controls_allocation(init_cuda):
    """Device.allocate uses the public memory resource assigned to the device."""
    device = init_cuda
    original_resource = device.memory_resource
    replacement = DummyDeviceMemoryResource(device)
    try:
        device.memory_resource = replacement
        assert device.memory_resource is replacement
        with device.allocate(16, stream=device.default_stream) as buffer:
            assert buffer.memory_resource is replacement
            handle_return(driver.cuMemsetD8(int(buffer.handle), 0x5C, buffer.size))
            result = (ctypes.c_ubyte * 16)()
            handle_return(driver.cuMemcpyDtoH(ctypes.addressof(result), int(buffer.handle), 16))
            assert bytes(result) == b"\x5c" * 16
    finally:
        device.memory_resource = original_resource
    assert device.memory_resource is original_resource


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_invalid_memory_resource_assignment_preserves_resource(init_cuda):
    """A rejected replacement leaves the existing allocator operational."""
    device = init_cuda
    original_resource = device.memory_resource
    try:
        with pytest.raises(TypeError):
            device.memory_resource = object()
        assert device.memory_resource is original_resource
        with device.allocate(4, stream=device.default_stream) as buffer:
            device.default_stream.sync()
            assert buffer.memory_resource is original_resource
            handle_return(driver.cuMemsetD8(int(buffer.handle), 0x3A, buffer.size))
            result = (ctypes.c_ubyte * 4)()
            handle_return(driver.cuMemcpyDtoH(ctypes.addressof(result), int(buffer.handle), 4))
            assert bytes(result) == b"\x3a" * 4
        device.default_stream.sync()
    finally:
        device.memory_resource = original_resource


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_primary_context_cleanup_is_safe_during_python_shutdown(init_cuda, tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", "from cuda.core import Device; Device().set_current()"],
        capture_output=True,
        text=True,
        timeout=20,
        # Avoid shadowing the installed package with cuda_core/cuda/core.
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_device_repr(deinit_cuda):
    device = Device(0)
    device.set_current()
    assert str(device).startswith("<Device 0")


def test_device_alloc(deinit_cuda):
    device = Device()
    device.set_current()
    buffer = device.allocate(1024, stream=device.default_stream)
    device.sync()
    assert buffer.handle != 0
    assert buffer.size == 1024
    assert buffer.device_id == int(device)


def test_device_alloc_zero_bytes(deinit_cuda):
    device = Device()
    device.set_current()
    buffer = device.allocate(0, stream=device.default_stream)
    device.sync()
    assert buffer.handle >= 0
    assert buffer.size == 0
    assert buffer.device_id == int(device)


def test_device_id(deinit_cuda):
    for device in Device.get_all_devices():
        device.set_current()
        assert device.device_id == handle_return(runtime.cudaGetDevice())


def test_device_create_stream(init_cuda):
    device = Device()
    stream = device.create_stream()
    assert stream is not None
    assert stream.handle


def test_device_create_event(init_cuda):
    device = Device()
    event = device.create_event()
    assert event is not None
    assert event.handle


@pytest.mark.agent_authored(model="gpt-5.6")
def test_device_operations_target_receiver_and_restore_current(device_x2):
    dev0, dev1 = device_x2
    dev0.set_current()
    dev1.set_current()
    assert_device_operations_use_bound_context(dev0)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_device_operations_restore_no_current_context(deinit_cuda):
    device = Device(0)
    device.set_current()

    with no_current_context():
        assert_device_operations_use_bound_context(device)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_device_create_stream_restores_context_after_failure(device_x2):
    dev0, dev1 = device_x2
    dev0.set_current()
    dev1.set_current()
    ctx1_handle = current_context_handle()

    with pytest.raises(ValueError, match="priority=.*out of range"):
        dev0.create_stream(options=StreamOptions(priority=2**30))
    assert current_context_handle() == ctx1_handle


@pytest.mark.agent_authored(model="gpt-5.6")
def test_set_current_returns_previous_context_with_owning_device(device_x2):
    dev0, dev1 = device_x2
    dev0.set_current()
    ctx0 = dev0.context
    dev1.set_current()

    previous = dev0.set_current(ctx0)
    assert previous.handle == dev1.context.handle
    dev1.set_current(previous)


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_set_current_round_trips_through_a_different_device(device_x2):
    """The pre-#2311 idiom `prev = dev.set_current(ctx); ...; dev.set_current(prev)`
    must keep working even when `prev` belongs to a different device than
    `dev`: set_current() delegates to the context's owning device instead of
    raising, so restoring through the original Device handle round-trips."""
    dev0, dev1 = device_x2
    dev0.set_current()
    ctx0 = dev0.context

    dev1.set_current()
    ctx1 = dev1.context

    dev0.set_current()  # dev0 current again; dev1.context is still ctx1

    prev = dev1.set_current(ctx1)
    assert prev.handle == ctx0.handle
    assert current_context_handle() == int(ctx1.handle)

    restored = dev1.set_current(prev)
    assert restored.handle == ctx1.handle
    assert current_context_handle() == int(ctx0.handle)


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_device_sync_waits_for_bound_context_work(device_x2):
    """dev0.sync() must wait for work queued on dev0's bound context even
    while dev1 is ambient, not just preserve the ambient context (#2311)."""
    dev0, dev1 = device_x2
    if dev0.compute_capability.major < 7:
        pytest.skip("__nanosleep is only available starting Volta (sm70)")
    dev0.set_current()
    stream = dev0.create_stream()
    nanosleep = NanosleepKernel(dev0, sleep_duration_ms=20)
    event = None
    try:
        nanosleep.launch(stream)
        event = stream.record()

        dev1.set_current()
        ambient_context_handle = current_context_handle()

        dev0.sync()
        assert event.is_done
        assert current_context_handle() == ambient_context_handle
    finally:
        if event is not None:
            event.close()
        stream.close()


@pytest.mark.agent_authored(model="gpt-5.6")
def test_device_receiver_switching_is_thread_local(device_x2):
    dev0, dev1 = device_x2
    dev0.set_current()
    main_context = current_context_handle()

    def worker():
        worker_dev0 = Device(dev0.device_id)
        worker_dev0.set_current()
        target_context = current_context_handle()
        worker_dev1 = Device(dev1.device_id)
        worker_dev1.set_current()
        foreign_context = current_context_handle()

        stream = None
        try:
            stream = worker_dev0.create_stream()
            resource_context = int(stream.context.handle)
        finally:
            if stream is not None:
                stream.close()

        return resource_context, target_context, current_context_handle(), foreign_context

    with ThreadPoolExecutor(max_workers=1) as executor:
        worker_result = executor.submit(worker).result()

    resource_context, target_context, restored_context, foreign_context = worker_result
    assert resource_context == target_context
    assert restored_context == foreign_context
    assert current_context_handle() == main_context


def test_pci_bus_id():
    device = Device()
    bus_id = handle_return(runtime.cudaDeviceGetPCIBusId(13, device.device_id))
    assert device.pci_bus_id == bus_id[:12].decode()


def test_uuid():
    device = Device()
    drv_ver = driver_version()
    if drv_ver < (13, 0, 0):
        uuid = handle_return(driver.cuDeviceGetUuid_v2(device.device_id))
    else:
        uuid = handle_return(driver.cuDeviceGetUuid(device.device_id))
    uuid = uuid.bytes.hex()
    expected_uuid = f"{uuid[:8]}-{uuid[8:12]}-{uuid[12:16]}-{uuid[16:20]}-{uuid[20:]}"
    assert device.uuid == expected_uuid


def test_name():
    device = Device()
    name = handle_return(driver.cuDeviceGetName(128, device.device_id))
    name = name.split(b"\0")[0]
    assert device.name == name.decode()


def test_get_all_devices_uses_cuda_driver_count():
    expected = handle_return(driver.cuDeviceGetCount())
    devices = Device.get_all_devices()
    assert len(devices) == expected
    assert [device.device_id for device in devices] == list(range(expected))


def test_get_all_devices_does_not_create_context(deinit_cuda):
    assert int(handle_return(driver.cuCtxGetCurrent())) == 0
    Device.get_all_devices()
    assert int(handle_return(driver.cuCtxGetCurrent())) == 0


def test_compute_capability():
    device = Device()
    major = handle_return(
        runtime.cudaDeviceGetAttribute(runtime.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, device.device_id)
    )
    minor = handle_return(
        runtime.cudaDeviceGetAttribute(runtime.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, device.device_id)
    )
    expected_cc = ComputeCapability(major, minor)
    assert device.compute_capability == expected_cc


def test_arch():
    device = Device()
    # Test that arch returns the same as the old pattern
    expected_arch = "".join(f"{i}" for i in device.compute_capability)
    assert device.arch == expected_arch
    # Test that it's a string
    assert isinstance(device.arch, str)
    # Test that it matches the expected format (e.g., "75" for CC 7.5)
    cc = device.compute_capability
    assert device.arch == f"{cc.major}{cc.minor}"


cuda_base_properties = [
    ("max_threads_per_block", int),
    ("max_block_dim_x", int),
    ("max_block_dim_y", int),
    ("max_block_dim_z", int),
    ("max_grid_dim_x", int),
    ("max_grid_dim_y", int),
    ("max_grid_dim_z", int),
    ("max_shared_memory_per_block", int),
    ("total_constant_memory", int),
    ("warp_size", int),
    ("max_pitch", int),
    ("maximum_texture1d_width", int),
    ("maximum_texture1d_linear_width", int),
    ("maximum_texture1d_mipmapped_width", int),
    ("maximum_texture2d_width", int),
    ("maximum_texture2d_height", int),
    ("maximum_texture2d_linear_width", int),
    ("maximum_texture2d_linear_height", int),
    ("maximum_texture2d_linear_pitch", int),
    ("maximum_texture2d_mipmapped_width", int),
    ("maximum_texture2d_mipmapped_height", int),
    ("maximum_texture3d_width", int),
    ("maximum_texture3d_height", int),
    ("maximum_texture3d_depth", int),
    ("maximum_texture3d_width_alternate", int),
    ("maximum_texture3d_height_alternate", int),
    ("maximum_texture3d_depth_alternate", int),
    ("maximum_texturecubemap_width", int),
    ("maximum_texture1d_layered_width", int),
    ("maximum_texture1d_layered_layers", int),
    ("maximum_texture2d_layered_width", int),
    ("maximum_texture2d_layered_height", int),
    ("maximum_texture2d_layered_layers", int),
    ("maximum_texturecubemap_layered_width", int),
    ("maximum_texturecubemap_layered_layers", int),
    ("maximum_surface1d_width", int),
    ("maximum_surface2d_width", int),
    ("maximum_surface2d_height", int),
    ("maximum_surface3d_width", int),
    ("maximum_surface3d_height", int),
    ("maximum_surface3d_depth", int),
    ("maximum_surface1d_layered_width", int),
    ("maximum_surface1d_layered_layers", int),
    ("maximum_surface2d_layered_width", int),
    ("maximum_surface2d_layered_height", int),
    ("maximum_surface2d_layered_layers", int),
    ("maximum_surfacecubemap_width", int),
    ("maximum_surfacecubemap_layered_width", int),
    ("maximum_surfacecubemap_layered_layers", int),
    ("max_registers_per_block", int),
    ("clock_rate", int),
    ("texture_alignment", int),
    ("texture_pitch_alignment", int),
    ("gpu_overlap", bool),
    ("multiprocessor_count", int),
    ("kernel_exec_timeout", bool),
    ("integrated", bool),
    ("can_map_host_memory", bool),
    ("compute_mode", int),
    ("concurrent_kernels", bool),
    ("ecc_enabled", bool),
    ("pci_bus_id", int),
    ("pci_device_id", int),
    ("pci_domain_id", int),
    ("tcc_driver", bool),
    ("memory_clock_rate", int),
    ("global_memory_bus_width", int),
    ("l2_cache_size", int),
    ("max_threads_per_multiprocessor", int),
    ("unified_addressing", bool),
    ("compute_capability_major", int),
    ("compute_capability_minor", int),
    ("global_l1_cache_supported", bool),
    ("local_l1_cache_supported", bool),
    ("max_shared_memory_per_multiprocessor", int),
    ("max_registers_per_multiprocessor", int),
    ("managed_memory", bool),
    ("multi_gpu_board", bool),
    ("multi_gpu_board_group_id", int),
    ("host_native_atomic_supported", bool),
    ("single_to_double_precision_perf_ratio", int),
    ("pageable_memory_access", bool),
    ("concurrent_managed_access", bool),
    ("compute_preemption_supported", bool),
    ("can_use_host_pointer_for_registered_mem", bool),
    ("cooperative_launch", bool),
    ("max_shared_memory_per_block_optin", int),
    ("pageable_memory_access_uses_host_page_tables", bool),
    ("direct_managed_mem_access_from_host", bool),
    ("virtual_memory_management_supported", bool),
    ("handle_type_posix_file_descriptor_supported", bool),
    ("handle_type_win32_handle_supported", bool),
    ("handle_type_win32_kmt_handle_supported", bool),
    ("max_blocks_per_multiprocessor", int),
    ("generic_compression_supported", bool),
    ("max_persisting_l2_cache_size", int),
    ("max_access_policy_window_size", int),
    ("gpu_direct_rdma_with_cuda_vmm_supported", bool),
    ("reserved_shared_memory_per_block", int),
    ("sparse_cuda_array_supported", bool),
    ("read_only_host_register_supported", bool),
    ("memory_pools_supported", bool),
    ("gpu_direct_rdma_supported", bool),
    ("gpu_direct_rdma_flush_writes_options", int),
    ("gpu_direct_rdma_writes_ordering", int),
    ("mempool_supported_handle_types", int),
    ("deferred_mapping_cuda_array_supported", bool),
    ("surface_alignment", int),
    ("async_engine_count", int),
    ("can_tex2d_gather", bool),
    ("maximum_texture2d_gather_width", int),
    ("maximum_texture2d_gather_height", int),
    ("stream_priorities_supported", bool),
    ("can_flush_remote_writes", bool),
    ("host_register_supported", bool),
    ("timeline_semaphore_interop_supported", bool),
    ("cluster_launch", bool),
    ("can_use_64_bit_stream_mem_ops", bool),
    ("can_use_stream_wait_value_nor", bool),
    ("dma_buf_supported", bool),
    ("ipc_event_supported", bool),
    ("mem_sync_domain_count", int),
    ("tensor_map_access_supported", bool),
    ("handle_type_fabric_supported", bool),
    ("unified_function_pointers", bool),
    ("numa_config", int),
    ("numa_id", int),
    ("multicast_supported", bool),
    ("mps_enabled", bool),
    ("host_numa_id", int),
    ("d3d12_cig_supported", bool),
    ("mem_decompress_algorithm_mask", int),
    ("mem_decompress_maximum_length", int),
    ("vulkan_cig_supported", bool),
    ("gpu_pci_device_id", int),
    ("gpu_pci_subsystem_id", int),
    ("host_numa_virtual_memory_management_supported", bool),
    ("host_numa_memory_pools_supported", bool),
    ("host_numa_multinode_ipc_supported", bool),
]

# CUDA 13+ specific attributes
cuda_13_properties = [
    ("host_memory_pools_supported", bool),
    ("host_virtual_memory_management_supported", bool),
    ("host_alloc_dma_buf_supported", bool),
    ("only_partial_host_native_atomic_supported", bool),
]

cuda_base_properties += cuda_13_properties


@pytest.mark.parametrize("property_name, expected_type", cuda_base_properties)
def test_device_property_types(property_name, expected_type):
    device = Device()
    assert isinstance(getattr(device.properties, property_name), expected_type)


def test_device_properties_complete():
    device = Device()
    live_props = {attr for attr in dir(device.properties) if not attr.startswith("_")}
    tab_props = {attr for attr, _ in cuda_base_properties}

    assert len(tab_props) == len(cuda_base_properties)  # Ensure no duplicates.
    assert tab_props == live_props  # Ensure exact match.


@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.parametrize("driver_version", [12050, 12060, 12080])
def test_host_numa_memory_pools_supported_on_pre_12_9_driver(driver_version, tmp_path):
    script = textwrap.dedent(
        """
        import sys

        from cuda.bindings import driver

        simulated_driver_version = int(sys.argv[1])
        driver.cuDriverGetVersion = lambda: (driver.CUresult.CUDA_SUCCESS, simulated_driver_version)
        (status,) = driver.cuInit(0)
        if int(status) == int(driver.CUresult.CUDA_ERROR_NO_DEVICE):
            print("No CUDA device is available")
            raise SystemExit(77)
        assert int(status) == int(driver.CUresult.CUDA_SUCCESS), status
        status, device_count = driver.cuDeviceGetCount()
        if int(status) == int(driver.CUresult.CUDA_ERROR_NO_DEVICE) or (
            int(status) == int(driver.CUresult.CUDA_SUCCESS) and device_count == 0
        ):
            print("No CUDA device is available")
            raise SystemExit(77)
        assert int(status) == int(driver.CUresult.CUDA_SUCCESS), status
        status, device = driver.cuDeviceGet(0)
        assert int(status) == int(driver.CUresult.CUDA_SUCCESS), status

        from cuda.core._device import DeviceProperties

        properties = DeviceProperties._init(device)
        expected = (
            False
            if simulated_driver_version < 12060
            else properties.memory_pools_supported and not properties.integrated
        )
        assert properties.host_numa_memory_pools_supported is expected
        """
    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(  # noqa: S603 - executes a repository-owned test script
        [sys.executable, "-c", script, str(driver_version)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    if result.returncode == 77:
        pytest.skip(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr


# ============================================================================
# Device Equality Tests
# ============================================================================


def test_device_equality_same_id(init_cuda):
    """Devices with same device_id should be equal."""
    dev1 = Device(0)
    dev2 = Device(0)

    # On same thread, should be same object (singleton)
    assert dev1 is dev2, "Device is per-thread singleton"
    assert dev1 == dev2, "Same device_id should be equal"


def test_device_equality_reflexive(init_cuda):
    """Device should equal itself (reflexive property)."""
    device = Device(0)
    assert device == device, "Device should equal itself"


def test_device_inequality_different_id(init_cuda):
    """Devices with different device_id should not be equal."""
    try:
        dev0 = Device(0)
        dev1 = Device(1)

        assert dev0 != dev1, "Different devices should not be equal"
        assert dev0 != dev1, "Different devices should be not-equal"
    except (ValueError, Exception):
        pytest.skip("Test requires at least 2 CUDA devices")


def test_device_type_safety(init_cuda):
    """Comparing Device with wrong type should return False."""
    device = Device(0)

    assert (device == "not a device") is False
    assert (device == 123) is False
    assert (device is None) is False


# ============================================================================
# Device Hash Tests
# ============================================================================


def test_device_hash_consistency(init_cuda):
    """Hash of same Device object should be consistent."""
    device = Device(0)

    hash1 = hash(device)
    hash2 = hash(device)
    assert hash1 == hash2, "Hash should be consistent for same object"


def test_device_equality_same_id_hash(init_cuda):
    """Devices with same device_id should be equal."""
    dev1 = Device(0)
    dev2 = Device(0)

    # On same thread, should be same object (singleton)
    assert dev1 is dev2, "Device is per-thread singleton"
    assert dev1 == dev2, "Same device_id should be equal"
    assert hash(dev1) == hash(dev2), "Same device_id should hash equal"


def test_device_inequality_different_id_hash(init_cuda):
    """Devices with different device_id should not be equal."""
    try:
        # Only run test when two devices are available.
        dev0 = Device(0)
        dev1 = Device(1)

        assert dev0 != dev1, "Different devices should not be equal"
        assert hash(dev0) != hash(dev1), "Different devices should have different hashes"
    except (ValueError, Exception):
        # Test is skipped if only one device available
        pytest.skip("Test requires at least 2 CUDA devices")


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_device_pickle_round_trip(init_cuda):
    """Unpickling a Device in the same process and thread returns the same singleton."""
    for device in Device.get_all_devices():
        assert pickle.loads(pickle.dumps(device)) is device  # noqa: S301


def test_device_dict_key(init_cuda):
    """Devices should be usable as dictionary keys."""
    dev0 = Device(0)

    device_cache = {dev0: "gpu0_data"}
    assert device_cache[dev0] == "gpu0_data"

    # Getting device again should find same entry
    dev0_again = Device(0)
    assert device_cache[dev0_again] == "gpu0_data"


def test_device_set_membership(init_cuda):
    """Devices should work correctly in sets."""
    dev0_a = Device(0)
    dev0_b = Device(0)

    device_set = {dev0_a}

    # Same device_id should not add duplicate
    device_set.add(dev0_b)
    assert len(device_set) == 1, "Should not add duplicate device"


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_primary_context_shared_across_threads(init_cuda):
    """Threads racing to fill the process-wide primary-context cache all see the same Context."""
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    contexts = []

    def worker():
        dev = Device(init_cuda.device_id)
        barrier.wait()
        dev.set_current()
        contexts.append(dev.context)

    run_in_threads([worker] * num_threads, barrier=barrier, timeout=60)
    assert len(contexts) == num_threads
    assert all(ctx == init_cuda.context for ctx in contexts)


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_current_context_path_resolves_primary_context(init_cuda):
    """A Context built from the current context equals the primary Context, also on a worker thread."""
    primary = init_cuda.context
    stream_ctx = cuda.core.Stream.from_handle(int(driver.CU_STREAM_LEGACY)).context
    assert stream_ctx == primary

    def on_worker():
        dev = Device(init_cuda.device_id)
        dev.set_current()
        return cuda.core.Stream.from_handle(int(driver.CU_STREAM_LEGACY)).context

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(on_worker).result() == primary
