# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory-related test helpers (skip guards and resource factories)."""

import contextlib

import pytest

from cuda.core import (
    Device,
    DeviceMemoryResource,
    DeviceMemoryResourceOptions,
    ManagedMemoryResource,
    ManagedMemoryResourceOptions,
    PinnedMemoryResource,
    PinnedMemoryResourceOptions,
    VirtualMemoryResource,
    VirtualMemoryResourceOptions,
)
from cuda.core._memory._buffer import _live_owned_mempool_count
from cuda.core._memory._ipc import VirtualMemoryFdBufferDescriptor
from cuda.core._utils.cuda_utils import CUDAError, driver, handle_return
from cuda.core._utils.version import BUILD_CUDA_MAJOR, driver_version
from cuda_python_test_helpers import IS_WINDOWS

# (test id, resource class, options class) for each memory-pool-backed resource
# type. The ids are what CI history keys on, so keep them stable.
MEMPOOL_RESOURCE_CLASSES = [
    ("DeviceMR", DeviceMemoryResource, DeviceMemoryResourceOptions),
    ("PinnedMR", PinnedMemoryResource, PinnedMemoryResourceOptions),
    ("ManagedMR", ManagedMemoryResource, ManagedMemoryResourceOptions),
]

# Shareable handle type for VirtualMemoryResource allocations on this platform.
VMM_HANDLE_TYPE = "win32_kmt" if IS_WINDOWS else "posix_fd"


def pool_test_stream(device):
    """Return a new nonblocking stream for one pool-test invocation.

    Call it inside the test body so that each ``pytest-run-parallel`` worker
    gets its own stream. Do not turn it into a fixture: workers can share a
    fixture value, which would put them back on one stream.

    Pool tests use this instead of ``device.default_stream`` because
    concurrent pool teardown on the shared legacy default stream can hang or
    crash libcuda (NVIDIA/cuda-python#3350). The stream is not synchronized
    here; tests spell out any ordering they need, such as retiring an async
    free before closing the pool.
    """
    return device.create_stream()


class UnreleasedMemoryResourceWarning(Warning):
    """A test or fixture left an owned memory pool or VA reservation alive without ``init_cuda``."""


class BaselineMemoryResourceReleasedWarning(Warning):
    """An ``init_cuda`` test released an owned memory pool or VA reservation that existed before it started."""


def skip_if_pool_location_query_unsupported():
    """Skip unless an imported pool's location can be queried.

    That needs a CUDA 13 build of ``cuda.core`` and a 13.2 or later driver
    (``CU_MEMPOOL_ATTR_LOCATION_TYPE``). Without it, imports skip the check of
    the pool's kind; keep this in sync with ``MP_location_query_available``.
    """
    if BUILD_CUDA_MAJOR < 13:
        pytest.skip("checking a pool's location requires a CUDA 13 build of cuda.core")
    if driver_version() < (13, 2, 0):
        pytest.skip("checking a pool's location requires a 13.2 or later driver")


def skip_if_mempool_unsupported(device=None):
    """Skip unless ``device`` (default: device 0) supports memory pools."""
    if device is None:
        device = Device(0)
    if not device.properties.memory_pools_supported:
        pytest.skip("Device does not support mempool operations")


def skip_if_managed_mempool_unsupported(device=None):
    """Skip unless ``device`` (default: device 0) supports managed memory pools.

    This is a property check only; it never constructs a ``ManagedMemoryResource``,
    because looking up the device's default managed pool reserves virtual address
    space for the lifetime of the process. It does not check the CUDA major version
    of the ``cuda.core`` build: ``create_managed_memory_resource_or_skip`` skips
    builds without ``ManagedMemoryResource``.
    """
    if device is None:
        device = Device(0)
    skip_if_mempool_unsupported(device)
    if not device.properties.concurrent_managed_access:
        pytest.skip("Device does not support managed memory pool operations")


def is_pool_resource(mr):
    """Whether ``mr`` has the pool half of the IPC protocol (allocation handle, registry, uuid)."""
    return isinstance(mr, (DeviceMemoryResource, PinnedMemoryResource))


def import_pool_resource(cls, device, alloc_handle, numa_id=None):
    """Import the pool shared by ``alloc_handle`` as ``cls``, the class of the exporting resource.

    The class must match the exporter: importing a pinned pool as a
    ``DeviceMemoryResource`` (or the reverse) raises ``TypeError`` (#3502).
    ``numa_id`` is passed to ``PinnedMemoryResource.from_allocation_handle``
    and must be ``None`` for a ``DeviceMemoryResource``.
    """
    if cls is PinnedMemoryResource:
        return PinnedMemoryResource.from_allocation_handle(alloc_handle, numa_id=numa_id)
    assert cls is DeviceMemoryResource, cls
    assert numa_id is None, numa_id
    return DeviceMemoryResource.from_allocation_handle(device, alloc_handle)


def pool_supported_devices(mr_type, device):
    """Devices on which an imported pool of ``mr_type`` grants access in this process.

    A pinned (host-NUMA) pool grants device access to every device that supports
    host NUMA memory pools; a device pool grants access to its own device. Keep
    this in sync with ``_PMR_grant_device_access``.
    """
    if mr_type is PinnedMemoryResource:
        return [d for d in Device.get_all_devices() if d.properties.host_numa_memory_pools_supported]
    assert mr_type is DeviceMemoryResource, mr_type
    return [device]


def close_ipc_descriptor_on_exit(stack, descriptor):
    """Close a POSIX-FD descriptor's handles when the exit stack unwinds."""
    if isinstance(descriptor, VirtualMemoryFdBufferDescriptor):
        for handle in descriptor.handles:
            stack.callback(handle.close)
    return descriptor


def drain_on_exit(stack, synchronizable):
    """Make ``stack`` synchronize ``synchronizable`` (a stream or a device) when it closes.

    Closing a buffer imported from a memory pool enqueues a stream-ordered
    ``cuMemFreeAsync``, and the importer's free must complete before the
    exporter frees the allocation. Call this before entering the imported
    buffers on ``stack``: an ExitStack unwinds in reverse, so the sync then runs
    after they close, also when the body raises.
    """
    stack.callback(synchronizable.sync)


def enter_imported_pool(stack, cls, device, alloc_handle, numa_id=None):
    """Import the pool like :func:`import_pool_resource`, and register it to close on ``stack``.

    ``stack`` is a :class:`contextlib.ExitStack`. A pool resource is not a
    context manager, so it is entered through :func:`contextlib.closing`.
    """
    return stack.enter_context(contextlib.closing(import_pool_resource(cls, device, alloc_handle, numa_id)))


@contextlib.contextmanager
def child_device_keeping_pool_count():
    """Set the child's current device, and assert the owned-pool count returns to its baseline."""
    device = Device()
    device.set_current()
    baseline = _live_owned_mempool_count()
    yield device, baseline
    assert _live_owned_mempool_count() == baseline


def pool_access_flags(mr, device):
    """The ``CUmemAccess_flags`` that ``device`` has on the memory pool of ``mr`` in this process."""
    location = driver.CUmemLocation()
    location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    location.id = device.device_id
    return handle_return(driver.cuMemPoolGetAccess(driver.CUmemoryPool(int(mr.handle)), location))


def pool_access_by_device(mr):
    """Map each device ID to the ``CUmemAccess_flags`` it has on the memory pool of ``mr`` in this process."""
    return {device.device_id: pool_access_flags(mr, device) for device in Device.get_all_devices()}


def buffer_access_flags(buf, device_id):
    """The access a device has to ``buf``: 0 for none, 3 for read-write."""
    location = driver.CUmemLocation()
    location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    location.id = device_id
    return int(handle_return(driver.cuMemGetAccess(location, int(buf.handle))))


def skip_if_pinned_memory_unsupported(device):
    try:
        if not device.properties.host_memory_pools_supported:
            pytest.skip("Device does not support host mempool operations")
    except AttributeError:
        pytest.skip("PinnedMemoryResource requires CUDA 13.0 or later")


def skip_if_host_numa_pinned_memory_unsupported(device):
    """Skip unless ``device`` supports pinned pools on its host NUMA node, as IPC-enabled pinned pools are.

    Unlike ``skip_if_pinned_memory_unsupported``, this does not need the CUDA 13
    ``host_memory_pools_supported`` attribute, so it runs on CUDA 12 builds. It
    checks what ``PinnedMemoryResource`` checks for such a pool
    (``_host_pool_supported``); keep the two in sync.
    """
    if device.properties.host_numa_id < 0:
        pytest.skip("System does not support NUMA")
    if not device.properties.host_numa_memory_pools_supported:
        pytest.skip("Device does not support host NUMA memory pools")


def skip_if_managed_allocation_unsupported(device):
    """Skip unless ``device`` supports raw managed allocations (``cuMemAllocManaged``).

    Unlike ``skip_if_managed_mempool_unsupported``, this does not require managed
    memory pools.
    """
    if not device.properties.managed_memory:
        pytest.skip("Device does not support managed memory operations")


def create_managed_memory_resource_or_skip(*args, xfail_device=None, **kwargs):
    # Keep the established "skip" helper name for call-site readability.
    if not args and kwargs.get("options") is None and not Device().properties.concurrent_managed_access:
        # Without options this looks up the device's default managed pool, which
        # supports managed allocations only with concurrent managed access. Check
        # the property instead of the lookup's error: the driver returns
        # CUDA_ERROR_NOT_SUPPORTED on some machines and CUDA_ERROR_OUT_OF_MEMORY
        # on others. Dedicated pools (options given) work without it.
        pytest.skip("Device does not support concurrent managed memory access")
    try:
        return ManagedMemoryResource(*args, **kwargs)
    except CUDAError as e:
        if "CUDA_ERROR_NOT_SUPPORTED" in str(e):
            pytest.skip("ManagedMemoryResource is not supported on this platform/device")
        raise
    except RuntimeError as e:
        if "requires CUDA 13.0" in str(e):
            pytest.skip("ManagedMemoryResource requires CUDA 13.0 or later")
        if "concurrent managed access is not available" in str(e).lower():
            pytest.skip("Device does not support concurrent managed memory access")
        raise


def create_pinned_memory_resource_or_xfail(*args, xfail_device=None, **kwargs):
    return PinnedMemoryResource(*args, **kwargs)


def share_token(mr):
    """What a child needs to rebuild ``mr``: a pool's class and allocation handle, or the VMM resource itself."""
    return (type(mr), mr.allocation_handle) if is_pool_resource(mr) else mr


def import_token(device, token):
    """Rebuild a memory resource in a child from :func:`share_token`'s result."""
    if isinstance(token, VirtualMemoryResource):
        return token
    cls, alloc_handle = token
    return import_pool_resource(cls, device, alloc_handle)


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
