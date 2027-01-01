# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from cuda.bindings cimport cydriver
from cuda.core._memory._location cimport cumemlocation_from_id
from cuda.core._memory._memory_pool cimport (
    _MemPool,
    MP_acquire,
    MP_check_open,
    MP_init_create_pool,
    MP_raise_release_threshold,
    MP_require_open_ipc_data,
)
from cuda.core._memory cimport _ipc
from cuda.core._memory._ipc cimport IPCAllocationHandle, IPCDataForMR
from cuda.core._rt cimport MemoryPoolHandle, as_cu, get_device_mempool, get_last_error
from cuda.core._utils.cuda_utils cimport (
    check_or_create_options,
    HANDLE_RETURN,
)

from dataclasses import dataclass
import multiprocessing
import platform  # no-cython-lint
import uuid

from cuda.core._memory._peer_access_utils import PeerAccessibleBySetProxy, replace_peer_accessible_by
from cuda.core._utils.cuda_utils import check_multiprocessing_start_method

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cuda.core._device import Device

__all__ = ['DeviceMemoryResource', 'DeviceMemoryResourceOptions']


@dataclass
cdef class DeviceMemoryResourceOptions:
    """Customizable :obj:`~_memory.DeviceMemoryResource` options.

    Attributes
    ----------
    ipc_enabled : bool, optional
        Specifies whether to create an IPC-enabled memory pool. When set to
        True, the memory pool and its allocations can be shared with other
        processes. (Default to False)

    max_size : int, optional
        Maximum pool size. When set to 0, defaults to a system-dependent value.
        (Default to 0)
    """
    ipc_enabled : bool = False
    max_size : int = 0


cdef class DeviceMemoryResource(_MemPool):
    """
    A device memory resource managing a stream-ordered memory pool.

    Parameters
    ----------
    device_id : Device | int
        Device or Device ordinal for which a memory resource is constructed.

    options : DeviceMemoryResourceOptions
        Memory resource creation options.

        If set to `None`, the memory resource uses the driver's current
        stream-ordered memory pool for the specified `device_id`. If no memory
        pool is set as current, the driver's default memory pool for the device
        is used.

        If not set to `None`, a new memory pool is created, which is owned by
        the memory resource.

        When using an existing (current or default) memory pool, the returned
        device memory resource does not own the pool (`is_handle_owned` is
        `False`), and closing the resource has no effect.

    Notes
    -----
    To create an IPC-Enabled memory resource (MR) that is capable of sharing
    allocations between processes, specify ``ipc_enabled=True`` in the initializer
    option. Sharing an allocation is a two-step procedure that involves
    mapping a memory resource and then mapping buffers owned by that resource.
    These steps can be accomplished in several ways.

    An IPC-enabled memory resource can allocate memory buffers but cannot
    receive shared buffers. Mapping an MR to another process creates a "mapped
    memory resource" (MMR). An MMR cannot allocate memory buffers and can only
    receive shared buffers. MRs and MMRs are both of type
    :class:`DeviceMemoryResource` and can be distinguished via
    :attr:`DeviceMemoryResource.is_mapped`.

    An MR is shared via an allocation handle accessed through the
    :attr:`DeviceMemoryResource.allocation_handle` property. The allocation
    handle has a platform-specific interpretation; however, memory IPC is
    currently only supported for Linux, and in that case allocation handles
    are file descriptors. After sending an allocation handle to another
    process, it can be used to create an MMR by invoking
    :meth:`DeviceMemoryResource.from_allocation_handle`.

    Buffers can be shared as serializable descriptors accessed through the
    :attr:`Buffer.ipc_descriptor` property. In a receiving process, a shared
    buffer is created by invoking :meth:`Buffer.from_ipc_descriptor` with an
    MMR and buffer descriptor, where the MMR corresponds to the MR that
    created the described buffer.

    To help manage the association between memory resources and buffers, a
    registry is provided. Every MR has a unique identifier (UUID). MMRs can be
    registered by calling :meth:`DeviceMemoryResource.register` with the UUID
    of the corresponding MR. Registered MMRs can be looked up via
    :meth:`DeviceMemoryResource.from_registry`. When registering MMRs in this
    way, the use of buffer descriptors can be avoided. Instead, buffer objects
    can themselves be serialized and transferred directly. Serialization embeds
    the UUID, which is used to locate the correct MMR during reconstruction.

    IPC-enabled memory resources interoperate with the :mod:`multiprocessing`
    module to provide a simplified interface. This approach can avoid direct
    use of allocation handles, buffer descriptors, MMRs, and the registry. When
    using :mod:`multiprocessing` to spawn processes or send objects through
    communication channels such as :class:`multiprocessing.Queue`,
    :class:`multiprocessing.Pipe`, or :class:`multiprocessing.Connection`,
    :class:`Buffer` objects may be sent directly, and in such cases the process
    for creating MMRs and mapping buffers will be handled automatically.

    For greater efficiency when transferring many buffers, one may also send
    MRs and buffers separately. When an MR is sent via :mod:`multiprocessing`,
    an MMR is created and registered in the receiving process, for the device
    with the same UUID as the MR's device, whatever its ordinal is there; if
    that device is not visible, unpickling raises ``RuntimeError``. Subsequently,
    buffers may be serialized and transferred using ordinary :mod:`pickle`
    methods.  The reconstruction procedure uses the registry to find the
    associated MMR. Unpickling a :class:`Buffer` performs an IPC import from
    the embedded descriptor; only unpickle buffers received from trusted peers.

    Warning
    -------
    IPC descriptors and pickled buffers cross a trust boundary between
    cooperating same-host processes. A malicious peer can supply crafted
    descriptor fields. Use :meth:`Buffer.from_ipc_descriptor` only with
    descriptors from trusted peers, and do not unpickle buffers from
    untrusted sources.
    """

    def __cinit__(self, *args, **kwargs) -> None:
        self._dev_id = cydriver.CU_DEVICE_INVALID

    def __init__(
        self,
        device_id: Device | int,
        options: DeviceMemoryResourceOptions | None = None
    ) -> None:
        _DMR_init(self, device_id, options)

    def __reduce__(self) -> tuple[object, ...]:
        cdef IPCDataForMR ipc_data = MP_require_open_ipc_data(self)
        return DeviceMemoryResource.from_registry, (getattr(ipc_data, 'uuid', None),)

    @staticmethod
    def from_registry(uuid: uuid.UUID) -> DeviceMemoryResource:  # no-cython-lint
        """
        Obtain a registered mapped memory resource.

        Raises
        ------
        RuntimeError
            If no mapped memory resource is found in the registry.
        """
        return <DeviceMemoryResource>(_ipc.MP_from_registry(uuid))

    def register(self, uuid: uuid.UUID) -> DeviceMemoryResource:  # no-cython-lint
        """
        Register a mapped memory resource.

        Returns
        -------
        The registered mapped memory resource. If one was previously registered
        with the given key, it is returned.

        Raises
        ------
        RuntimeError
            If the memory resource is not IPC-enabled.
        ValueError
            If the memory resource already has a different UUID.
        """
        return <DeviceMemoryResource>(_ipc.MP_register(self, uuid))

    @classmethod
    def from_allocation_handle(
        cls, device_id: Device | int, alloc_handle: int | IPCAllocationHandle
    ) -> DeviceMemoryResource:
        """Create a device memory resource from an allocation handle.

        Construct a new `DeviceMemoryResource` instance that imports a memory
        pool from a shareable handle. The memory pool is marked as owned.

        Parameters
        ----------
        device_id : int | Device
            The pool's owning device, as a Device object or an ordinal in this
            process. To grant a different device access, use
            :attr:`DeviceMemoryResource.peer_accessible_by` after importing the pool. A CUDA 13 build
            of ``cuda.core`` with a 13.2 or later driver checks this value for
            pools that report a plain device location. For locality-domain pools
            or when the location query is unavailable, the caller supplies the
            owner.

        alloc_handle : int | IPCAllocationHandle
            The shareable handle of the device memory resource to import. If an
            integer is supplied, it must represent a valid platform-specific
            handle. It is the caller's responsibility to close that handle.

        Returns
        -------
            A new device memory resource instance with the imported handle. If
            the handle's memory resource is already registered in this process,
            that resource is returned with its original device.

        Raises
        ------
        TypeError
            If the handle refers to a host memory pool, which must be imported
            with :meth:`PinnedMemoryResource.from_allocation_handle`. The
            pool's kind is checked with a CUDA 13 build of ``cuda.core`` and a
            13.2 or later driver. Otherwise it is checked only when the
            handle's memory resource is already registered in this process.
        ValueError
            If ``device_id`` does not match the pool's owning device as
            reported by the driver or by the resource already registered in
            this process for the handle.
        RuntimeError
            If the driver reports that the pool's owning device is not visible
            to this process.
        """
        from .._device import Device
        cdef int dev_id = Device(device_id).device_id
        cdef DeviceMemoryResource mr = <DeviceMemoryResource>(
            _ipc.MP_from_allocation_handle(cls, alloc_handle, _DMR_init_imported, dev_id))
        # The import hook does not run on a registry hit. It may also have run
        # on a different resource if another import won the registration race.
        _DMR_check_device_id(dev_id, mr._dev_id)
        return mr

    @property
    def allocation_handle(self) -> IPCAllocationHandle:
        """Shareable handle for this memory pool (requires IPC).

        The handle can be used to share the memory pool with other processes.
        The handle is cached in this `MemoryResource` and owned by it.
        """
        cdef IPCDataForMR ipc_data = MP_require_open_ipc_data(self)
        if ipc_data is None:
            raise RuntimeError("Memory resource is not IPC-enabled")
        return ipc_data._alloc_handle

    @property
    def device_id(self) -> int:
        """The associated device ordinal."""
        return self._dev_id

    @property
    def peer_accessible_by(self) -> PeerAccessibleBySetProxy:
        """
        Get or set the devices that can access allocations from this memory
        pool. Access can be modified at any time and affects all allocations
        from this memory pool.

        Returns a set-like proxy of :obj:`~_device.Device` objects that manages
        peer access. Inputs are accepted as either :obj:`~_device.Device`
        objects or device-ordinal :class:`int` values.

        Examples
        --------
        >>> dmr = DeviceMemoryResource(0)
        >>> dmr.peer_accessible_by = {1}   # grant access to device 1
        >>> assert 1 in dmr.peer_accessible_by
        >>> dmr.peer_accessible_by.add(2)  # update access to include device 2
        >>> dmr.peer_accessible_by = []    # revoke peer access
        """
        MP_check_open(self)
        return PeerAccessibleBySetProxy(self)

    @peer_accessible_by.setter
    def peer_accessible_by(self, devices) -> None:
        replace_peer_accessible_by(self, devices)

    @property
    def is_device_accessible(self) -> bool:
        """Return True. This memory resource provides device-accessible buffers."""
        return True

    @property
    def is_host_accessible(self) -> bool:
        """Return False. This memory resource does not provide host-accessible buffers."""
        return False


cdef inline _DMR_init(DeviceMemoryResource self, device_id, options):
    from .._device import Device
    cdef int dev_id = Device(device_id).device_id
    cdef DeviceMemoryResourceOptions opts = check_or_create_options(
        DeviceMemoryResourceOptions, options, "DeviceMemoryResource options",
        keep_none=True
    )
    cdef bint ipc_enabled = False
    cdef size_t max_size = 0

    self._dev_id = dev_id

    if opts is not None:
        ipc_enabled = opts.ipc_enabled
        if ipc_enabled and not _ipc.is_supported():
            raise RuntimeError(f"IPC is not available on {platform.system()}")
        max_size = opts.max_size

    if opts is None:
        self._h_pool = get_device_mempool(dev_id)
        if not self._h_pool:
            HANDLE_RETURN(get_last_error())
            raise RuntimeError(
                f"Failed to initialize DeviceMemoryResource for device {dev_id}: "
                "cuda-core returned an empty memory pool handle without recording a CUDA error. "
                "This is an internal cuda-core error; please report it with your CUDA driver, "
                "CUDA Toolkit, and cuda-python versions."
            )
        self._mempool_owned = False
        MP_raise_release_threshold(self)
    else:
        MP_init_create_pool(
            self,
            cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE,
            dev_id,
            cydriver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED,
            ipc_enabled,
            max_size,
        )


cdef inline int _DMR_check_device_id(int requested, int owner) except -1:
    if requested != owner:
        raise ValueError(
            f"device_id {requested} does not match the owning device of the memory pool, "
            f"which is {owner} in this process")
    return 0


cdef int _DMR_init_imported(_MemPool mr, object dev_id) except? -1:
    cdef int requested = dev_id
    cdef int owner = requested
    IF CUDA_CORE_BUILD_MAJOR >= 13:
        cdef cydriver.CUmemLocation loc
        if _ipc.MP_check_import_location(mr, False, &loc):
            if loc.type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_INVISIBLE:
                raise RuntimeError("The owning device of the imported memory pool is not visible to this process")
            if loc.type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE:
                owner = loc.id
                _DMR_check_device_id(requested, owner)
            # The encoding of the location ID for locality-domain pools is
            # not documented. Keep using the caller-supplied owner for them.
    # Runs before the resource is registered: a concurrent import of the same
    # UUID returns it from the registry and must not write to it.
    (<DeviceMemoryResource>mr)._dev_id = owner
    return 0


# Note: this is referenced in instructions to debug nvbug 5698116.
cpdef str DMR_mempool_get_access(DeviceMemoryResource dmr, int device_id):
    """
    Probes peer access from the given device using cuMemPoolGetAccess.

    Parameters
    ----------
    device_id : int or Device
        The device to query access for.

    Returns
    -------
    str
        Access permissions: "rw" for read-write, "r" for read-only, "" for no access.
    """
    from .._device import Device

    cdef MemoryPoolHandle h_pool
    MP_acquire(dmr, h_pool)
    cdef int dev_id = Device(device_id).device_id
    cdef cydriver.CUmemAccess_flags flags
    cdef cydriver.CUmemLocation location = cumemlocation_from_id(
        cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, dev_id)

    with nogil:
        HANDLE_RETURN(cydriver.cuMemPoolGetAccess(&flags, as_cu(h_pool), &location))

    if flags == cydriver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE:
        return "rw"
    elif flags == cydriver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ:
        return "r"
    else:
        return ""


def _deep_reduce_device_memory_resource(mr) -> tuple[object, ...]:
    check_multiprocessing_start_method()
    from .._device import Device
    # Device ordinals are per process; the receiver maps the UUID to its own device.
    device_uuid = Device(mr.device_id).uuid
    alloc_handle = mr.allocation_handle
    return _reconstruct_device_memory_resource, (type(mr), device_uuid, alloc_handle)


def _reconstruct_device_memory_resource(
    cls: type, device_uuid: str, IPCAllocationHandle alloc_handle not None: IPCAllocationHandle
) -> DeviceMemoryResource:
    from .._device import _device_from_uuid
    return cls.from_allocation_handle(_device_from_uuid(device_uuid), alloc_handle)


multiprocessing.reduction.register(DeviceMemoryResource, _deep_reduce_device_memory_resource)
