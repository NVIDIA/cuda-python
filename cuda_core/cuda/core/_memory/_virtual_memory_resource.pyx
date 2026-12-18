# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from libc.string cimport memset
from libcpp.vector cimport vector

cimport cpython

from cuda.bindings cimport cydriver
from cuda.core._memory._buffer cimport (
    Buffer,
    Buffer_check_open,
    Buffer_from_deviceptr_handle,
    MemoryResource,
)
from cuda.core._memory._ipc cimport (
    IPCAllocationHandle,
    IPCDataForBuffer,
    _VirtualMemoryDescriptor,
    VirtualMemoryFabricBufferDescriptor,
    VirtualMemoryFdBufferDescriptor,
)
from cuda.core._rt cimport (
    ContextHandle,
    DevicePtrHandle,
    MemAllocationHandle,
    StreamHandle,
    VaMappingHandle,
    VaReservationHandle,
    VmmRangeHandle,
    as_cu,
    create_legacy_stream_for_context,
    create_mem_allocation_handle,
    create_va_mapping_handle,
    create_va_reservation_handle,
    create_vmm_range,
    deallocation_stream,
    deviceptr_create_vmm,
    get_last_error,
    get_primary_context,
    import_mem_allocation_handle,
    mem_allocation_is_imported,
    mem_allocation_size,
    set_deallocation_stream,
    va_mapping_allocation,
    vmm_range,
    vmm_range_mappings,
    vmm_range_total,
)
from cuda.core._stream cimport Stream, Stream_accept, Stream_handle_is_default_token, Stream_is_default_token
from cuda.core._utils.cuda_utils cimport HANDLE_RETURN, check_or_create_options

import os
import platform
from dataclasses import dataclass, field, replace
from multiprocessing import context as _mp_context
from typing import TYPE_CHECKING, Iterable

from cuda.core._device import Device, _device_from_uuid
from cuda.core._utils.cuda_utils import driver
from cuda.core.typing import (
    DevicePointerType,
    VirtualMemoryAccessType,
    VirtualMemoryAllocationType,
    VirtualMemoryGranularityType,
    VirtualMemoryHandleType,
    VirtualMemoryLocationType,
)

if TYPE_CHECKING:
    from cuda.core.graph import GraphBuilder

__all__ = ["VirtualMemoryBuffer", "VirtualMemoryResource", "VirtualMemoryResourceOptions"]

# Location types whose physical backing lives in host memory. Shared by
# VirtualMemoryResource.__init__ and is_host_accessible so the two cannot drift.
_HOST_LOCATION_TYPES = frozenset(
    {
        VirtualMemoryLocationType.HOST,
        VirtualMemoryLocationType.HOST_NUMA,
        VirtualMemoryLocationType.HOST_NUMA_CURRENT,
    }
)

# Handle types whose exported handles cuda.core can carry to another process.
# POSIX file descriptors and plain fabric handles are transported on Linux.
# Win32 KMT handles have no transport here.
_IPC_HANDLE_TYPES = (
    frozenset({VirtualMemoryHandleType.POSIX_FD, VirtualMemoryHandleType.FABRIC})
    if platform.system() == "Linux" else frozenset()
)


@dataclass
class VirtualMemoryResourceOptions:
    """A configuration object for the VirtualMemoryResource
       Stores configuration information which tells the resource how to use the CUDA VMM APIs

    Attributes
    ----------
    allocation_type: :obj:`~_memory.VirtualMemoryAllocationType` | str
        Controls the type of allocation. Only ``"pinned"`` is supported;
        use :class:`ManagedMemoryResource` for managed memory.
    location_type: :obj:`~_memory.VirtualMemoryLocationType` | str
        Controls the location of the allocation. ``"host_numa"`` requires
        ``numa_id``. ``"host_numa_current"`` is rejected because the driver
        does not accept it for physical allocations.
    handle_type: :obj:`~_memory.VirtualMemoryHandleType` | str | None
        Export handle type for the physical allocation, and the switch for
        sharing buffers with other processes (see
        :attr:`VirtualMemoryResource.is_ipc_enabled`). Use ``"posix_fd"`` or
        ``"fabric"`` on Linux if you plan to import/export the allocation.
        Fabric handles work with plain ``pickle`` and pin nothing: keep the
        exporting buffer alive until every importer has imported it. Sharing
        is supported on one node; multi-node sharing is untested. Fabric needs
        an NVLink fabric and an accessible IMEX channel
        (``/dev/nvidia-caps-imex-channels/channel*``); construction raises
        ``RuntimeError`` if the device reports no fabric handle support. A
        device can report support while the allocation is refused, because
        the attribute does not check for an NVLink fabric and older drivers
        do not check for an IMEX channel; the allocation then fails with a
        driver error that says so.
        Use `None` if you don't need an exportable handle. The default is
        `None` on Windows and ``"posix_fd"`` otherwise.
        ``location_type="host"`` requires `None`.
    gpu_direct_rdma: bool
        Hint that the allocation should be GDR-capable (if supported).
    granularity: :obj:`~_memory.VirtualMemoryGranularityType` | str
        Controls granularity query and size rounding.
    addr_hint: int
        A (optional) virtual address hint to try to reserve at. Setting it to 0 lets the CUDA driver decide.
    addr_align: int
        Alignment for the VA reservation. If `None`, use the queried granularity.
    peers: Iterable[int]
        Extra device IDs that should be granted access in addition to ``device``.
        The options store them as a tuple.
    self_access: :obj:`~_memory.VirtualMemoryAccessType` | None | str
        Access flags for the owning device.
    peer_access: :obj:`~_memory.VirtualMemoryAccessType` | None | str
        Access flags for peers.
    numa_id: int | None
        Host NUMA node of the allocation. Required for
        ``location_type="host_numa"`` and rejected for every other location
        type. Must be >= 0; ``Device.properties.host_numa_id`` is the node
        closest to a device. On a system without NUMA, ``host_numa_id`` is -1
        and the driver expects ``numa_id=0``.
    """

    allocation_type: VirtualMemoryAllocationType = VirtualMemoryAllocationType.PINNED
    location_type: VirtualMemoryLocationType = VirtualMemoryLocationType.DEVICE
    handle_type: VirtualMemoryHandleType | str | None = field(
        default_factory=lambda: None if platform.system() == "Windows" else VirtualMemoryHandleType.POSIX_FD
    )
    granularity: VirtualMemoryGranularityType = VirtualMemoryGranularityType.RECOMMENDED
    gpu_direct_rdma: bool = False
    addr_hint: int | None = 0
    addr_align: int | None = None
    peers: Iterable[int] = field(default_factory=tuple)
    self_access: VirtualMemoryAccessType = VirtualMemoryAccessType.READ_WRITE
    peer_access: VirtualMemoryAccessType = VirtualMemoryAccessType.READ_WRITE
    numa_id: int | None = None

    _a = driver.CUmemAccess_flags
    _access_flags = {  # noqa: RUF012
        VirtualMemoryAccessType.READ_WRITE: _a.CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        VirtualMemoryAccessType.READ: _a.CU_MEM_ACCESS_FLAGS_PROT_READ,
        None: 0,
    }
    _h = driver.CUmemAllocationHandleType
    _handle_types = {  # noqa: RUF012
        None: _h.CU_MEM_HANDLE_TYPE_NONE,
        VirtualMemoryHandleType.POSIX_FD: _h.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        VirtualMemoryHandleType.WIN32_KMT: _h.CU_MEM_HANDLE_TYPE_WIN32_KMT,
        VirtualMemoryHandleType.FABRIC: _h.CU_MEM_HANDLE_TYPE_FABRIC,
    }
    _g = driver.CUmemAllocationGranularity_flags
    _granularity = {  # noqa: RUF012
        VirtualMemoryGranularityType.RECOMMENDED: _g.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        VirtualMemoryGranularityType.MINIMUM: _g.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    }
    _l = driver.CUmemLocationType
    _location_type = {  # noqa: RUF012
        VirtualMemoryLocationType.DEVICE: _l.CU_MEM_LOCATION_TYPE_DEVICE,
        VirtualMemoryLocationType.HOST: _l.CU_MEM_LOCATION_TYPE_HOST,
        VirtualMemoryLocationType.HOST_NUMA: _l.CU_MEM_LOCATION_TYPE_HOST_NUMA,
        VirtualMemoryLocationType.HOST_NUMA_CURRENT: _l.CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT,
    }
    _t = driver.CUmemAllocationType
    # cuMemCreate only supports PINNED, even on CUDA 13 builds with a MANAGED enum member.
    _allocation_type = {VirtualMemoryAllocationType.PINNED: _t.CU_MEM_ALLOCATION_TYPE_PINNED}  # noqa: RUF012

    def __post_init__(self) -> None:
        self._allocation_type_to_driver(self.allocation_type)
        # Allocation and pickling each read the peers, so a one-shot iterable
        # such as a generator must not reach them.
        self.peers = tuple(int(peer) for peer in self.peers)

    @staticmethod
    def _access_to_flags(spec: VirtualMemoryAccessType | None) -> int:
        flags = VirtualMemoryResourceOptions._access_flags.get(spec)
        if flags is None:
            raise ValueError(f"Unknown access spec: {spec!r}")
        return flags  # type: ignore[no-any-return]

    @staticmethod
    def _allocation_type_to_driver(spec: VirtualMemoryAllocationType) -> int:
        alloc_type = VirtualMemoryResourceOptions._allocation_type.get(spec)
        if alloc_type is None:
            raise ValueError(f"Unsupported allocation_type: {spec!r}")
        return alloc_type  # type: ignore[no-any-return]

    @staticmethod
    def _location_type_to_driver(spec: VirtualMemoryLocationType) -> int:
        loc_type = VirtualMemoryResourceOptions._location_type.get(spec)
        if loc_type is None:
            raise ValueError(f"Unsupported location_type: {spec!r}")
        return loc_type  # type: ignore[no-any-return]

    @staticmethod
    def _handle_type_to_driver(spec: VirtualMemoryHandleType | str | None) -> int:
        if spec == "win32":
            raise NotImplementedError("win32 is currently not supported, please reach out to the CUDA Python team")
        handle_type = VirtualMemoryResourceOptions._handle_types.get(spec)
        if handle_type is None:
            raise ValueError(f"Unsupported handle_type: {spec!r}")
        return handle_type  # type: ignore[no-any-return]

    @staticmethod
    def _granularity_to_driver(spec: VirtualMemoryGranularityType) -> int:
        granularity = VirtualMemoryResourceOptions._granularity.get(spec)
        if granularity is None:
            raise ValueError(f"Unsupported granularity: {spec!r}")
        return granularity  # type: ignore[no-any-return]


cdef inline size_t _align_up(size_t size, size_t gran) except? 0:
    """Round ``size`` up to a multiple of ``gran``.

    Raises ``OverflowError`` instead of wrapping when the rounded size does not
    fit in ``size_t``.
    """
    if size > <size_t>-1 - (gran - 1):
        raise OverflowError(f"size {size} rounded up to the {gran}-byte granularity does not fit in size_t")
    return (size + gran - 1) // gran * gran


cdef bint _stream_is_capturing(cydriver.CUstream s) except -1:
    cdef cydriver.CUstreamCaptureStatus cap_status
    IF CUDA_CORE_BUILD_MAJOR >= 13:
        HANDLE_RETURN(cydriver.cuStreamGetCaptureInfo(s, &cap_status, NULL, NULL, NULL, NULL, NULL))
    ELSE:
        HANDLE_RETURN(cydriver.cuStreamGetCaptureInfo(s, &cap_status, NULL, NULL, NULL, NULL))
    return cap_status == cydriver.CU_STREAM_CAPTURE_STATUS_ACTIVE


cdef int _raise_last_error() except -1:
    """Raise the status a handle factory recorded when it returned empty."""
    HANDLE_RETURN(get_last_error())
    raise RuntimeError(
        "internal cuda.core error, please report: a virtual memory handle factory "
        "returned an empty handle without recording a CUDA error"
    )


cdef int _raise_last_error_noting(str detail) except -1:
    """Raise the status a handle factory recorded, with ``detail`` attached as a note."""
    try:
        _raise_last_error()
    except Exception as exc:
        exc.add_note(detail)
        raise
    return 0


cdef int _raise_allocation_error(
    cydriver.CUresult status, cydriver.CUmemAllocationHandleType requested_handle_types
) except -1:
    """Raise a physical-allocation failure, noting possible fabric configuration errors."""
    if (requested_handle_types == cydriver.CU_MEM_HANDLE_TYPE_FABRIC
            and status in (cydriver.CUDA_ERROR_NOT_PERMITTED,
                           cydriver.CUDA_ERROR_NOT_SUPPORTED,
                           cydriver.CUDA_ERROR_INVALID_VALUE)):
        _check_noting(
            status,
            "while creating a physical allocation with a fabric handle; fabric handles need an NVLink fabric "
            "and an accessible IMEX channel, and a device can report support while the allocation is refused "
            "(the attribute does not check for an NVLink fabric, and older drivers do not check for an IMEX "
            "channel)"
        )
    HANDLE_RETURN(status)
    raise RuntimeError(
        "internal cuda.core error, please report: a physical allocation factory "
        "returned an empty handle without recording a CUDA error"
    )


cdef int _check_noting(cydriver.CUresult status, str detail) except -1:
    """``HANDLE_RETURN(status)``, with ``detail`` attached to the raised error as a note."""
    if status == cydriver.CUDA_SUCCESS:
        return 0
    try:
        HANDLE_RETURN(status)
    except Exception as exc:
        exc.add_note(detail)
        raise
    return 0


cdef str _describe_location(cydriver.CUmemLocation loc):
    """Name a driver memory location for an error message."""
    if loc.type == cydriver.CU_MEM_LOCATION_TYPE_DEVICE:
        return f"device {loc.id}"
    if loc.type == cydriver.CU_MEM_LOCATION_TYPE_HOST:
        return "host memory"
    if loc.type == cydriver.CU_MEM_LOCATION_TYPE_HOST_NUMA:
        return f"host NUMA node {loc.id}"
    if loc.type == cydriver.CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT:
        return "the current host NUMA node"
    return f"location type {<int>loc.type}"


cdef class VirtualMemoryBuffer(Buffer):
    """A :class:`Buffer` returned by :class:`VirtualMemoryResource`.

    The buffer owns its address reservations, physical allocations and
    mappings through its device pointer handle; closing it is the only way
    to release them. A buffer returned by
    :meth:`VirtualMemoryResource.modify_allocation` aliases the buffer it
    was grown from: the two share their physical memory, and that memory is
    freed when the last buffer that maps it closes.
    """

    @property
    def ipc_descriptor(self) -> VirtualMemoryFdBufferDescriptor | VirtualMemoryFabricBufferDescriptor:
        """A new descriptor for sharing this buffer with other processes.

        The descriptor type follows the resource's ``handle_type``. Fabric
        descriptors carry plain bytes and pin nothing: keep the exporting
        buffer alive until every importer has imported it. Plain ``pickle``
        works for fabric descriptors and buffers.

        For ``"posix_fd"``, every access exports the physical allocations
        again and returns a new descriptor that owns one file descriptor per
        allocation; the file descriptors close when the descriptor is
        released. Keep the descriptor in a variable while you use its
        ``fds``: the numbers from ``buf.ipc_descriptor.fds`` alone may
        already be closed. A descriptor pins the physical memory while it
        exists, in every process that holds one, and nothing else does: the
        buffer itself keeps no descriptor, so it pins nothing beyond its own
        mapping.
        Pickling the buffer through ``multiprocessing`` builds a transient
        descriptor, so the sender holds no file descriptors between sends;
        a buffer passed as a ``Process`` argument is the exception, because
        the child receives the file descriptors when it is spawned, after
        pickling, so that descriptor lives until the ``Process`` object is
        released. Requires a resource whose ``handle_type`` can be shared; see
        :attr:`VirtualMemoryResource.is_ipc_enabled`. Import with
        :meth:`Buffer.from_ipc_descriptor` and a
        :class:`VirtualMemoryResource` of the receiving process, or send the
        buffer itself.

        Raises
        ------
        RuntimeError
            If the resource is not IPC-enabled, or the buffer contains memory
            imported from another process (an import, or a buffer
            :meth:`VirtualMemoryResource.modify_allocation` derived from
            one): such memory cannot be exported again. Forward the descriptor
            it was imported from, or copy the data into a buffer this process
            allocated. The check happens before any driver call.
        """
        Buffer_check_open(self)
        return _export_ipc_descriptor(self)

    def __reduce__(self) -> tuple[object, ...]:
        # Unpickling performs a live import from the descriptor; only deserialize
        # Buffers from a trusted principal. Must not serialize the parent's stream.
        Buffer_check_open(self)
        desc = _export_ipc_descriptor(self)
        if isinstance(desc, VirtualMemoryFabricBufferDescriptor):
            return Buffer._reduce_helper, (self.memory_resource, desc)
        popen = _mp_context.get_spawning_popen()
        if popen is not None:
            # A Queue, Pipe, or Pool duplicates the file descriptors while this
            # transient descriptor is alive. A spawned Process does not: it
            # records their numbers now and hands them to the child when it is
            # created, after pickling has finished. Keep the descriptor on the
            # Popen until then; the Popen dies with the Process object.
            vars(popen).setdefault("_cuda_core_descriptors_until_spawned", []).append(desc)
        return Buffer._reduce_helper, (self.memory_resource, desc)

    def close(self, stream: Stream | GraphBuilder | None = None) -> None:
        """Release this buffer's share of its address range.

        Each mapping, reservation and physical allocation goes away when the
        last buffer that holds it closes. Virtual memory is unmapped
        synchronously, so this call waits for the work queued on the
        deallocation stream before it releases this buffer's share; a buffer
        released by the garbage collector waits at that point instead. The
        unmap cannot be captured. When the stream this close uses, given or recorded, is not
        a default stream and is capturing, the call raises and leaves the
        buffer open. A default stream is checked when the range is released
        instead: if synchronizing it would disturb a capture in its context,
        the release reports a :class:`CUDAWarning` and unmaps without
        synchronizing that stream.

        Parameters
        ----------
        stream : :obj:`~_stream.Stream` | :obj:`~graph.GraphBuilder`, optional
            If given, replaces the recorded deallocation stream, as for
            :meth:`Buffer.close`.
        """
        cdef Stream s
        cdef StreamHandle h
        if not self._h_ptr:
            return
        if stream is not None:
            s = Stream_accept(stream)
            h = s._h_stream
        else:
            # Empty when no stream was recorded (host-located memory).
            h = deallocation_stream(self._h_ptr)
        # Default-stream tokens are checked by the range deleter under their
        # assigned context; a real stream can be checked here and refused.
        if h and not Stream_handle_is_default_token(as_cu(h)) and _stream_is_capturing(as_cu(h)):
            raise RuntimeError(
                "cannot close a VirtualMemoryResource buffer on a capturing stream: "
                "virtual memory deallocation is synchronous and cannot be captured"
            )
        Buffer.close(self, stream)


cdef class VirtualMemoryResource(MemoryResource):
    """Create a device memory resource that uses the CUDA VMM APIs to allocate memory.

    Parameters
    ----------
    device_id : Device | int
        Device for which a memory resource is constructed.

    config : VirtualMemoryResourceOptions, optional
        A configuration object for the VirtualMemoryResource


    Warning
    -------
        This is a low-level API that is provided only for convenience. Make sure you fully understand
        how CUDA Virtual Memory Management works before using this. Other MemoryResource subclasses
        in cuda.core should already meet the common needs.

        A shared buffer's descriptor comes from the exporting process, over a channel that the
        application controls. ``cuda.core`` treats it as trusted input: obtain descriptors only
        from processes you trust, and import them only through :meth:`Buffer.from_ipc_descriptor`.
        That method checks what it can, and the driver rejects a size that does not match the
        exported allocation. These checks catch mistakes; they cannot make a descriptor from an
        untrusted process safe to import. Unpickling a shared buffer performs a live import, so
        unpickle buffers only from a trusted principal. A POSIX fd descriptor pins the physical
        memory while it exists; release it when the receiver has imported it. Fabric descriptors
        pin nothing; keep the exporting buffer alive until every importer has imported it.

    Notes
    -----
    Every buffer this resource returns is a :class:`VirtualMemoryBuffer` that
    owns its address reservations, physical allocations and mappings; closing
    the buffer releases them. :meth:`deallocate` is not involved in that path.

    Virtual memory is unmapped synchronously, so closing a buffer waits for
    the work queued on its deallocation stream. A buffer released by the
    garbage collector waits at that point instead. To control when the wait
    happens, close the buffer explicitly or record an idle stream with
    :meth:`Buffer.set_deallocation_stream`.

    Buffers can be shared with other processes when ``config.handle_type``
    is ``"posix_fd"`` or ``"fabric"`` on Linux;
    ``handle_type`` is the switch and :attr:`is_ipc_enabled` the query. The
    rules that follow describe POSIX file descriptors.
    :attr:`Buffer.ipc_descriptor` exports the physical allocations that back
    a buffer, one file descriptor each, into a new descriptor on every
    access; :meth:`Buffer.from_ipc_descriptor` imports a descriptor with a
    ``VirtualMemoryResource`` of the receiving process for the device that
    owns the memory; and a buffer sent through ``multiprocessing`` does both.
    A pickled resource names its device and its ``peers`` by UUID, and the
    receiving process rebuilds it for the devices with those UUIDs, whatever
    their ordinals are there; it raises ``RuntimeError`` if one of the devices
    is not visible. Plain ``pickle`` cannot carry the file descriptors; a
    process with its own file descriptor passing sends the descriptor's
    ``fds``, ``sizes``, and ``size`` and rebuilds it with
    ``VirtualMemoryFdBufferDescriptor.from_fds()``. The importing resource
    maps the memory for its device and the devices in its ``peers`` option,
    with its own access options. A descriptor pins the physical memory while
    it exists, in every process that holds one, and nothing else does.
    Fabric descriptors carry one opaque 64-byte handle per allocation and work
    with plain ``pickle``; they pin nothing, so the exporter must keep the
    buffer alive until every importer has imported it. Rebuild handles sent
    through a transport of your own with
    ``VirtualMemoryFabricBufferDescriptor.from_handles()``. Fabric sharing is
    supported on one node; multi-node sharing is untested. It requires a device
    on an NVLink fabric and an accessible IMEX channel
    (``/dev/nvidia-caps-imex-channels/channel*``); construction raises
    ``RuntimeError`` when the device reports no fabric handle support. A device
    can report support while the allocation is refused, because the attribute
    does not check for an NVLink fabric and older drivers do not check for an
    IMEX channel; the allocation then fails with a driver error that says so.
    Fabric-handle sharing was validated on NVIDIA internal hardware and is not
    covered by the project's CI in this release.
    A buffer that contains imported memory (an import, or anything
    :meth:`modify_allocation` derived from one) cannot be exported again;
    forward the descriptor it came from, or copy into a buffer you own.
    """

    cdef:
        readonly object device
        readonly object config
        object __weakref__

    def __init__(self, device_id: Device | int, config: VirtualMemoryResourceOptions | None = None) -> None:
        self.device = Device(device_id)
        self.config = check_or_create_options(
            VirtualMemoryResourceOptions, config, "VirtualMemoryResource options", keep_none=False
        )
        if self.config.location_type in _HOST_LOCATION_TYPES:
            self.device = None
        if self.device is not None and not self.device.properties.virtual_memory_management_supported:
            raise RuntimeError("VirtualMemoryResource requires CUDA VMM API support")
        if (self.config.handle_type == VirtualMemoryHandleType.FABRIC
                and self.device is not None and not self.device.properties.handle_type_fabric_supported):
            raise RuntimeError(
                "fabric handles need a device on an NVLink fabric and an accessible IMEX channel "
                "(/dev/nvidia-caps-imex-channels/channel*); "
                f"device {self.device.device_id} reports no fabric handle support"
            )
        self._check_config(self.config)

    def __reduce__(self) -> tuple[object, ...]:
        # The resource holds no driver object that other processes must share;
        # the receiving process rebuilds an equivalent one from the device and
        # the options. This is what lets a Buffer pickle as (resource, descriptor).
        # Device ordinals are per process, so the owning device and the peers
        # travel by UUID and the receiver maps them to its own devices.
        owner_uuid = self.device.uuid if self.device is not None else None
        peer_uuids = tuple(Device(peer).uuid for peer in self.config.peers)
        return _reconstruct_virtual_memory_resource, (
            type(self), owner_uuid, peer_uuids, replace(self.config, peers=()))

    cdef int _check_config(self, object cfg) except -1:
        """Reject options the driver would reject, before any driver call.

        Shared by ``__init__`` and ``modify_allocation``, so a per-call
        configuration is held to the same rules as the resource's own.
        """
        VirtualMemoryResourceOptions._allocation_type_to_driver(cfg.allocation_type)
        if cfg.location_type != self.config.location_type:
            raise ValueError(
                f"config.location_type {str(cfg.location_type)!r} does not match the resource's "
                f"{str(self.config.location_type)!r}; the location of a buffer cannot change"
            )
        if cfg.numa_id != self.config.numa_id:
            raise ValueError(
                f"config.numa_id {cfg.numa_id!r} does not match the resource's "
                f"{self.config.numa_id!r}; the location of a buffer cannot change"
            )
        if cfg.location_type == VirtualMemoryLocationType.HOST_NUMA_CURRENT:
            raise ValueError(
                'location_type="host_numa_current" is not supported: the driver does not accept it '
                'for physical allocations; use location_type="host_numa" with numa_id'
            )
        if cfg.location_type == VirtualMemoryLocationType.HOST_NUMA:
            if cfg.numa_id is None:
                raise ValueError(
                    'location_type="host_numa" requires numa_id; pass numa_id=<host NUMA node id>, '
                    "e.g. device.properties.host_numa_id"
                )
            if cfg.numa_id < 0:
                raise ValueError(f"numa_id must be >= 0, got {cfg.numa_id}")
        elif cfg.numa_id is not None:
            raise ValueError(
                'numa_id is only valid with location_type="host_numa", '
                f"got location_type={str(cfg.location_type)!r}"
            )
        # The driver rejects an exportable handle type for HOST memory only;
        # the NUMA location types may carry one.
        if cfg.location_type == VirtualMemoryLocationType.HOST and cfg.handle_type is not None:
            raise ValueError(
                'virtual memory with location_type="host" cannot have an exportable handle type; '
                "pass handle_type=None"
            )
        # The handle type is part of the resource's sharing contract, like the
        # location: every chunk of a buffer must be exportable the same way.
        if cfg.handle_type != self.config.handle_type:
            raise ValueError(
                f"config.handle_type {str(cfg.handle_type)!r} does not match the resource's "
                f"{str(self.config.handle_type)!r}; the handle type of a buffer's chunks cannot change"
            )
        if cfg.gpu_direct_rdma and self.device is not None and not self.device.properties.gpu_direct_rdma_supported:
            raise RuntimeError("GPU Direct RDMA is not supported on this device")
        return 0

    cdef int _fill_prop(self, object cfg, cydriver.CUmemAllocationProp* prop) except -1:
        # The location comes from the resource; the rest may come from a
        # per-call configuration.
        cdef int alloc_type = int(VirtualMemoryResourceOptions._allocation_type_to_driver(cfg.allocation_type))
        cdef int loc_type = int(VirtualMemoryResourceOptions._location_type_to_driver(self.config.location_type))
        cdef int handle_type = int(VirtualMemoryResourceOptions._handle_type_to_driver(cfg.handle_type))
        memset(prop, 0, sizeof(cydriver.CUmemAllocationProp))
        prop.type = <cydriver.CUmemAllocationType>alloc_type
        prop.location.type = <cydriver.CUmemLocationType>loc_type
        if self.config.location_type == VirtualMemoryLocationType.HOST_NUMA:
            prop.location.id = self.config.numa_id
        else:
            prop.location.id = self.device.device_id if self.device is not None else -1
        prop.allocFlags.gpuDirectRDMACapable = 1 if cfg.gpu_direct_rdma else 0
        prop.requestedHandleTypes = <cydriver.CUmemAllocationHandleType>handle_type
        prop.win32HandleMetaData = NULL
        return 0

    cdef int _fill_access(
        self, object cfg, const cydriver.CUmemAllocationProp* prop,
        vector[cydriver.CUmemAccessDesc]& descs,
    ) except -1:
        cdef cydriver.CUmemAccessDesc d
        cdef int owner_flags = int(VirtualMemoryResourceOptions._access_to_flags(cfg.self_access))
        cdef int peer_flags = int(VirtualMemoryResourceOptions._access_to_flags(cfg.peer_access))
        if owner_flags:
            memset(&d, 0, sizeof(d))
            d.location.type = prop.location.type
            d.location.id = prop.location.id
            d.flags = <cydriver.CUmemAccess_flags>owner_flags
            descs.push_back(d)
        if peer_flags:
            for peer_dev in cfg.peers:
                memset(&d, 0, sizeof(d))
                d.location.type = cydriver.CU_MEM_LOCATION_TYPE_DEVICE
                d.location.id = int(peer_dev)
                d.flags = <cydriver.CUmemAccess_flags>peer_flags
                descs.push_back(d)
        return 0

    cdef size_t _granularity(self, object cfg, const cydriver.CUmemAllocationProp* prop) except? 0:
        cdef size_t gran = 0
        cdef int flag = int(VirtualMemoryResourceOptions._granularity_to_driver(cfg.granularity))
        with nogil:
            HANDLE_RETURN(cydriver.cuMemGetAllocationGranularity(
                &gran, prop, <cydriver.CUmemAllocationGranularity_flags>flag))
        return gran

    cdef int _record_deallocation_stream(self, const DevicePtrHandle& h_ptr, Stream s) except -1:
        cdef StreamHandle h
        cdef ContextHandle h_ctx
        if s is not None and not Stream_is_default_token(s):
            h = s._h_stream
        elif self.device is None:
            # Host-located memory needs no context to free, and a default-stream
            # token has no context to be assigned: record nothing.
            return 0
        else:
            # Assign the device's primary context to the legacy default-stream
            # token so the free is ordered correctly no matter what is current
            # then, and so allocate() never depends on a current context.
            # get_primary_context keeps its own cache; nothing is cached here.
            h_ctx = get_primary_context(self.device.device_id)
            if not h_ctx:
                _raise_last_error()
            h = create_legacy_stream_for_context(h_ctx)
            if not h:
                _raise_last_error()
        HANDLE_RETURN(set_deallocation_stream(h_ptr, h))
        return 0

    cdef int _copy_deallocation_stream(self, const DevicePtrHandle& dst, const DevicePtrHandle& src) except -1:
        cdef StreamHandle h = deallocation_stream(src)
        if h:
            HANDLE_RETURN(set_deallocation_stream(dst, h))
        return 0

    def allocate(self, size_t size, *, stream: Stream | GraphBuilder | None = None) -> VirtualMemoryBuffer:
        """
        Allocate a buffer of the given size using CUDA virtual memory.

        Parameters
        ----------
        size : int
            The size in bytes of the buffer to allocate. It is rounded up to the
            allocation granularity; the returned buffer reports the rounded size.
        stream : :obj:`~_stream.Stream` | :obj:`~graph.GraphBuilder`, optional
            Keyword-only. The allocation itself is synchronous. A real stream is
            recorded as the buffer's deallocation stream and synchronized when
            the buffer closes; with `None` or a default-stream token the legacy
            default stream of the resource's device is recorded instead. A
            host-located resource records no default stream: its buffers close
            without a synchronization unless a real stream was given.

        Returns
        -------
        VirtualMemoryBuffer
            A buffer that owns its reservation, physical allocation and mapping.

        Raises
        ------
        CUDAError
            If any CUDA driver API call fails during allocation. Nothing is
            left allocated when this method raises.
        OverflowError
            If ``size`` rounded up to the granularity does not fit in ``size_t``.
        """
        cdef Stream s = None
        if stream is not None:
            s = Stream_accept(stream)
        return self._allocate(self.config, size, s)

    cdef Buffer _allocate(self, object cfg, size_t size, Stream s):
        """Allocate ``size`` bytes with ``cfg``; ``s`` is the accepted stream or None."""
        cdef cydriver.CUmemAllocationProp prop
        cdef vector[cydriver.CUmemAccessDesc] descs
        cdef size_t gran, aligned, addr_align
        cdef cydriver.CUdeviceptr hint
        cdef MemAllocationHandle h_alloc
        cdef VaReservationHandle h_res
        cdef VaMappingHandle h_map
        cdef vector[VaMappingHandle] mappings
        cdef VmmRangeHandle rng
        cdef DevicePtrHandle h_ptr

        if size == 0:
            # Nothing to reserve or map: a VMM box over an empty range, so the
            # buffer is a VirtualMemoryBuffer like every other. A real stream is
            # still recorded so that a later grow inherits it; a default-stream
            # token is not, which keeps this path free of driver calls.
            h_ptr = deviceptr_create_vmm(0, create_vmm_range(mappings))
            if s is not None and not Stream_is_default_token(s):
                HANDLE_RETURN(set_deallocation_stream(h_ptr, s._h_stream))
            return Buffer_from_deviceptr_handle(h_ptr, 0, self, None, VirtualMemoryBuffer)

        self._fill_prop(cfg, &prop)
        self._fill_access(cfg, &prop, descs)
        gran = self._granularity(cfg, &prop)
        aligned = _align_up(size, gran)
        addr_align = cfg.addr_align or gran
        hint = cfg.addr_hint or 0

        # Every handle below is a local: if a later step fails, the locals die
        # in reverse order and undo everything created so far.
        with nogil:
            h_alloc = create_mem_allocation_handle(aligned, prop, descs.data(), descs.size())
        if not h_alloc:
            _raise_allocation_error(get_last_error(), prop.requestedHandleTypes)
        with nogil:
            h_res = create_va_reservation_handle(aligned, addr_align, hint)
        if not h_res:
            _raise_last_error()
        with nogil:
            h_map = create_va_mapping_handle(as_cu(h_res), h_alloc, h_res)
        if not h_map:
            _raise_last_error()

        mappings.push_back(h_map)
        rng = create_vmm_range(mappings)
        h_ptr = deviceptr_create_vmm(as_cu(h_res), rng)
        if not h_ptr:
            _raise_last_error()
        self._record_deallocation_stream(h_ptr, s)
        return Buffer_from_deviceptr_handle(h_ptr, aligned, self, None, VirtualMemoryBuffer)

    def modify_allocation(
        self, Buffer buf not None: Buffer, size_t new_size, config: VirtualMemoryResourceOptions | None = None
    ) -> VirtualMemoryBuffer:
        """
        Grow a buffer of this resource to at least ``new_size`` bytes.

        The buffer passed in stays open and usable, and is never returned. The
        returned buffer aliases it: both map the same physical memory, which is
        freed when the last of the two closes. When the driver can extend the
        address range in place, the returned buffer has the same pointer;
        otherwise it has a new one and the existing contents are reachable
        through both. Closing the returned buffer never closes ``buf``. A
        buffer grown from an imported buffer maps imported memory and cannot
        be exported again.

        Concurrent calls on buffers that alias one another are safe.

        Parameters
        ----------
        buf : VirtualMemoryBuffer
            A buffer returned by :meth:`allocate` or by this method.
        new_size : int
            The requested total size in bytes; rounded up to the granularity.
        config : VirtualMemoryResourceOptions, optional
            Configuration for the new physical memory chunk only. Existing
            chunks keep the access they were created with, and the resource's
            own configuration is unchanged. It must name the resource's
            ``location_type``, ``handle_type``, and ``numa_id`` and pass the
            same checks as the constructor.
            When ``buf`` already covers ``new_size`` there is no new chunk, so
            ``config`` has no effect. This method never changes the access of
            memory that is already mapped.

        Returns
        -------
        VirtualMemoryBuffer
            A new buffer of at least ``new_size`` and at least ``buf.size``
            bytes. When ``buf`` already covers the request, the result is a
            full alias of it and no driver call is made.

        Raises
        ------
        TypeError
            If ``buf`` did not come from this resource.
        ValueError
            If ``config`` names a different location type, handle type, or
            ``numa_id`` than the resource, or the constructor would reject it.
        RuntimeError
            If ``buf`` is closed, or ``config`` requests GPUDirect RDMA on a
            device without support.
        OverflowError
            If ``new_size`` rounded up to the granularity does not fit in
            ``size_t``.
        CUDAError
            If a driver call fails. ``buf`` is untouched when this method raises.
        """
        cdef Buffer b
        cdef DevicePtrHandle h_in
        cdef size_t in_size
        cdef VmmRangeHandle rng, rng_new
        cdef object cfg
        cdef cydriver.CUmemAllocationProp prop
        cdef vector[cydriver.CUmemAccessDesc] descs
        cdef vector[VaMappingHandle] mappings
        cdef size_t gran, req, total, add, addr_align, offset, i
        cdef cydriver.CUdeviceptr base, base_new
        cdef MemAllocationHandle h_alloc, a
        cdef VaReservationHandle h_res, h_res_new
        cdef VaMappingHandle h_map, m2
        cdef DevicePtrHandle h_ptr_new
        cdef object new_buf

        # Every VirtualMemoryBuffer handle comes from deviceptr_create_vmm, so
        # the class check is what makes vmm_range() below valid.
        if not isinstance(buf, VirtualMemoryBuffer):
            raise TypeError(f"buf must be a VirtualMemoryBuffer, got {type(buf).__name__}")
        b = <Buffer>buf
        Buffer_check_open(b)
        # Read the input's handle and size once. The handle copy keeps the
        # input's box alive for the rest of the call, so a close from another
        # thread (unsupported; see concurrency.rst) defers the release instead
        # of emptying what this call reads.
        h_in = b._h_ptr
        in_size = b._size
        if b.memory_resource is not self:
            raise TypeError("buf was not allocated by this VirtualMemoryResource")
        cfg = self.config if config is None else check_or_create_options(
            VirtualMemoryResourceOptions, config, "VirtualMemoryResource options", keep_none=False
        )
        self._check_config(cfg)
        if in_size == 0:
            # An empty buffer maps nothing; the request is a fresh allocation
            # that inherits the stream the empty buffer recorded, if any.
            new_buf = self._allocate(cfg, new_size, None)
            self._copy_deallocation_stream((<Buffer>new_buf)._h_ptr, h_in)
            return new_buf
        rng = vmm_range(h_in)

        self._fill_prop(cfg, &prop)
        self._fill_access(cfg, &prop, descs)
        gran = self._granularity(cfg, &prop)
        req = _align_up(new_size, gran)
        total = vmm_range_total(rng)
        base = as_cu(h_in)

        if req <= total:
            # The range already maps the request: a new buffer over the same
            # range, at least as large as the input, with no driver call. The
            # result is a distinct object, so closing it never closes ``buf``.
            h_ptr_new = deviceptr_create_vmm(base, rng)
            if not h_ptr_new:
                _raise_last_error()
            self._copy_deallocation_stream(h_ptr_new, h_in)
            return Buffer_from_deviceptr_handle(
                h_ptr_new, req if req > in_size else in_size, self, None, VirtualMemoryBuffer)

        # The new chunk is a whole number of granules; the result covers it.
        add = _align_up(req - total, gran)
        req = total + add
        # The result's range is built from a copy of the input's mappings; the
        # input's range is immutable and never changes.
        mappings = vmm_range_mappings(rng)

        # Grow in place: reserve the range right after the current one. The
        # driver raises alignment 0 to its default, so the hint is well formed.
        with nogil:
            h_res = create_va_reservation_handle(add, 0, base + total)
        if not h_res:
            get_last_error()  # the probe may fail; that is not an error here
        elif as_cu(h_res) != base + total:
            h_res.reset()  # granted elsewhere: free it and move instead
        else:
            with nogil:
                h_alloc = create_mem_allocation_handle(add, prop, descs.data(), descs.size())
            if not h_alloc:
                _raise_allocation_error(get_last_error(), prop.requestedHandleTypes)
            with nogil:
                h_map = create_va_mapping_handle(base + total, h_alloc, h_res)
            if not h_map:
                _raise_last_error()
            mappings.push_back(h_map)
            rng_new = create_vmm_range(mappings)
            h_ptr_new = deviceptr_create_vmm(base, rng_new)
            if not h_ptr_new:
                _raise_last_error()
            self._copy_deallocation_stream(h_ptr_new, h_in)
            return Buffer_from_deviceptr_handle(h_ptr_new, req, self, None, VirtualMemoryBuffer)

        # Move: a new range that maps every existing allocation, then the new one.
        # The allocations are shared with the input buffer's range.
        addr_align = cfg.addr_align or gran
        with nogil:
            h_res_new = create_va_reservation_handle(req, addr_align, 0)
        if not h_res_new:
            _raise_last_error()
        base_new = as_cu(h_res_new)
        offset = 0
        for i in range(mappings.size()):
            a = va_mapping_allocation(mappings[i])
            with nogil:
                m2 = create_va_mapping_handle(base_new + offset, a, h_res_new)
            if not m2:
                _raise_last_error()
            offset += mem_allocation_size(a)
            mappings[i] = m2  # the input's range still holds the old mapping
        with nogil:
            h_alloc = create_mem_allocation_handle(add, prop, descs.data(), descs.size())
        if not h_alloc:
            _raise_allocation_error(get_last_error(), prop.requestedHandleTypes)
        with nogil:
            m2 = create_va_mapping_handle(base_new + offset, h_alloc, h_res_new)
        if not m2:
            _raise_last_error()
        mappings.push_back(m2)
        rng_new = create_vmm_range(mappings)
        h_ptr_new = deviceptr_create_vmm(base_new, rng_new)
        if not h_ptr_new:
            _raise_last_error()
        self._copy_deallocation_stream(h_ptr_new, h_in)
        return Buffer_from_deviceptr_handle(h_ptr_new, req, self, None, VirtualMemoryBuffer)

    def deallocate(self, ptr: DevicePointerType, size: int, *, stream: Stream | GraphBuilder | None = None) -> None:
        """
        Unmap and free one address range that was reserved and mapped outside this resource.

        Buffers returned by :meth:`allocate` and :meth:`modify_allocation` free
        themselves when they close and never call this method. It exists for
        raw pointers wrapped with :meth:`Buffer.from_handle` with ``mr`` set to
        this resource: the range must be exactly one reservation, and the caller
        must already have released its own ``cuMemCreate`` handle, so the
        physical memory is freed by the unmap.

        Parameters
        ----------
        ptr : DevicePointerType
            The start of the reservation.
        size : int
            The size of the reservation in bytes.
        stream : :obj:`~_stream.Stream` | :obj:`~graph.GraphBuilder`, optional
            Keyword-only. If given, ``stream.sync()`` is called before the
            range is unmapped, except for a default-stream token on a
            host-located resource, which has no context to synchronize in.
        """
        cdef cydriver.CUdeviceptr devptr = 0 if ptr is None else <cydriver.CUdeviceptr>int(ptr)
        cdef size_t nbytes = size
        cdef Stream s
        if stream is not None:
            s = Stream_accept(stream)
            # A host-located resource records no stream, so Buffer teardown
            # passes a default-stream token with no assigned context to
            # synchronize in. There is nothing queued on it to wait for.
            if self.device is not None or not Stream_is_default_token(s):
                s.sync()
        if devptr == 0 or nbytes == 0:
            return
        with nogil:
            HANDLE_RETURN(cydriver.cuMemUnmap(devptr, nbytes))
            HANDLE_RETURN(cydriver.cuMemAddressFree(devptr, nbytes))

    @property
    def is_device_accessible(self) -> bool:
        """
        Indicates whether the allocated memory is accessible from the device.
        """
        return self.config.location_type == "device"

    @property
    def is_host_accessible(self) -> bool:
        """
        Indicates whether the allocated memory is accessible from the host.
        """
        return self.config.location_type in _HOST_LOCATION_TYPES

    @property
    def is_ipc_enabled(self) -> bool:
        """Whether buffers of this resource can be shared with other processes.

        True when ``config.handle_type`` is ``"posix_fd"`` or ``"fabric"`` on
        Linux and the memory lives on a device; ``handle_type`` is the only switch, there is
        no separate option. With ``handle_type=None`` the allocations cannot
        be exported, and Win32 KMT handles are not transported by cuda.core.
        This is a configuration query and makes no driver call. Host-located
        virtual memory (``location_type`` ``"host"``, ``"host_numa"``, or
        ``"host_numa_current"``) is not shared yet.
        """
        return (
            self.config.handle_type in _IPC_HANDLE_TYPES
            and self.config.location_type not in _HOST_LOCATION_TYPES
        )

    def _import_ipc_buffer(self, _VirtualMemoryDescriptor desc not None, stream) -> VirtualMemoryBuffer:
        """Import a buffer that another process exported; see :meth:`Buffer.from_ipc_descriptor`.

        Every exported allocation is imported with this resource's handle
        type and checked to live on this resource's device. The allocations
        are then mapped in order into
        one new address reservation with the access descriptors this
        resource's options produce for its device and peers, and the
        deallocation stream is recorded as :meth:`allocate` does. The
        returned buffer owns the imported handles like a buffer from
        :meth:`allocate` owns created ones, reports ``is_mapped``, and cannot
        be exported again.
        """
        cdef Stream s = None
        cdef object cfg = self.config
        cdef cydriver.CUmemAllocationProp prop
        cdef cydriver.CUmemAllocationProp imported_prop
        cdef vector[cydriver.CUmemAccessDesc] descs
        cdef vector[MemAllocationHandle] allocs
        cdef vector[VaMappingHandle] mappings
        cdef MemAllocationHandle h_alloc
        cdef VaReservationHandle h_res
        cdef VaMappingHandle h_map
        cdef VmmRangeHandle rng
        cdef DevicePtrHandle h_ptr
        cdef Buffer buf
        cdef size_t gran, gran_min = 0, addr_align, chunk, total = 0, offset = 0
        cdef Py_ssize_t n, i
        cdef cydriver.CUdeviceptr hint
        cdef int handle_type
        cdef cydriver.CUmemFabricHandle fh
        cdef void* os_handle

        if not self.is_ipc_enabled:
            raise RuntimeError("Memory resource is not IPC-enabled")
        handle_type = int(VirtualMemoryResourceOptions._handle_type_to_driver(cfg.handle_type))
        if desc.driver_handle_type() != handle_type:
            raise ValueError(
                "the descriptor's handle type does not match this resource's "
                f"handle_type={str(cfg.handle_type)!r}; import it with a resource configured like the exporter's"
            )
        n = len(desc._chunk_sizes)
        if n != len(desc.handles):
            raise ValueError("malformed VirtualMemoryResource buffer descriptor")
        if stream is not None:
            s = Stream_accept(stream)
        if n == 0:
            if desc._size != 0:
                raise ValueError(
                    f"malformed VirtualMemoryResource buffer descriptor: a size of {desc._size} bytes with no "
                    "exported allocations"
                )
            # An exported empty buffer: an empty range, as allocate(0) returns.
            h_ptr = deviceptr_create_vmm(0, create_vmm_range(mappings))
            if s is not None and not Stream_is_default_token(s):
                HANDLE_RETURN(set_deallocation_stream(h_ptr, s._h_stream))
            buf = Buffer_from_deviceptr_handle(h_ptr, 0, self, None, VirtualMemoryBuffer)
            buf._ipc_data = IPCDataForBuffer(None, True)
            return buf

        self._fill_prop(cfg, &prop)
        self._fill_access(cfg, &prop, descs)
        gran = self._granularity(cfg, &prop)
        # cuMemMap requires the minimum granularity, whatever this resource's
        # granularity option says; the exporter may have used either.
        with nogil:
            HANDLE_RETURN(cydriver.cuMemGetAllocationGranularity(
                &gran_min, &prop, cydriver.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
        for chunk_obj in desc._chunk_sizes:
            chunk = chunk_obj
            if chunk == 0 or chunk % gran_min != 0:
                raise ValueError(
                    f"descriptor chunk size {chunk} is not a positive multiple of the {gran_min}-byte minimum "
                    "granularity"
                )
            if chunk > <size_t>-1 - total:
                raise OverflowError("the descriptor's chunk sizes do not fit in size_t")
            total += chunk
        if desc._size > total:
            raise ValueError(f"descriptor size ({desc._size}) exceeds the exported allocations ({total} bytes)")
        addr_align = cfg.addr_align or gran
        hint = cfg.addr_hint or 0

        # Every handle below is a local: if a later step fails, the locals die
        # in reverse order and release everything imported so far.
        #
        # The driver copies each shared allocation into a handle of its own
        # during cuMemImportFromShareableHandle and keeps no reference to the
        # file descriptor afterwards: the shareable handle and the allocation
        # handle are independent references to the memory, and the CUDA
        # samples and PyTorch close the descriptor right after the import. The
        # buffer therefore does not keep the descriptor; its file descriptors
        # live only as long as the caller holds the descriptor object.
        for i in range(n):
            chunk = desc._chunk_sizes[i]
            os_handle = desc.handle_ptr(i, &fh)
            with nogil:
                h_alloc = import_mem_allocation_handle(
                    os_handle, <cydriver.CUmemAllocationHandleType>handle_type, chunk, descs.data(), descs.size())
            if not h_alloc:
                if handle_type == <int>cydriver.CU_MEM_HANDLE_TYPE_FABRIC:
                    note = (
                        f"while importing chunk {i + 1} of {n} of a fabric buffer descriptor; the handle may be "
                        "stale (the exporting buffer was closed), forged, or exported on a different IMEX channel"
                    )
                else:
                    note = (
                        f"while importing chunk {i + 1} of {n} of a VirtualMemoryResource buffer descriptor; either "
                        "the shared handle does not refer to a CUDA allocation exported with "
                        f"handle_type={str(cfg.handle_type)!r}, or the device that owns the memory is not usable in "
                        "this process (for example, CUDA_VISIBLE_DEVICES hides it)"
                    )
                _raise_last_error_noting(note)
            # The exporter chose where the memory lives. This resource must map
            # memory of that kind on that device, or its access descriptors
            # would describe the wrong location.
            with nogil:
                HANDLE_RETURN(cydriver.cuMemGetAllocationPropertiesFromHandle(&imported_prop, as_cu(h_alloc)))
            if imported_prop.location.type != prop.location.type or (
                prop.location.type == cydriver.CU_MEM_LOCATION_TYPE_DEVICE
                and imported_prop.location.id != prop.location.id
            ):
                owner_detail = ""
                owner_uuid = getattr(desc, "owner_uuid", None)
                if owner_uuid is not None:
                    try:
                        owner = _device_from_uuid(owner_uuid)
                    except RuntimeError:
                        owner_detail = (
                            f"memory belongs to the device with UUID {owner_uuid}, "
                            "which is not visible in this process; "
                        )
                    else:
                        owner_detail = (
                            f"memory belongs to the device with UUID {owner_uuid}, "
                            f"which is device {owner.device_id} in this process; "
                        )
                raise ValueError(
                    f"{owner_detail}chunk {i + 1} of the descriptor is memory on {_describe_location(imported_prop.location)}, "
                    f"but this resource maps memory on {_describe_location(prop.location)}; import the descriptor "
                    "with a VirtualMemoryResource for the device that owns the memory, and name other devices "
                    "in its peers option"
                )
            allocs.push_back(h_alloc)
        with nogil:
            h_res = create_va_reservation_handle(total, addr_align, hint)
        if not h_res:
            _raise_last_error()
        for i in range(n):
            chunk = mem_allocation_size(allocs[<size_t>i])
            with nogil:
                h_map = create_va_mapping_handle(as_cu(h_res) + offset, allocs[<size_t>i], h_res)
            if not h_map:
                _raise_last_error_noting(
                    f"while mapping chunk {i + 1} of {n} ({chunk} bytes) of a VirtualMemoryResource buffer "
                    "descriptor; a chunk size that does not match the exported allocation fails here, and the "
                    "sizes come from the exporting peer"
                )
            mappings.push_back(h_map)
            offset += chunk
        rng = create_vmm_range(mappings)
        h_ptr = deviceptr_create_vmm(as_cu(h_res), rng)
        if not h_ptr:
            _raise_last_error()
        self._record_deallocation_stream(h_ptr, s)
        buf = Buffer_from_deviceptr_handle(h_ptr, desc._size, self, None, VirtualMemoryBuffer)
        buf._ipc_data = IPCDataForBuffer(None, True)
        return buf

    @property
    def device_id(self) -> int:
        """
        Get the device ID associated with this memory resource.

        Returns:
            int: CUDA device ID. -1 if the memory resource allocates host memory
        """
        return self.device.device_id if self.device is not None else -1

    def __repr__(self) -> str:
        """
        Return a string representation of the VirtualMemoryResource.

        Returns:
            str: A string describing the object
        """
        return f"<VirtualMemoryResource device={self.device}>"


def _reconstruct_virtual_memory_resource(
    cls: type, owner_uuid: str | None, peer_uuids: tuple[str, ...], config: VirtualMemoryResourceOptions
) -> VirtualMemoryResource:
    """Rebuild a pickled resource with the receiving process's device ordinals."""
    device = _device_from_uuid(owner_uuid) if owner_uuid is not None else 0
    peers = tuple(_device_from_uuid(peer_uuid).device_id for peer_uuid in peer_uuids)
    return cls(device, replace(config, peers=peers))


cdef _VirtualMemoryDescriptor _export_ipc_descriptor(Buffer buf):
    """Export the allocations that back ``buf`` as shareable handles, in address order.

    Only the allocations that cover ``buf.size`` are exported; a buffer's size
    is a prefix of its range. Each file descriptor is owned by an
    :class:`IPCAllocationHandle` in the new descriptor and closed with it;
    nothing is cached on the buffer. A buffer that contains memory imported
    from another process is refused before any driver call: the driver
    exports only allocations this process created with the handle type, and
    every allocation carries its provenance (``mem_allocation_is_imported``)
    into every range that maps it.
    """
    cdef VirtualMemoryResource mr = <VirtualMemoryResource>buf._memory_resource
    cdef vector[VaMappingHandle] mappings
    cdef vector[MemAllocationHandle] allocs
    cdef MemAllocationHandle h_alloc
    cdef cydriver.CUresult status
    cdef size_t i, n, chunk, offset = 0
    cdef int handle_type
    cdef int fd = -1
    cdef cydriver.CUmemFabricHandle fh
    cdef list sizes = []
    cdef list handles = []

    if not mr.is_ipc_enabled:
        raise RuntimeError("Memory resource is not IPC-enabled")
    handle_type = int(VirtualMemoryResourceOptions._handle_type_to_driver(mr.config.handle_type))
    mappings = vmm_range_mappings(vmm_range(buf._h_ptr))
    for i in range(mappings.size()):
        if offset >= buf._size:
            break
        h_alloc = va_mapping_allocation(mappings[i])
        allocs.push_back(h_alloc)
        offset += mem_allocation_size(h_alloc)
    n = allocs.size()
    for i in range(n):
        if mem_allocation_is_imported(allocs[i]):
            raise RuntimeError(
                f"this buffer contains memory imported from another process (allocation {i + 1} of {n}); imported "
                "memory cannot be exported again. Forward the descriptor it was imported from, or copy the data "
                "into a buffer this process allocated."
            )
    for i in range(n):
        h_alloc = allocs[i]
        chunk = mem_allocation_size(h_alloc)
        if handle_type == <int>cydriver.CU_MEM_HANDLE_TYPE_FABRIC:
            # The driver fills its fields of the 64 bytes and leaves the padding; zero it first so that two
            # exports of one allocation carry the same bytes and no stack bytes travel in a descriptor.
            memset(&fh, 0, sizeof(fh))
            with nogil:
                HANDLE_RETURN(cydriver.cuMemExportToShareableHandle(
                    <void*>&fh, as_cu(h_alloc), <cydriver.CUmemAllocationHandleType>handle_type, 0))
            handles.append(cpython.PyBytes_FromStringAndSize(<char*>fh.data, sizeof(fh.data)))
            sizes.append(chunk)
            continue
        with nogil:
            status = cydriver.cuMemExportToShareableHandle(
                <void*>&fd, as_cu(h_alloc), <cydriver.CUmemAllocationHandleType>handle_type, 0)
        _check_noting(
            status,
            f"while exporting allocation {i + 1} of {n} of a VirtualMemoryResource buffer; each exported "
            "allocation takes one file descriptor, so a process near its file descriptor limit fails here",
        )
        try:
            handle = IPCAllocationHandle._init(fd, None)
        except:  # noqa: E722  rollback-then-raise: the fd is not owned yet
            # nvbug 6977893: an Orin driver can return a negative fd despite success.
            if fd >= 0:
                os.close(fd)
            raise
        # The handle owns the fd now; if append fails, the handle closes it once.
        handles.append(handle)
        sizes.append(chunk)
    if handle_type == <int>cydriver.CU_MEM_HANDLE_TYPE_FABRIC:
        return VirtualMemoryFabricBufferDescriptor._from_exports(
            tuple(sizes), tuple(handles), buf._size, mr.device.uuid)
    return VirtualMemoryFdBufferDescriptor._from_exports(tuple(sizes), tuple(handles), buf._size)
