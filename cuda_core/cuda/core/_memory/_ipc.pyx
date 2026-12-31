# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

cimport cpython

from libc.stddef cimport size_t
from libc.stdint cimport uintptr_t
from libc.string cimport memcpy
from cuda.bindings cimport cydriver
from cuda.core._memory._buffer cimport Buffer, Buffer_check_open, Buffer_from_deviceptr_handle
from cuda.core._memory._memory_pool cimport (
    _MemPool,
    MP_acquire,
    MP_acquire_ipc,
    MP_check_open,
    MP_get_location,  # no-cython-lint
    MP_location_query_available,  # no-cython-lint
    MP_require_open_ipc_data,
)
from cuda.core._stream cimport Stream, Stream_accept
from cuda.core._rt cimport (
    DevicePtrHandle,
    MemoryPoolHandle,
    create_fd_handle,
    create_mempool_handle_ipc,
    deviceptr_import_ipc,
    get_last_error,
    as_cu,
    as_py,
)

from cuda.core._utils.cuda_utils cimport HANDLE_RETURN
from cuda.core._utils.cuda_utils import check_multiprocessing_start_method

import multiprocessing
import operator
import os
import platform
import threading
import uuid
import weakref
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from cuda.core.typing import VirtualMemoryHandleType

__all__ = []


# Maps uuid.UUID.bytes to a weakref.KeyedRef of the registered resource. The key
# is bytes so that the dict hashes and compares it in C, without running Python.
cdef dict registry = {}
# Guards every access to the registry, reads included. Without the GIL a read
# needs it for two reasons. Cython reads a typed dict through a borrowed
# reference, which a concurrent removal can free before the read takes its own
# reference. And a registration inserts the entry and then sets the handle's
# UUID, so a reader must not run between the two.
#
# No Python code may run while it is held: a collection can start in Python
# code, and its callbacks and finalizers can register or drop resources on this
# thread. That includes hashing or comparing a uuid.UUID, calling a
# WeakValueDictionary method, raising, and dropping the last reference to a
# resource. Anything that can run Python goes before the lock, and errors are
# raised after it is released. One exception remains: if the insertion fails
# (for example with MemoryError), building the traceback allocates objects,
# which on Python 3.11 can start a collection under the lock.
cdef object _registry_lock = threading.RLock()


def _registry_remove(ref):
    # Runs wherever the last reference to a registered resource is dropped. The
    # registry lock is a leaf lock, so taking it here cannot deadlock.
    key = ref.key
    with _registry_lock:
        # A newer entry may have replaced this one.
        if registry.get(key) is ref:
            del registry[key]


cdef bytes _registry_key(key):
    if not isinstance(key, uuid.UUID):
        raise TypeError(f"the key of a memory resource must be a uuid.UUID, got {type(key).__name__}")
    return key.bytes


cdef inline _MemPool _registry_lookup_locked(bytes key):
    """Return the live resource, or None. The caller must hold _registry_lock."""
    ref = registry.get(key)
    return None if ref is None else ref()


cdef inline _MemPool _registry_lookup(bytes key):
    with _registry_lock:
        return _registry_lookup_locked(key)


cdef cydriver.CUmemAllocationHandleType IPC_HANDLE_TYPE =                       \
    cydriver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR \
    if platform.system() == "Linux" else                                        \
    cydriver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE

cdef is_supported():
    return IPC_HANDLE_TYPE != cydriver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE


cdef class IPCDataForBuffer:
    """Data members related to sharing memory buffers via IPC."""
    def __cinit__(self, IPCBufferDescriptor ipc_descriptor, bint is_mapped) -> None:
        self._ipc_descriptor = ipc_descriptor
        self._is_mapped = is_mapped

    @property
    def ipc_descriptor(self) -> IPCBufferDescriptor:
        return self._ipc_descriptor

    @property
    def is_mapped(self) -> bool:
        return self._is_mapped


cdef class IPCDataForMR:
    """Data members related to sharing memory resources via IPC."""
    def __cinit__(self, IPCAllocationHandle alloc_handle, bint is_mapped) -> None:
        self._alloc_handle = alloc_handle
        self._is_mapped = is_mapped

    @property
    def alloc_handle(self) -> IPCAllocationHandle:
        return self._alloc_handle

    @property
    def is_mapped(self) -> bool:
        return self._is_mapped

    @property
    def uuid(self) -> uuid.UUID | None:
        return getattr(self._alloc_handle, 'uuid', None)


cdef class IPCBufferDescriptor:
    """Serializable object describing a buffer that can be shared between processes.

    Note
    ----
    A descriptor comes from the exporting process, over a channel that the
    application controls. ``cuda.core`` treats its payload and ``size``
    fields as trusted input: obtain descriptors only from processes you
    trust, and import them only through :meth:`Buffer.from_ipc_descriptor`.
    The size and consistency checks that ``cuda.core`` and the driver make
    during the import catch mistakes. They cannot make a descriptor from an
    untrusted process safe to import.
    """

    def __init__(self, *arg, **kwargs) -> None:
        raise RuntimeError("IPCBufferDescriptor objects cannot be instantiated directly. Please use MemoryResource APIs.")

    @staticmethod
    def _init(reserved: bytes, size: int) -> IPCBufferDescriptor:
        cdef IPCBufferDescriptor self = IPCBufferDescriptor.__new__(IPCBufferDescriptor)
        self._payload = reserved
        self._size = size
        return self

    def __reduce__(self) -> tuple[object, ...]:
        return IPCBufferDescriptor._init, (self._payload, self._size)

    @property
    def size(self) -> int:
        return self._size

    cdef const void* payload_ptr(self) noexcept:
        """Return the payload as a const void* for C API calls."""
        return <const void*><const char*>(self._payload)


cdef inline int IPCAllocationHandle_check_open(IPCAllocationHandle self) except -1:
    if self._h_fd.get() == NULL:
        raise RuntimeError("IPCAllocationHandle has been closed")
    return 0


cdef class IPCAllocationHandle:
    """Shareable OS handle to an IPC-enabled memory pool or to a physical allocation
    of a :class:`VirtualMemoryResource` buffer."""

    def __init__(self, *arg, **kwargs) -> None:
        raise RuntimeError("IPCAllocationHandle objects cannot be instantiated directly. Please use MemoryResource APIs.")

    @classmethod
    def _init(cls, handle: int, uuid: uuid.UUID | None) -> IPCAllocationHandle:  # no-cython-lint
        cdef IPCAllocationHandle self = IPCAllocationHandle.__new__(cls)
        if handle < 0:
            raise ValueError(f"Invalid allocation handle (fd) {handle}: must be non-negative")
        self._h_fd = create_fd_handle(handle)
        self._uuid = uuid
        return self

    cpdef close(self):
        """Close the handle."""
        self._h_fd.reset()

    @property
    def is_closed(self) -> bool:
        """Whether this allocation handle has been closed."""
        return self._h_fd.get() == NULL

    def __int__(self) -> int:
        if self._h_fd.get() == NULL:
            raise ValueError(
                f"Cannot convert IPCAllocationHandle to int: the handle (id={id(self)}) is closed."
            )
        return as_py(self._h_fd)

    @property
    def handle(self) -> int:
        return as_py(self._h_fd)

    @property
    def uuid(self) -> uuid.UUID:
        return self._uuid


def _reduce_allocation_handle(IPCAllocationHandle alloc_handle not None: IPCAllocationHandle) -> tuple[object, ...]:
    IPCAllocationHandle_check_open(alloc_handle)
    check_multiprocessing_start_method()
    df = multiprocessing.reduction.DupFd(alloc_handle.handle)
    return _reconstruct_allocation_handle, (type(alloc_handle), df, alloc_handle.uuid)


def _reconstruct_allocation_handle(cls: type, df: object, uuid: uuid.UUID | None) -> IPCAllocationHandle:  # no-cython-lint
    return cls._init(df.detach(), uuid)


multiprocessing.reduction.register(IPCAllocationHandle, _reduce_allocation_handle)


cdef class _VirtualMemoryDescriptor(IPCBufferDescriptor):
    """Common allocation layout and driver-handle interface for VMM descriptors."""

    @property
    def handle_type(self) -> VirtualMemoryHandleType:
        """The export handle type; the importing resource must use the same type."""
        from cuda.core._memory._virtual_memory_resource import VirtualMemoryResourceOptions

        handle_type = self.driver_handle_type()
        for spec, value in VirtualMemoryResourceOptions._handle_types.items():
            if spec is not None and int(value) == handle_type:
                return spec
        raise ValueError(f"the descriptor carries an unknown handle type ({handle_type})")

    @property
    def sizes(self) -> tuple[int, ...]:
        """Size of each physical allocation, in address order; the sum is at least ``size``."""
        return self._chunk_sizes

    cdef int driver_handle_type(self) except -1:
        raise NotImplementedError("a concrete VMM descriptor is required")

    cdef void* handle_ptr(self, Py_ssize_t i, cydriver.CUmemFabricHandle* scratch) except? NULL:
        raise NotImplementedError("a concrete VMM descriptor is required")


cdef class VirtualMemoryFdBufferDescriptor(_VirtualMemoryDescriptor):
    """Serializable object describing a :class:`VirtualMemoryBuffer` that can be shared between processes.

    The descriptor holds one exported POSIX file descriptor per physical
    allocation that backs the buffer, in address order (``handles``, each an
    :class:`IPCAllocationHandle` that the descriptor owns and closes when it
    is released), with each allocation's size (``sizes``) and the buffer's
    size (``size``, which may be smaller than their sum). ``handle_type`` is
    ``"posix_fd"``; the rules below describe file descriptors.

    A descriptor pins the physical memory while it exists, in every process
    that holds one, and nothing else does: the exporting buffer keeps no
    descriptor, and an imported buffer does not keep the one it came from. A
    descriptor parked in a ``multiprocessing`` ``Queue`` or sent to a ``Pool``
    pins the memory in the sender until the receiver has unpickled it; a
    buffer passed as a ``Process`` argument pins it until the ``Process``
    object is released, because the child receives the file descriptors when
    it is spawned.

    Two transports exist. ``multiprocessing`` (a ``Queue``, a ``Pipe``,
    ``Process`` arguments, or a ``Pool``) pickles the descriptor, or a buffer,
    and duplicates the file descriptors into the receiving process; plain
    ``pickle`` cannot carry them and raises. A process with its own file
    descriptor passing sends ``fds``, ``sizes``, and ``size`` itself, and the
    receiver rebuilds the descriptor with :meth:`from_fds`.

    Note
    ----
    The sizes come from the exporting process, over a channel that the
    application controls. ``cuda.core`` treats them as trusted input: obtain
    descriptors only from processes you trust, and import them only through
    :meth:`Buffer.from_ipc_descriptor`, which checks what it can and fails
    instead of mapping a size the driver rejects. These checks catch
    mistakes. They cannot make a descriptor from an untrusted process safe to
    import.
    """

    @staticmethod
    def _from_exports(
        chunk_sizes: tuple[int, ...], handles: tuple, size: int
    ) -> VirtualMemoryFdBufferDescriptor:
        cdef VirtualMemoryFdBufferDescriptor self = VirtualMemoryFdBufferDescriptor.__new__(
            VirtualMemoryFdBufferDescriptor)
        self._payload = b""
        self._size = size
        self._chunk_sizes = tuple(chunk_sizes)
        self._handles = tuple(handles)
        return self

    @classmethod
    def from_fds(
        cls,
        fds: Iterable[int | IPCAllocationHandle],
        sizes: Iterable[int],
        *,
        size: int | None = None,
    ) -> VirtualMemoryFdBufferDescriptor:
        """Build a descriptor from POSIX file descriptors received outside ``multiprocessing``.

        The exporter sends ``fds``, ``sizes``, and ``size`` of its descriptor
        through a transport of its own (a Unix socket with ``SCM_RIGHTS``, for
        example); the receiver rebuilds the descriptor here and imports it
        with :meth:`Buffer.from_ipc_descriptor`. The result's ``handle_type``
        is ``"posix_fd"``, the only handle type a file descriptor can carry.

        Parameters
        ----------
        fds : Iterable[int | IPCAllocationHandle]
            One handle per physical allocation, in address order, as the
            exporter's ``fds`` listed them. An ``int`` is duplicated: the
            caller keeps ownership of the original and closes it. An
            :class:`IPCAllocationHandle` is shared and closes with its last
            holder.
        sizes : Iterable[int]
            The exporter's ``sizes``, one per handle.
        size : int, optional
            The exporter's ``size``, at most the sum of ``sizes``; the sum by
            default.

        Raises
        ------
        ValueError
            If the counts differ, a size is not positive, or ``size`` exceeds
            the sum of ``sizes``.
        RuntimeError
            If an :class:`IPCAllocationHandle` is closed.
        OSError
            If an ``int`` is not an open file descriptor.
        """
        cdef tuple sizes_t = tuple(operator.index(n) for n in sizes)
        cdef list given = list(fds)
        if len(given) != len(sizes_t):
            raise ValueError(f"{len(given)} handles for {len(sizes_t)} sizes; one size per handle is required")
        for n in sizes_t:
            if n <= 0:
                raise ValueError(f"allocation sizes must be positive, got {n}")
        total = sum(sizes_t)
        size = total if size is None else operator.index(size)
        if size < 0 or size > total:
            raise ValueError(f"size {size} is outside 0..{total}, the sum of the allocation sizes")
        cdef list handles = []
        cdef int dup
        for item in given:
            if isinstance(item, IPCAllocationHandle):
                IPCAllocationHandle_check_open(<IPCAllocationHandle>item)
                handles.append(item)
                continue
            dup = os.dup(operator.index(item))
            try:
                handle = IPCAllocationHandle._init(dup, None)
            except:  # noqa: E722  rollback-then-raise: the duplicate is not owned yet
                os.close(dup)
                raise
            # The handle owns the duplicate now; if append fails, the handle closes it once.
            handles.append(handle)
        return VirtualMemoryFdBufferDescriptor._from_exports(sizes_t, tuple(handles), size)

    cdef int driver_handle_type(self) except -1:
        return <int>cydriver.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    cdef void* handle_ptr(self, Py_ssize_t i, cydriver.CUmemFabricHandle* scratch) except? NULL:
        # fd zero is valid, so NULL is a valid result unless an exception is set.
        cdef int fd = int(self._handles[i])
        return <void*><uintptr_t>fd

    @property
    def handles(self) -> tuple[IPCAllocationHandle, ...]:
        """The exported handles, one :class:`IPCAllocationHandle` per allocation, in address order.

        The descriptor owns them and closes them when it is released.
        """
        return self._handles

    @property
    def fds(self) -> tuple[int, ...]:
        """The exported file descriptors as integers, for a transport of your own.

        They belong to this descriptor: send or duplicate them while it is
        alive, because each one is closed when the descriptor is released.
        Keep the descriptor in a variable while you use them; the numbers
        from ``buf.ipc_descriptor.fds`` alone may already be closed.
        """
        return tuple(int(handle) for handle in self._handles)

    def __reduce__(self) -> tuple[object, ...]:
        # multiprocessing duplicates the IPCAllocationHandle fds into the receiver; plain pickle raises.
        return VirtualMemoryFdBufferDescriptor._from_exports, (
            self._chunk_sizes, self._handles, self._size)


cdef class VirtualMemoryFabricBufferDescriptor(_VirtualMemoryDescriptor):
    """Plain-data descriptor of a :class:`VirtualMemoryBuffer` exported with fabric handles.

    Each physical allocation contributes one opaque 64-byte handle, in address
    order. Plain ``pickle``, ``multiprocessing``, or a transport of your own
    can carry these bytes. Use :meth:`from_handles` to rebuild a descriptor
    received outside cuda.core, then :meth:`Buffer.from_ipc_descriptor` to
    import it. ``handle_type`` is always ``"fabric"``.

    Nothing is pinned: unlike a file descriptor, a fabric descriptor parked
    in a queue does not retain the memory. The exporter must keep the buffer
    alive until every importer has imported it. After import, the imported
    allocation holds its own driver references and is independent of the
    exporter. Importing a stale or forged handle fails with a driver error.

    Sharing is supported on one node; multi-node sharing is untested. Fabric
    handles require an NVLink fabric and an accessible IMEX channel.
    ``cuda.core`` treats handles and sizes received from another process as
    trusted input: obtain them only from processes you trust, and import them
    only through :meth:`Buffer.from_ipc_descriptor`. The checks made during
    the import catch mistakes. They cannot make a handle from an untrusted
    process safe to import.
    """

    @staticmethod
    def _from_exports(
        sizes: tuple[int, ...], handles: tuple[bytes, ...], size: int, owner_uuid: str | None
    ) -> VirtualMemoryFabricBufferDescriptor:
        return VirtualMemoryFabricBufferDescriptor.from_handles(
            handles, sizes, size=size, owner_uuid=owner_uuid)

    @classmethod
    def from_handles(
        cls, handles: Iterable[bytes], sizes: Iterable[int], *,
        size: int | None = None, owner_uuid: str | None = None,
    ) -> VirtualMemoryFabricBufferDescriptor:
        """Build a descriptor from fabric handles received through a transport of your own.

        Parameters
        ----------
        handles : Iterable[bytes]
            One opaque 64-byte handle per physical allocation, in address order.
        sizes : Iterable[int]
            One positive allocation size per handle, in the same order.
        size : int, optional
            Buffer size, between zero and the sum of ``sizes``; the sum by default.
        owner_uuid : str, optional
            Exporting device's UUID, used to identify the owner in error messages.

        Raises
        ------
        ValueError
            If counts differ, a handle is not 64 bytes, an allocation size is
            not a positive integer, or the buffer size is outside the allocation sizes.
        """
        cdef tuple handles_t = tuple(handles)
        try:
            sizes_t = tuple(operator.index(n) for n in sizes)
            size = None if size is None else operator.index(size)
        except TypeError as exc:
            raise ValueError("allocation sizes and size must be integers") from exc
        if len(handles_t) != len(sizes_t):
            raise ValueError(f"{len(handles_t)} handles for {len(sizes_t)} sizes; one size per handle is required")
        for handle in handles_t:
            if not isinstance(handle, bytes) or len(handle) != 64:
                raise ValueError("each fabric handle must be 64 bytes")
        for n in sizes_t:
            if n <= 0:
                raise ValueError(f"allocation sizes must be positive, got {n}")
        total = sum(sizes_t)
        size = total if size is None else size
        if size < 0 or size > total:
            raise ValueError(f"size {size} is outside 0..{total}, the sum of the allocation sizes")
        cdef VirtualMemoryFabricBufferDescriptor self = VirtualMemoryFabricBufferDescriptor.__new__(cls)
        self._payload = b""
        self._chunk_sizes = sizes_t
        self._handles = handles_t
        self._size = size
        self._owner_uuid = owner_uuid
        return self

    @property
    def handles(self) -> tuple[bytes, ...]:
        """One opaque 64-byte fabric handle per allocation, in address order."""
        return self._handles

    @property
    def owner_uuid(self) -> str | None:
        """The exporting device's UUID, if supplied by the exporter."""
        return self._owner_uuid

    cdef int driver_handle_type(self) except -1:
        return <int>cydriver.CU_MEM_HANDLE_TYPE_FABRIC

    cdef void* handle_ptr(self, Py_ssize_t i, cydriver.CUmemFabricHandle* scratch) except? NULL:
        cdef bytes handle = self._handles[i]
        memcpy(scratch.data, <const char*>handle, 64)
        return <void*>scratch

    def __reduce__(self) -> tuple[object, ...]:
        return VirtualMemoryFabricBufferDescriptor._from_exports, (
            self._chunk_sizes, self._handles, self._size, self._owner_uuid)

    def __eq__(self, other) -> bool:
        if not isinstance(other, VirtualMemoryFabricBufferDescriptor):
            return NotImplemented
        cdef VirtualMemoryFabricBufferDescriptor rhs = other
        return (self._chunk_sizes, self._handles, self._size) == (rhs._chunk_sizes, rhs._handles, rhs._size)

    def __hash__(self) -> int:
        return hash((self._chunk_sizes, self._handles, self._size))


# Buffer IPC Implementation
# -------------------------
cdef IPCBufferDescriptor Buffer_get_ipc_descriptor(Buffer self):
    Buffer_check_open(self)
    if not self.memory_resource.is_ipc_enabled:
        raise RuntimeError("Memory resource is not IPC-enabled")
    if not isinstance(self.memory_resource, _MemPool):
        # VirtualMemoryBuffer overrides ipc_descriptor; a plain Buffer wrapped
        # with Buffer.from_handle(mr=<VirtualMemoryResource>) lands here.
        raise TypeError(
            f"a Buffer that {type(self.memory_resource).__name__} did not allocate cannot be shared")
    cdef cydriver.CUmemPoolPtrExportData data
    with nogil:
        HANDLE_RETURN(
            cydriver.cuMemPoolExportPointer(&data, as_cu(self._h_ptr))
        )
    cdef bytes data_b = cpython.PyBytes_FromStringAndSize(
        <char*>(data.reserved), sizeof(data.reserved)
    )
    return IPCBufferDescriptor._init(data_b, self.size)

cdef Buffer Buffer_from_ipc_descriptor(
    cls, object mr, IPCBufferDescriptor ipc_descriptor, stream
):
    """Import a buffer that was exported from another process."""
    if isinstance(ipc_descriptor, _VirtualMemoryDescriptor):
        # Imported here rather than cimported: _virtual_memory_resource
        # cimports this module.
        from cuda.core._memory._virtual_memory_resource import VirtualMemoryResource
        if not isinstance(mr, VirtualMemoryResource):
            raise TypeError(
                "this descriptor was exported from a VirtualMemoryResource buffer and must be "
                f"imported with a VirtualMemoryResource, not {type(mr).__name__}")
        return mr._import_ipc_buffer(ipc_descriptor, stream)
    if not isinstance(mr, _MemPool):
        raise TypeError(
            "this descriptor was exported from a memory pool buffer and must be imported with a "
            f"DeviceMemoryResource or PinnedMemoryResource, not {type(mr).__name__}")
    cdef _MemPool pool = <_MemPool>mr
    cdef MemoryPoolHandle h_pool
    MP_acquire_ipc(pool, h_pool)
    cdef size_t payload_size = len(ipc_descriptor._payload)
    cdef size_t expected_size = sizeof(cydriver.CUmemPoolPtrExportData)
    if payload_size < expected_size:
        raise ValueError(
            f"IPC buffer descriptor payload is {payload_size} bytes; "
            f"expected at least {expected_size}"
        )
    cdef Stream s = Stream_accept(stream)
    cdef DevicePtrHandle h_ptr = deviceptr_import_ipc(
        h_pool,
        ipc_descriptor.payload_ptr(),
        s._h_stream
    )
    if not h_ptr:
        HANDLE_RETURN(get_last_error())
    cdef size_t mapped_size = 0
    cdef size_t claimed_size = ipc_descriptor.size
    with nogil:
        HANDLE_RETURN(cydriver.cuPointerGetAttribute(
            &mapped_size,
            cydriver.CU_POINTER_ATTRIBUTE_RANGE_SIZE,
            as_cu(h_ptr)))
    if claimed_size > mapped_size:
        h_ptr.reset()
        raise ValueError(
            f"IPC buffer descriptor size ({claimed_size}) exceeds "
            f"mapped allocation extent ({mapped_size} bytes)"
        )
    return Buffer_from_deviceptr_handle(h_ptr, claimed_size, pool, ipc_descriptor)


# _MemPool IPC Implementation
# ---------------------------

cdef inline _check_registered_type(mr, cls, uuid):
    if not isinstance(mr, cls):
        raise TypeError(
            f"Registry contains a {type(mr).__name__} for uuid "
            f"{uuid}, but {cls.__name__} was requested")


cdef int MP_check_import_location(
        _MemPool self, bint host, cydriver.CUmemLocation* loc) except? -1:
    IF CUDA_CORE_BUILD_MAJOR >= 13:
        cdef cydriver.CUmemLocationType loc_type
        cdef bint on_host
        cdef bint on_device
        cdef int loc_type_value
        if not MP_location_query_available():
            return 0
        MP_get_location(self, loc)
        loc_type = loc.type
        loc_type_value = <int>loc_type
        on_host = (
            loc_type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST
            or loc_type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        )
        # An imported device pool is INVISIBLE when its device is not visible to
        # this process (for example under a restricted CUDA_VISIBLE_DEVICES). A
        # DEVICE_LOCALITY_DOMAIN pool lives in part of a device's memory.
        on_device = (
            loc_type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            or loc_type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_INVISIBLE
            or loc_type == cydriver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        )
        if (host and on_host) or (not host and on_device):
            return 1
        if on_host:
            problem = "a host memory pool; import it with PinnedMemoryResource.from_allocation_handle"
        elif on_device:
            problem = "a device memory pool; import it with DeviceMemoryResource.from_allocation_handle"
        else:
            problem = f"a memory pool at location type {loc_type_value}, which neither class can import"
        raise TypeError(
            f"The allocation handle refers to {problem}, but {type(self).__name__} was requested")
    ELSE:
        return 0


cdef _MemPool MP_from_allocation_handle(
        cls, alloc_handle, MP_import_init_t init=NULL, object init_arg=None):
    if isinstance(alloc_handle, IPCAllocationHandle):
        IPCAllocationHandle_check_open(<IPCAllocationHandle>alloc_handle)

    # Quick exit for registry hits.
    uuid = getattr(alloc_handle, 'uuid', None)  # no-cython-lint
    cdef _MemPool mr = None
    if uuid is not None:
        mr = _registry_lookup(_registry_key(uuid))
    if mr is not None:
        _check_registered_type(mr, cls, uuid)
        MP_check_open(<_MemPool>mr)
        return mr

    # Ensure we have an allocation handle. Duplicate the file descriptor, if
    # necessary.
    if isinstance(alloc_handle, int):
        fd = os.dup(alloc_handle)
        try:
            alloc_handle = IPCAllocationHandle._init(fd, None)
        except:
            os.close(fd)
            raise

    # Construct a new mempool.
    cdef _MemPool self = <_MemPool>(cls.__new__(cls))
    self._mempool_owned = True
    cdef int ipc_fd = int(alloc_handle)
    self._h_pool = create_mempool_handle_ipc(ipc_fd, IPC_HANDLE_TYPE)
    if not self._h_pool:
        HANDLE_RETURN(get_last_error())
        raise RuntimeError(
            f"Failed to import {cls.__name__} from an allocation handle: "
            "cuda-core returned an empty memory pool handle without recording a CUDA error. "
            "This is an internal cuda-core error; please report it with your CUDA driver, "
            "CUDA Toolkit, and cuda-python versions."
        )
    self._ipc_data = IPCDataForMR(alloc_handle, True)

    # Initialize before registering: a registry hit in another thread must not
    # return a pool whose initialization is in progress or has failed. A
    # resource returned from the registry is never initialized again.
    if init != NULL:
        init(self, init_arg)

    # Register it.
    if uuid is not None:
        registered = self.register(uuid)
        if registered is not self:
            # A concurrent import of the same UUID registered first. Both
            # imports share one pool handle, so dropping this one only drops a
            # reference.
            _check_registered_type(registered, cls, uuid)
            return registered

    return self


cdef _MemPool MP_from_registry(uuid):
    cdef _MemPool mr = _registry_lookup(_registry_key(uuid))
    if mr is None:
        raise RuntimeError(f"Memory resource {uuid} was not found")
    MP_check_open(mr)
    return mr


cdef _MemPool MP_register(_MemPool self, uuid):
    cdef IPCDataForMR ipc_data = MP_require_open_ipc_data(self)
    cdef IPCAllocationHandle handle = None
    cdef _MemPool existing
    cdef object current = None
    cdef bint changed
    cdef bint conflict = False
    # Everything that can run Python code happens before the lock.
    cdef bytes key = _registry_key(uuid)
    ref = weakref.KeyedRef(self, _registry_remove, key)
    if ipc_data is not None:
        handle = ipc_data._alloc_handle
    while True:
        changed = False
        if handle is not None:
            current = handle._uuid
            conflict = current is not None and current != uuid
        # The lookup and the insertion are one step: without the GIL, two threads
        # could otherwise both miss and register different resources for one
        # UUID, and a nested registration cannot run between them because no
        # Python code runs here. See the comment at _registry_lock.
        with _registry_lock:
            # Reuse the held lock. On CPython 3.11, binding the context manager
            # methods for another lock scope can allocate GC-tracked objects
            # and start a collection here.
            existing = _registry_lookup_locked(key)
            if existing is None and handle is not None:
                # Imports can share one handle. If another registration gave it
                # its UUID since it was read, validate again.
                changed = handle._uuid is not current
                if not changed and not conflict:
                    registry[key] = ref
                    # Write the UUID once. The handle's UUID is read without
                    # this lock (above and in IPCAllocationHandle.uuid), so
                    # replacing an equal UUID would release an object that
                    # another thread may be taking a reference to. Releasing it
                    # here could also run a uuid.UUID subclass's __del__ under
                    # the lock.
                    if current is None:
                        handle._uuid = uuid
                    return self
        if existing is not None:
            MP_check_open(existing)
            return existing
        if handle is None:
            raise RuntimeError("Memory resource is not IPC-enabled")
        if changed:
            continue
        raise ValueError(
            f"Cannot register memory resource with UUID {uuid}: "
            f"the resource already has UUID {current}"
        )


cdef IPCAllocationHandle MP_export_mempool(_MemPool self):
    # Note: This is Linux only (int for file descriptor)
    cdef MemoryPoolHandle h_pool
    MP_acquire(self, h_pool)
    cdef int fd
    with nogil:
        HANDLE_RETURN(cydriver.cuMemPoolExportToShareableHandle(
            &fd, as_cu(h_pool), IPC_HANDLE_TYPE, 0)
        )
    try:
        return IPCAllocationHandle._init(fd, uuid.uuid4())
    except:
        os.close(fd)
        raise
