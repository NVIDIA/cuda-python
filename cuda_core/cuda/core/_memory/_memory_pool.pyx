# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

cimport cython
from libc.limits cimport ULLONG_MAX
from libc.stdint cimport uint64_t, uintptr_t
from libc.string cimport memset

from cuda.bindings cimport cydriver
from cuda.core._memory._buffer cimport Buffer, Buffer_from_deviceptr_handle, MemoryResource
from cuda.core._memory cimport _ipc
# cumemlocation_from_id is referenced only from a CUDA 13 branch. cython-lint
# does not evaluate compile-time IF blocks, so it needs a pragma to be seen as used.
from cuda.core._memory._location cimport cumemlocation_from_id  # no-cython-lint
from cuda.core._stream cimport Stream_accept, Stream
from cuda.core._rt cimport (
    MemoryPoolHandle,
    DevicePtrHandle,
    create_mempool_handle,
    deviceptr_alloc_from_pool,
    get_last_error,
    attach_rollback_failure,
    as_cu,
    as_py,
)
from cuda.core._rt cimport create_mempool_handle_ref  # no-cython-lint

from cuda.core._utils.cuda_utils cimport (
    HANDLE_RETURN,
)
from cuda.core._utils.version import driver_version  # no-cython-lint

import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cuda.core.graph import GraphBuilder
    from cuda.core.typing import DevicePointerType


# Pool attribute reads and writes and cuMemPoolTrimTo are potentially unsafe
# calls during stream capture: the driver refuses them, and invalidates the
# capture, while a global-mode capture is active on any thread or a
# thread-local one on the calling thread. Capture mode is a per-thread
# property, so the calling thread is switched to relaxed mode around such a
# call and its previous mode is restored afterwards. This has no observable
# effect when nothing is capturing. The call executes immediately rather than
# being recorded into a graph, which is the intent for a process-wide pool.
cdef inline int _enter_relaxed_capture_mode(cydriver.CUstreamCaptureMode* mode) except?-1 nogil:
    # On return, mode holds the thread's previous capture mode.
    mode[0] = cydriver.CU_STREAM_CAPTURE_MODE_RELAXED
    return HANDLE_RETURN(cydriver.cuThreadExchangeStreamCaptureMode(mode))


cdef int _exit_relaxed_capture_mode(
        cydriver.CUresult err, cydriver.CUstreamCaptureMode* mode) except?-1 nogil:
    """Restore the thread's capture mode, then raise if the call or the restore failed."""
    cdef cydriver.CUresult restore_err = cydriver.cuThreadExchangeStreamCaptureMode(mode)
    if err != cydriver.CUDA_SUCCESS:
        with gil:
            try:
                HANDLE_RETURN(err)
            except:
                if restore_err != cydriver.CUDA_SUCCESS:
                    # The call's error propagates with the restore failure
                    # attached as a note (error handling policy).
                    attach_rollback_failure(
                        b"cuThreadExchangeStreamCaptureMode", restore_err,
                        b"failed to restore the thread's stream capture mode")
                raise
    return HANDLE_RETURN(restore_err)


cdef class _MemPoolAttributes:
    """Provides access to memory pool attributes.

    Setting an attribute changes the memory pool itself, which other memory
    resources that share the pool, such as a device's default pool, also see.
    Reading or setting an attribute does not affect a stream capture in
    progress on any thread. The driver rejects reading or setting an
    attribute of a memory resource mapped from another process
    (``is_mapped``), which raises ``CUDAError``.
    """
    cdef:
        MemoryPoolHandle _h_pool

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("_MemPoolAttributes cannot be instantiated directly. Please use MemoryResource APIs.")

    @staticmethod
    cdef _MemPoolAttributes _init(MemoryPoolHandle h_pool):
        cdef _MemPoolAttributes self = _MemPoolAttributes.__new__(_MemPoolAttributes)
        self._h_pool = h_pool
        return self

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(%s)" % ", ".join(
            f"{attr}={getattr(self, attr)}" for attr in dir(self)
                                            if not attr.startswith("_")
        )

    cdef int _getattribute(self, cydriver.CUmemPool_attribute attr_enum, void* value) except?-1:
        cdef cydriver.CUstreamCaptureMode mode
        cdef cydriver.CUresult err
        with nogil:
            _enter_relaxed_capture_mode(&mode)
            err = cydriver.cuMemPoolGetAttribute(as_cu(self._h_pool), attr_enum, value)
            _exit_relaxed_capture_mode(err, &mode)
        return 0

    cdef int _setattribute(self, cydriver.CUmemPool_attribute attr_enum, void* value) except?-1:
        cdef cydriver.CUstreamCaptureMode mode
        cdef cydriver.CUresult err
        with nogil:
            _enter_relaxed_capture_mode(&mode)
            err = cydriver.cuMemPoolSetAttribute(as_cu(self._h_pool), attr_enum, value)
            _exit_relaxed_capture_mode(err, &mode)
        return 0

    cdef int _setflag(self, cydriver.CUmemPool_attribute attr_enum, bint flag) except?-1:
        cdef int value = flag
        return self._setattribute(attr_enum, &value)

    cdef int _reset_watermark(self, cydriver.CUmemPool_attribute attr_enum, str name, value) except?-1:
        if value != 0:
            raise AttributeError(f"Attribute '{name}' may only be set to zero (got {value}).")
        cdef cydriver.cuuint64_t zero = 0
        return self._setattribute(attr_enum, &zero)

    @property
    def reuse_follow_event_dependencies(self) -> bool:
        """Allow memory to be reused when there are event dependencies between streams."""
        cdef int value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES, &value)
        return bool(value)

    @reuse_follow_event_dependencies.setter
    def reuse_follow_event_dependencies(self, value: bool) -> None:
        self._setflag(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES, value)

    @property
    def reuse_allow_opportunistic(self) -> bool:
        """Allow reuse of completed frees without dependencies."""
        cdef int value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC, &value)
        return bool(value)

    @reuse_allow_opportunistic.setter
    def reuse_allow_opportunistic(self, value: bool) -> None:
        self._setflag(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC, value)

    @property
    def reuse_allow_internal_dependencies(self) -> bool:
        """Allow insertion of new stream dependencies for memory reuse."""
        cdef int value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES, &value)
        return bool(value)

    @reuse_allow_internal_dependencies.setter
    def reuse_allow_internal_dependencies(self, value: bool) -> None:
        self._setflag(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES, value)

    @property
    def release_threshold(self) -> int:
        """
        Amount of reserved memory, in bytes, to hold before OS release. When
        more than this is reserved, the pool returns unused memory to the OS
        at the next synchronization of an event, stream or device.
        """
        cdef cydriver.cuuint64_t value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &value)
        return int(value)

    @release_threshold.setter
    def release_threshold(self, uint64_t value) -> None:
        self._setattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &value)

    @property
    def reserved_mem_current(self) -> int:
        """Current amount of backing memory allocated."""
        cdef cydriver.cuuint64_t value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &value)
        return int(value)

    @property
    def reserved_mem_high(self) -> int:
        """
        High watermark of backing memory allocated. It can be set to zero to
        reset it to the current value.
        """
        cdef cydriver.cuuint64_t value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH, &value)
        return int(value)

    @reserved_mem_high.setter
    def reserved_mem_high(self, value: int) -> None:
        self._reset_watermark(
            cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH, "reserved_mem_high", value)

    @property
    def used_mem_current(self) -> int:
        """Current amount of memory in use."""
        cdef cydriver.cuuint64_t value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &value)
        return int(value)

    @property
    def used_mem_high(self) -> int:
        """
        High watermark of memory in use. It can be set to zero to reset it to
        the current value.
        """
        cdef cydriver.cuuint64_t value
        self._getattribute(cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_USED_MEM_HIGH, &value)
        return int(value)

    @used_mem_high.setter
    def used_mem_high(self, value: int) -> None:
        self._reset_watermark(
            cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_USED_MEM_HIGH, "used_mem_high", value)


cdef class _MemPool(MemoryResource):

    def __cinit__(self) -> None:
        # Note: subclasses use MP_init_create_pool or MP_init_current_pool to initialize.
        self._mempool_owned = False
        self._ipc_data = None
        self._attributes = None

    def close(self) -> None:
        """Release this object's reference to the memory pool.

        New allocations and operations requiring this object's pool handle are
        rejected afterward. For owned pools, release of the underlying pool's
        resources is deferred until all outstanding allocations are freed and
        pending free operations complete. :meth:`deallocate` remains available
        after :meth:`close` so existing allocations can still be released.
        """
        _MP_close(self)

    @property
    def is_closed(self) -> bool:
        """Whether this memory resource has been closed."""
        with cython.critical_section(self):
            return self._h_pool.get() == NULL

    def allocate(self, size_t size, *, stream: Stream | GraphBuilder) -> Buffer:
        """Allocate a buffer of the requested size.

        Parameters
        ----------
        size : int
            The size of the buffer to allocate, in bytes.
        stream : :obj:`~_stream.Stream` | :obj:`~graph.GraphBuilder`
            Keyword-only. The stream on which to perform the allocation
            asynchronously. Must be passed explicitly; pass
            ``device.default_stream`` to use the default stream.

        Returns
        -------
        Buffer
            The allocated buffer object, which is accessible on the device that this memory
            resource was created for.
        """
        cdef MemoryPoolHandle h_pool
        MP_acquire_for_alloc(self, h_pool)
        cdef Stream s = Stream_accept(stream)
        return _MP_allocate(self, h_pool, size, s)

    def deallocate(
        self,
        ptr: DevicePointerType,
        size_t size,
        *,
        stream: Stream | GraphBuilder
    ) -> None:
        """Deallocate a buffer previously allocated by this resource.

        Parameters
        ----------
        ptr : :obj:`~_memory.DevicePointerType`
            The pointer or handle to the buffer to deallocate.
        size : int
            The size of the buffer to deallocate, in bytes.
        stream : :obj:`~_stream.Stream` | :obj:`~graph.GraphBuilder`
            Keyword-only. The stream on which to perform the deallocation
            asynchronously. Must be passed explicitly; pass
            ``device.default_stream`` to use the default stream.
        """
        cdef Stream s = Stream_accept(stream)
        _MP_deallocate(self, <uintptr_t>ptr, size, s)

    def trim(self, size_t min_bytes_to_keep=0) -> None:
        """Release unused memory held by the memory pool back to the OS.

        Memory that backs live allocations is not released, nor is memory
        freed on a stream until the host has observed the free through a
        synchronization. Trimming does not affect a stream capture in progress
        on any thread. The driver rejects trimming a memory resource mapped
        from another process (``is_mapped``), which raises ``CUDAError``.

        Parameters
        ----------
        min_bytes_to_keep : int, optional
            Reserved memory, in bytes, that the pool keeps. Defaults to 0,
            which releases all unused memory.
        """
        cdef MemoryPoolHandle h_pool
        MP_acquire(self, h_pool)
        cdef cydriver.CUstreamCaptureMode mode
        cdef cydriver.CUresult err
        with nogil:
            _enter_relaxed_capture_mode(&mode)
            err = cydriver.cuMemPoolTrimTo(as_cu(h_pool), min_bytes_to_keep)
            _exit_relaxed_capture_mode(err, &mode)

    @property
    def attributes(self) -> _MemPoolAttributes:
        """:obj:`~_memory._memory_pool._MemPoolAttributes` object with the attributes of the memory pool."""
        cdef MemoryPoolHandle h_pool
        cdef _MemPoolAttributes attributes = None
        cdef _MemPoolAttributes result = None
        cdef bint closed = False
        with cython.critical_section(self):
            if not self._h_pool:
                closed = True
            elif self._attributes is not None:
                return self._attributes
            else:
                h_pool = self._h_pool
        if closed:
            raise RuntimeError(f"{self.__class__.__name__} has been closed")
        attributes = _MemPoolAttributes._init(h_pool)
        with cython.critical_section(self):
            if not self._h_pool:
                closed = True
            else:
                if self._attributes is None:
                    self._attributes = attributes
                result = self._attributes
        if closed:
            raise RuntimeError(f"{self.__class__.__name__} has been closed")
        return result

    @property
    def handle(self) -> object:
        """Handle to the underlying memory pool."""
        cdef MemoryPoolHandle h_pool
        with cython.critical_section(self):
            h_pool = self._h_pool
        return as_py(h_pool)

    @property
    def is_handle_owned(self) -> bool:
        """Whether the memory resource handle is owned. If False, ``close`` has no effect."""
        with cython.critical_section(self):
            return self._mempool_owned

    @property
    def is_ipc_enabled(self) -> bool:
        """Whether this memory resource has IPC enabled."""
        with cython.critical_section(self):
            return self._ipc_data is not None

    @property
    def is_mapped(self) -> bool:
        """
        Whether this is a mapping of an IPC-enabled memory resource from
        another process.  If True, allocation is not permitted.
        """
        with cython.critical_section(self):
            return self._ipc_data is not None and self._ipc_data._is_mapped

    @property
    def uuid(self) -> uuid.UUID | None:
        """
        A universally unique identifier for this memory resource. Meaningful
        only for IPC-enabled memory resources.
        """
        cdef _ipc.IPCDataForMR ipc_data = MP_get_ipc_data(self)
        return getattr(ipc_data, 'uuid', None)


cdef int MP_init_create_pool(
    _MemPool self,
    cydriver.CUmemLocationType loc_type,
    int loc_id,
    cydriver.CUmemAllocationType alloc_type,
    bint ipc_enabled,
    size_t max_size,
) except? -1:
    """Initialize a _MemPool by creating a new memory pool with the given
    parameters.

    Sets ``_h_pool`` (owning), ``_mempool_owned``, and ``_ipc_data``.
    """
    cdef cydriver.CUmemPoolProps properties
    memset(&properties, 0, sizeof(cydriver.CUmemPoolProps))

    properties.allocType = alloc_type
    properties.handleTypes = (
        _ipc.IPC_HANDLE_TYPE if ipc_enabled
        else cydriver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
    )
    properties.location.id = loc_id
    properties.location.type = loc_type
    properties.maxSize = max_size

    self._mempool_owned = True
    self._h_pool = create_mempool_handle(properties)
    if not self._h_pool:
        HANDLE_RETURN(get_last_error())
        raise RuntimeError(
            f"Failed to initialize {self.__class__.__name__}: "
            "cuda-core returned an empty memory pool handle without recording a CUDA error. "
            "This is an internal cuda-core error; please report it with your CUDA driver, "
            "CUDA Toolkit, and cuda-python versions."
        )

    if ipc_enabled:
        alloc_handle = _ipc.MP_export_mempool(self)
        self._ipc_data = _ipc.IPCDataForMR(alloc_handle, False)

    return 0


cdef int MP_init_current_pool(
    _MemPool self,
    cydriver.CUmemLocationType loc_type,
    int loc_id,
    cydriver.CUmemAllocationType alloc_type,
) except? -1:
    """Initialize a _MemPool by getting the driver's current pool for a
    location and allocation type.

    Sets ``_h_pool`` (non-owning) via ``cuMemGetMemPool``.
    Requires CUDA 13+.
    """
    IF CUDA_CORE_BUILD_MAJOR >= 13:
        cdef cydriver.CUmemoryPool pool
        cdef cydriver.CUmemLocation loc = cumemlocation_from_id(loc_type, loc_id)
        with nogil:
            HANDLE_RETURN(cydriver.cuMemGetMemPool(&pool, &loc, alloc_type))
        self._h_pool = create_mempool_handle_ref(pool)
        self._mempool_owned = False
        return 0
    ELSE:
        raise RuntimeError(
            "Getting the current memory pool requires CUDA 13.0 or later"
        )


cdef int MP_raise_release_threshold(_MemPool self) except? -1:
    """Raise the pool's release threshold to ULLONG_MAX if currently zero.

    By default the release threshold is 0, meaning memory is returned to
    the OS as soon as there are no active suballocations.  Setting it to
    ULLONG_MAX avoids repeated OS round-trips.

    The read and the write run in relaxed capture mode, like every pool
    attribute access (see ``_enter_relaxed_capture_mode``).
    """
    cdef MemoryPoolHandle h_pool
    MP_acquire(self, h_pool)
    cdef cydriver.cuuint64_t current_threshold
    cdef cydriver.cuuint64_t max_threshold = ULLONG_MAX
    cdef cydriver.CUstreamCaptureMode mode
    cdef cydriver.CUresult err
    with nogil:
        _enter_relaxed_capture_mode(&mode)
        err = cydriver.cuMemPoolGetAttribute(
            as_cu(h_pool),
            cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &current_threshold
        )
        if err == cydriver.CUDA_SUCCESS and current_threshold == 0:
            err = cydriver.cuMemPoolSetAttribute(
                as_cu(h_pool),
                cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                &max_threshold
            )
        _exit_relaxed_capture_mode(err, &mode)
    return 0


cdef int MP_set_access(
        _MemPool self, const cydriver.CUmemAccessDesc* desc, size_t count,
        bint retry_already_mapped=False) except? -1:
    """Set device access to the pool.

    Runs in relaxed capture mode, like every pool attribute access (see
    ``_enter_relaxed_capture_mode``): the driver refuses cuMemPoolSetAccess,
    and invalidates the capture, while a global-mode capture is active on
    any thread or a thread-local one on the calling thread.

    With ``retry_already_mapped``, each entry is set on its own, and an
    identical second call follows a CUDA_ERROR_ALREADY_MAPPED. Importing a
    pool that is already imported in this process returns the same
    CUmemoryPool. Once its previous owner has revoked access and destroyed its
    import, the driver can still hold the pool and fail a grant over the
    mapping that an unsynchronized free left behind. The identical retry
    succeeds (seen on drivers 580 and 595); with several devices, one retry of
    a combined call is not enough. Any other status, and a second failure for
    an entry, raise.
    """
    cdef MemoryPoolHandle h_pool
    MP_acquire(self, h_pool)
    cdef cydriver.CUstreamCaptureMode mode
    cdef cydriver.CUresult err = cydriver.CUDA_SUCCESS
    cdef size_t i
    with nogil:
        _enter_relaxed_capture_mode(&mode)
        if not retry_already_mapped:
            err = cydriver.cuMemPoolSetAccess(as_cu(h_pool), desc, count)
        else:
            for i in range(count):
                err = cydriver.cuMemPoolSetAccess(as_cu(h_pool), desc + i, 1)
                if err == cydriver.CUDA_ERROR_ALREADY_MAPPED:
                    err = cydriver.cuMemPoolSetAccess(as_cu(h_pool), desc + i, 1)
                if err != cydriver.CUDA_SUCCESS:
                    break
        _exit_relaxed_capture_mode(err, &mode)
    return 0


cdef bint MP_location_query_available() except? -1:
    """Whether ``MP_get_location`` can query a pool's location.

    ``CU_MEMPOOL_ATTR_LOCATION_TYPE`` and ``_ID`` are 13.2 driver attributes.
    Every cuda-bindings at or above the CUDA 13 floor defines them, so only the
    driver can lack them; an older driver rejects them as invalid.
    """
    IF CUDA_CORE_BUILD_MAJOR >= 13:
        # Not cy_driver_version(): imports run concurrently on free-threaded
        # builds, and its cache is filled without synchronization. Tests replace
        # this module's driver_version to exercise the pre-13.2 fallback.
        return driver_version() >= (13, 2, 0)
    ELSE:
        return False


cdef int MP_get_location(_MemPool self, cydriver.CUmemLocation* loc) except? -1:
    """Store the pool's location type and ID in ``loc``.

    Runs in relaxed capture mode, like every pool attribute access (see
    ``_enter_relaxed_capture_mode``). Requires a CUDA 13 build and a 13.2 or
    later driver (``MP_location_query_available``).
    """
    IF CUDA_CORE_BUILD_MAJOR >= 13:
        cdef MemoryPoolHandle h_pool
        MP_acquire(self, h_pool)
        cdef int loc_type = 0
        cdef int loc_id = 0
        cdef cydriver.CUstreamCaptureMode mode
        cdef cydriver.CUresult err
        with nogil:
            _enter_relaxed_capture_mode(&mode)
            err = cydriver.cuMemPoolGetAttribute(
                as_cu(h_pool),
                cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_LOCATION_TYPE,
                &loc_type
            )
            if err == cydriver.CUDA_SUCCESS:
                err = cydriver.cuMemPoolGetAttribute(
                    as_cu(h_pool),
                    cydriver.CUmemPool_attribute.CU_MEMPOOL_ATTR_LOCATION_ID,
                    &loc_id
                )
            _exit_relaxed_capture_mode(err, &mode)
        loc.type = <cydriver.CUmemLocationType>loc_type
        loc.id = loc_id
        return 0
    ELSE:
        raise RuntimeError(
            "Querying the location of a memory pool requires a CUDA 13 build of cuda.core"
        )


# Raise an exception if the given stream is capturing.
# A result of CU_STREAM_CAPTURE_STATUS_INVALIDATED is considered an error.
cdef inline int check_not_capturing(cydriver.CUstream s) except?-1 nogil:
    cdef cydriver.CUstreamCaptureStatus capturing
    HANDLE_RETURN(cydriver.cuStreamIsCapturing(s, &capturing))
    if capturing != cydriver.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE:
        raise RuntimeError("_MemPool cannot perform memory operations on "
                           "a capturing stream (consider using GraphMemoryResource).")


cdef int MP_acquire_for_alloc(_MemPool self, MemoryPoolHandle& h) except -1:
    cdef bint is_mapped = False
    with cython.critical_section(self):
        if self._h_pool:
            is_mapped = self._ipc_data is not None and self._ipc_data._is_mapped
            if not is_mapped:
                h = self._h_pool
    if is_mapped:
        raise TypeError("Cannot allocate from a mapped IPC-enabled memory resource")
    if not h:
        raise RuntimeError(f"{self.__class__.__name__} has been closed")
    return 0


cdef Buffer _MP_allocate(_MemPool self, MemoryPoolHandle& h_pool, size_t size, Stream stream, type cls = Buffer):
    cdef cydriver.CUstream s = as_cu(stream._h_stream)
    cdef DevicePtrHandle h_ptr
    with nogil:
        check_not_capturing(s)
        h_ptr = deviceptr_alloc_from_pool(size, h_pool, stream._h_stream)
    if not h_ptr:
        HANDLE_RETURN(get_last_error())
        raise RuntimeError(
            f"Failed to allocate {size} bytes from {self.__class__.__name__}: "
            "cuda-core returned an empty allocation handle without recording a CUDA error. "
            "This is an internal cuda-core error; please report it with your CUDA driver, "
            "CUDA Toolkit, and cuda-python versions."
        )
    return Buffer_from_deviceptr_handle(h_ptr, size, self, None, cls)


cdef inline void _MP_deallocate(
    _MemPool self, uintptr_t ptr, size_t size, Stream stream
) except *:
    cdef cydriver.CUstream s = as_cu(stream._h_stream)
    cdef cydriver.CUdeviceptr devptr = <cydriver.CUdeviceptr>ptr
    with nogil:
        HANDLE_RETURN(cydriver.cuMemFreeAsync(devptr, s))

cdef inline _MP_close(_MemPool self):
    cdef MemoryPoolHandle h_pool
    cdef _ipc.IPCDataForMR _ipc_data = None
    cdef object _attributes = None
    with cython.critical_section(self):
        if not self._h_pool:
            return
        # Move members into locals under the lock so concurrent readers never
        # observe a handle or Python object being cleared; drop them outside
        # the lock below.
        h_pool.swap(self._h_pool)
        self._mempool_owned = False
        _ipc_data = self._ipc_data
        self._ipc_data = None
        _attributes = self._attributes
        self._attributes = None
    # h_pool, _ipc_data, and _attributes drop here, outside the lock.
    # The RAII deleter calls cuMemPoolDestroy if this was the last owning handle.
