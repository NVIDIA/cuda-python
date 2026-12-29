# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

cimport cython
from cuda.bindings cimport cydriver
from cuda.core._memory._buffer cimport Buffer, MemoryResource
from cuda.core._memory._ipc cimport IPCDataForMR
from cuda.core._rt cimport MemoryPoolHandle
from cuda.core._stream cimport Stream


cdef class _MemPool(MemoryResource):
    cdef:
        MemoryPoolHandle      _h_pool
        bint                  _mempool_owned
        IPCDataForMR          _ipc_data
        object                _attributes
        object                __weakref__


cdef int MP_init_create_pool(
    _MemPool self,
    cydriver.CUmemLocationType loc_type,
    int loc_id,
    cydriver.CUmemAllocationType alloc_type,
    bint ipc_enabled,
    size_t max_size,
) except? -1

cdef int MP_init_current_pool(
    _MemPool self,
    cydriver.CUmemLocationType loc_type,
    int loc_id,
    cydriver.CUmemAllocationType alloc_type,
) except? -1

cdef int MP_raise_release_threshold(_MemPool self) except? -1

cdef int MP_set_access(
    _MemPool self, const cydriver.CUmemAccessDesc* desc, size_t count,
    bint retry_already_mapped=*) except? -1

cdef bint MP_location_query_available() except? -1

# Requires MP_location_query_available().
cdef int MP_get_location(_MemPool self, cydriver.CUmemLocation* loc) except? -1


cdef inline int MP_check_open(_MemPool self) except -1:
    cdef bint closed
    with cython.critical_section(self):
        closed = not self._h_pool
    if closed:
        raise RuntimeError(f"{self.__class__.__name__} has been closed")
    return 0


# Copy the pool handle out of ``self`` under the per-object critical section so
# a concurrent ``close()`` cannot race on ``_h_pool`` or destroy the pool while
# this call is in flight.
cdef inline int MP_acquire(_MemPool self, MemoryPoolHandle& h) except -1:
    with cython.critical_section(self):
        h = self._h_pool
    if not h:
        raise RuntimeError(f"{self.__class__.__name__} has been closed")
    return 0


cdef int MP_acquire_for_alloc(_MemPool self, MemoryPoolHandle& h) except -1


cdef inline int MP_acquire_ipc(_MemPool self, MemoryPoolHandle& h) except -1:
    cdef bint closed = False
    cdef bint ipc_enabled = False
    with cython.critical_section(self):
        if not self._h_pool:
            closed = True
        else:
            ipc_enabled = self._ipc_data is not None
            if ipc_enabled:
                h = self._h_pool
    if closed:
        raise RuntimeError(f"{self.__class__.__name__} has been closed")
    if not ipc_enabled:
        raise RuntimeError("Memory resource is not IPC-enabled")
    return 0


cdef inline IPCDataForMR MP_get_ipc_data(_MemPool self):
    with cython.critical_section(self):
        return self._ipc_data


cdef inline IPCDataForMR MP_require_open_ipc_data(_MemPool self):
    cdef bint closed = False
    cdef IPCDataForMR ipc_data = None
    with cython.critical_section(self):
        if not self._h_pool:
            closed = True
        else:
            ipc_data = self._ipc_data
    if closed:
        raise RuntimeError(f"{self.__class__.__name__} has been closed")
    return ipc_data


# Allocate from this pool using an already-acquired pool handle, returning an
# instance of `cls` (defaulting to Buffer). Subclasses (e.g.
# ManagedMemoryResource) pass their own buffer subclass so their `allocate`
# returns the typed object.
cdef Buffer _MP_allocate(_MemPool self, MemoryPoolHandle& h_pool, size_t size, Stream stream, type cls = *)
