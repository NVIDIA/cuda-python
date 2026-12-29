# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# This code was automatically generated across versions from 1.5.0 to 13.5.0. Do not modify it directly.
# CYTHON-BINDINGS-GENERATED-DO-NOT-MODIFY-THIS-FILE: format=1; content-sha256=3d7529539ed53885ed45f5246627e8478af04003a2b08820b9b3e8e16081ccc5


# <<<< PREAMBLE CONTENT >>>>

cimport cpython as _cyb_cpython
cimport cpython.buffer as _cyb_cpython_buffer
from cpython.buffer cimport (
    PyBUF_SIMPLE as _cyb_PyBUF_SIMPLE,
    PyBuffer_Release as _cyb_PyBuffer_Release,
    PyObject_GetBuffer as _cyb_PyObject_GetBuffer,
    Py_buffer as _cyb_Py_buffer,
)
from cpython.number cimport PyNumber_Index as _cyb_PyNumber_Index
from cython cimport view as _cyb_view
from libc.stdint cimport (
    intptr_t,
    uint32_t,
    uint64_t,
    uint8_t,
)
from libc.stdlib cimport (
    calloc as _cyb_calloc,
    free as _cyb_free,
)
from libc.string cimport (
    memcmp as _cyb_memcmp,
    memcpy as _cyb_memcpy,
    memmove as _cyb_memmove,
    memset as _cyb_memset,
)

from cuda.bindings._internal._fast_enum import FastEnum as _cyb_FastEnum

import numpy as _numpy

cdef class _cyb_BufferGuard:
    cdef _cyb_cpython.Py_buffer _view
    cdef bint _held
    cdef void* ptr
    cdef Py_ssize_t nbytes

    def __cinit__(self, buf, size_t size, bint check_size, bint readonly, bint wrap_errors):
        cdef int flags = _cyb_cpython.PyBUF_ANY_CONTIGUOUS
        self._held = False
        self.ptr = NULL
        self.nbytes = 0
        if buf is None:
            return
        if isinstance(buf, int):
            self.ptr = <void*><intptr_t>buf
            return
        if not readonly:
            flags |= _cyb_cpython.PyBUF_WRITABLE
        try:
            _cyb_cpython.PyObject_GetBuffer(buf, &self._view, flags)
            self._held = True
            if check_size and <size_t>self._view.len < size:
                raise ValueError("buffer is smaller than the expected size")
        except Exception as e:
            adj = ""
            if not readonly:
                adj = "writable "
            if wrap_errors:
                size_msg = ""
                if check_size:
                    size_msg = f", of at least {size} bytes"
                raise ValueError(
                    "buf must be None, a Python int representing the pointer "
                    f"address to a valid buffer, or a contiguous {adj}"
                    f"buffer (a ctypes object, NumPy array, bytes, ...){size_msg}"
                ) from e
            if not isinstance(e, BufferError):
                raise
            raise ValueError(
                f"buf must be a contiguous {adj}buffer (a ctypes object, NumPy array, bytes, ...)"
            ) from e
        self.ptr = self._view.buf
        self.nbytes = self._view.len

    def __dealloc__(self):
        if self._held:
            _cyb_cpython.PyBuffer_Release(&self._view)

cdef class _cyb_MemoryHolder:
    cdef void* _ptr
    cdef Py_ssize_t _size
    cdef Py_ssize_t _itemsize
    cdef bint _readonly
    cdef object _owner

    def __cinit__(self, intptr_t ptr, Py_ssize_t size, bint readonly, object owner):
        self._ptr = <void*>ptr
        self._size = size
        self._itemsize = 1
        self._readonly = readonly
        self._owner = owner

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        if self._readonly and (flags & _cyb_cpython.PyBUF_WRITABLE) == _cyb_cpython.PyBUF_WRITABLE:
            raise BufferError("The memory is read-only")
        buffer.buf = self._ptr
        buffer.format = 'B'
        buffer.internal = NULL
        buffer.itemsize = 1
        buffer.len = self._size
        buffer.ndim = 1
        buffer.obj = self
        buffer.readonly = self._readonly
        buffer.shape = &self._size
        buffer.strides = &self._itemsize
        buffer.suboffsets = NULL

cdef _cyb___getbuffer(object self, _cyb_cpython.Py_buffer *buffer, void *ptr, int size, bint readonly):
    buffer.buf = <char *>ptr
    buffer.format = 'b'
    buffer.internal = NULL
    buffer.itemsize = 1
    buffer.len = size
    buffer.ndim = 1
    buffer.obj = self
    buffer.readonly = readonly
    buffer.shape = &buffer.len
    buffer.strides = &buffer.itemsize
    buffer.suboffsets = NULL

cdef _cyb_from_buffer(buffer, size, lowpp_type):
    cdef _cyb_cpython.Py_buffer view
    if _cyb_cpython.PyObject_GetBuffer(buffer, &view, _cyb_cpython_buffer.PyBUF_SIMPLE) != 0:
        raise TypeError("buffer argument does not support the buffer protocol")
    try:
        if view.itemsize != 1:
            raise ValueError("buffer itemsize must be 1 byte")
        if view.len != size:
            raise ValueError(f"buffer length must be {size} bytes")
        # The memoryview keeps the buffer export active for as long as the wrapper borrows the
        # storage, so that the exporter (e.g. a bytearray) cannot be resized or freed under it.
        return lowpp_type.from_ptr(<intptr_t><void *>view.buf, view.readonly != 0, memoryview(buffer))
    finally:
        _cyb_cpython.PyBuffer_Release(&view)

cdef _cyb_from_data(data, dtype_name, expected_dtype, lowpp_type):
    # _numpy.recarray is a subclass of _numpy.ndarray, so implicitly handled here.
    if isinstance(data, lowpp_type):
        return data
    if not isinstance(data, _numpy.ndarray):
        raise TypeError("data argument must be a NumPy ndarray")
    if data.size != 1:
        raise ValueError("data array must have a size of 1")
    if data.dtype != expected_dtype:
        raise ValueError(f"data array must be of dtype {dtype_name}")
    return lowpp_type.from_ptr(data.ctypes.data, not data.flags.writeable, data)


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA
from libc.stdint cimport intptr_t, uintptr_t
from libc.stdlib cimport malloc, free





###############################################################################
# POD
###############################################################################

cdef _get_external_memory_handle_desc_dtype_offsets():
    cdef cudlaExternalMemoryHandleDesc_t *pod = <cudlaExternalMemoryHandleDesc_t *>_cyb_calloc(1, sizeof(cudlaExternalMemoryHandleDesc_t))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaExternalMemoryHandleDesc_t")
    try:
        return _numpy.dtype({
            'names': ['ext_buf_object', 'size_'],
            'formats': [_numpy.intp, _numpy.uint64],
            'offsets': [
                (<intptr_t>&(pod.extBufObject)) - (<intptr_t>pod),
                (<intptr_t>&(pod.size)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaExternalMemoryHandleDesc_t),
        })
    finally:
        _cyb_free(pod)

external_memory_handle_desc_dtype = _get_external_memory_handle_desc_dtype_offsets()

cdef class ExternalMemoryHandleDesc:
    r"""Empty-initialize an instance of `cudlaExternalMemoryHandleDesc_t`.


    .. seealso:: `cudlaExternalMemoryHandleDesc_t`
    """
    cdef:
        cudlaExternalMemoryHandleDesc_t _data
        cudlaExternalMemoryHandleDesc_t *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.ExternalMemoryHandleDesc object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef ExternalMemoryHandleDesc other_
        if not isinstance(other, ExternalMemoryHandleDesc):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaExternalMemoryHandleDesc_t)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaExternalMemoryHandleDesc_t), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaExternalMemoryHandleDesc_t))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This ExternalMemoryHandleDesc instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaExternalMemoryHandleDesc_t):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaExternalMemoryHandleDesc_t), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaExternalMemoryHandleDesc_t))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def ext_buf_object(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].extBufObject)

    @ext_buf_object.setter
    def ext_buf_object(self, val):
        if self._readonly:
            raise ValueError("This ExternalMemoryHandleDesc instance is read-only")
        self._ptr[0].extBufObject = <void *><intptr_t>val

    @property
    def size_(self):
        r"""int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This ExternalMemoryHandleDesc instance is read-only")
        self._ptr[0].size = val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an ExternalMemoryHandleDesc instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaExternalMemoryHandleDesc_t), ExternalMemoryHandleDesc)

    @staticmethod
    def from_data(data):
        r"""Create an ExternalMemoryHandleDesc instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `external_memory_handle_desc_dtype` holding the data.
        """
        return _cyb_from_data(data, "external_memory_handle_desc_dtype", external_memory_handle_desc_dtype, ExternalMemoryHandleDesc)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an ExternalMemoryHandleDesc instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef ExternalMemoryHandleDesc obj = ExternalMemoryHandleDesc.__new__(ExternalMemoryHandleDesc)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaExternalMemoryHandleDesc_t))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaExternalMemoryHandleDesc_t *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, ExternalMemoryHandleDesc):
            obj._owner = (owner, (<ExternalMemoryHandleDesc>owner)._owner)
        return obj


cdef _get_external_semaphore_handle_desc_dtype_offsets():
    cdef cudlaExternalSemaphoreHandleDesc_t *pod = <cudlaExternalSemaphoreHandleDesc_t *>_cyb_calloc(1, sizeof(cudlaExternalSemaphoreHandleDesc_t))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaExternalSemaphoreHandleDesc_t")
    try:
        return _numpy.dtype({
            'names': ['ext_sync_object'],
            'formats': [_numpy.intp],
            'offsets': [
                (<intptr_t>&(pod.extSyncObject)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaExternalSemaphoreHandleDesc_t),
        })
    finally:
        _cyb_free(pod)

external_semaphore_handle_desc_dtype = _get_external_semaphore_handle_desc_dtype_offsets()

cdef class ExternalSemaphoreHandleDesc:
    r"""Empty-initialize an instance of `cudlaExternalSemaphoreHandleDesc_t`.


    .. seealso:: `cudlaExternalSemaphoreHandleDesc_t`
    """
    cdef:
        cudlaExternalSemaphoreHandleDesc_t _data
        cudlaExternalSemaphoreHandleDesc_t *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.ExternalSemaphoreHandleDesc object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef ExternalSemaphoreHandleDesc other_
        if not isinstance(other, ExternalSemaphoreHandleDesc):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaExternalSemaphoreHandleDesc_t)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaExternalSemaphoreHandleDesc_t), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaExternalSemaphoreHandleDesc_t))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This ExternalSemaphoreHandleDesc instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaExternalSemaphoreHandleDesc_t):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaExternalSemaphoreHandleDesc_t), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaExternalSemaphoreHandleDesc_t))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def ext_sync_object(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].extSyncObject)

    @ext_sync_object.setter
    def ext_sync_object(self, val):
        if self._readonly:
            raise ValueError("This ExternalSemaphoreHandleDesc instance is read-only")
        self._ptr[0].extSyncObject = <void *><intptr_t>val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an ExternalSemaphoreHandleDesc instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaExternalSemaphoreHandleDesc_t), ExternalSemaphoreHandleDesc)

    @staticmethod
    def from_data(data):
        r"""Create an ExternalSemaphoreHandleDesc instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `external_semaphore_handle_desc_dtype` holding the data.
        """
        return _cyb_from_data(data, "external_semaphore_handle_desc_dtype", external_semaphore_handle_desc_dtype, ExternalSemaphoreHandleDesc)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an ExternalSemaphoreHandleDesc instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef ExternalSemaphoreHandleDesc obj = ExternalSemaphoreHandleDesc.__new__(ExternalSemaphoreHandleDesc)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaExternalSemaphoreHandleDesc_t))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaExternalSemaphoreHandleDesc_t *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, ExternalSemaphoreHandleDesc):
            obj._owner = (owner, (<ExternalSemaphoreHandleDesc>owner)._owner)
        return obj


cdef _get_module_tensor_descriptor_dtype_offsets():
    cdef cudlaModuleTensorDescriptor *pod = <cudlaModuleTensorDescriptor *>_cyb_calloc(1, sizeof(cudlaModuleTensorDescriptor))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaModuleTensorDescriptor")
    try:
        return _numpy.dtype({
            'names': ['name', 'size_', 'n', 'c', 'h', 'w', 'data_format', 'data_type', 'data_category', 'pixel_format', 'pixel_mapping', 'stride'],
            'formats': [(_numpy.int8, 81), _numpy.uint64, _numpy.uint64, _numpy.uint64, _numpy.uint64, _numpy.uint64, _numpy.uint8, _numpy.uint8, _numpy.uint8, _numpy.uint8, _numpy.uint8, (_numpy.uint32, 8)],
            'offsets': [
                (<intptr_t>&(pod.name)) - (<intptr_t>pod),
                (<intptr_t>&(pod.size)) - (<intptr_t>pod),
                (<intptr_t>&(pod.n)) - (<intptr_t>pod),
                (<intptr_t>&(pod.c)) - (<intptr_t>pod),
                (<intptr_t>&(pod.h)) - (<intptr_t>pod),
                (<intptr_t>&(pod.w)) - (<intptr_t>pod),
                (<intptr_t>&(pod.dataFormat)) - (<intptr_t>pod),
                (<intptr_t>&(pod.dataType)) - (<intptr_t>pod),
                (<intptr_t>&(pod.dataCategory)) - (<intptr_t>pod),
                (<intptr_t>&(pod.pixelFormat)) - (<intptr_t>pod),
                (<intptr_t>&(pod.pixelMapping)) - (<intptr_t>pod),
                (<intptr_t>&(pod.stride)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaModuleTensorDescriptor),
        })
    finally:
        _cyb_free(pod)

module_tensor_descriptor_dtype = _get_module_tensor_descriptor_dtype_offsets()

cdef class ModuleTensorDescriptor:
    r"""Empty-initialize an instance of `cudlaModuleTensorDescriptor`.


    .. seealso:: `cudlaModuleTensorDescriptor`
    """
    cdef:
        cudlaModuleTensorDescriptor _data
        cudlaModuleTensorDescriptor *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.ModuleTensorDescriptor object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef ModuleTensorDescriptor other_
        if not isinstance(other, ModuleTensorDescriptor):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaModuleTensorDescriptor)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaModuleTensorDescriptor), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaModuleTensorDescriptor))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This ModuleTensorDescriptor instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaModuleTensorDescriptor):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaModuleTensorDescriptor), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaModuleTensorDescriptor))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def name(self):
        r"""~_numpy.int8: (array of length 81)."""
        return _cyb_cpython.PyUnicode_FromString(self._ptr[0].name)

    @name.setter
    def name(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        cdef bytes buf = val.encode()
        if len(buf) >= 81:
            raise ValueError("String too long for field name, max length is 80")
        cdef char *ptr = buf
        _cyb_memset(<void *>(self._ptr[0].name), 0, 81)
        _cyb_memcpy(<void *>(self._ptr[0].name), <void *>ptr, len(buf))

    @property
    def size_(self):
        r"""int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].size = val

    @property
    def n(self):
        r"""int: """
        return self._ptr[0].n

    @n.setter
    def n(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].n = val

    @property
    def c(self):
        r"""int: """
        return self._ptr[0].c

    @c.setter
    def c(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].c = val

    @property
    def h(self):
        r"""int: """
        return self._ptr[0].h

    @h.setter
    def h(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].h = val

    @property
    def w(self):
        r"""int: """
        return self._ptr[0].w

    @w.setter
    def w(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].w = val

    @property
    def data_format(self):
        r"""int: """
        return self._ptr[0].dataFormat

    @data_format.setter
    def data_format(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].dataFormat = val

    @property
    def data_type(self):
        r"""int: """
        return self._ptr[0].dataType

    @data_type.setter
    def data_type(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].dataType = val

    @property
    def data_category(self):
        r"""int: """
        return self._ptr[0].dataCategory

    @data_category.setter
    def data_category(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].dataCategory = val

    @property
    def pixel_format(self):
        r"""int: """
        return self._ptr[0].pixelFormat

    @pixel_format.setter
    def pixel_format(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].pixelFormat = val

    @property
    def pixel_mapping(self):
        r"""int: """
        return self._ptr[0].pixelMapping

    @pixel_mapping.setter
    def pixel_mapping(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        self._ptr[0].pixelMapping = val

    @property
    def stride(self):
        r"""~_numpy.uint32: (array of length 8)."""
        cdef _cyb_MemoryHolder buf = _cyb_MemoryHolder(
            <intptr_t>(&(self._ptr[0].stride)),
            sizeof(uint32_t) * 8,
            self._readonly,
            (self, self._owner),
        )
        return _numpy.frombuffer(buf, dtype=_numpy.uint32)

    @stride.setter
    def stride(self, val):
        if self._readonly:
            raise ValueError("This ModuleTensorDescriptor instance is read-only")
        if len(val) != 8:
            raise ValueError(f"Expected length { 8 } for field stride, got {len(val)}")
        cdef _cyb_view.array arr = _cyb_view.array(shape=(8,), itemsize=sizeof(uint32_t), format="I", mode="c")
        arr[:] = _numpy.asarray(val, dtype=_numpy.uint32)
        _cyb_memcpy(<void *>(&(self._ptr[0].stride)), <void *>(arr.data), sizeof(uint32_t) * len(val))

    @staticmethod
    def from_buffer(buffer):
        r"""Create an ModuleTensorDescriptor instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaModuleTensorDescriptor), ModuleTensorDescriptor)

    @staticmethod
    def from_data(data):
        r"""Create an ModuleTensorDescriptor instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `module_tensor_descriptor_dtype` holding the data.
        """
        return _cyb_from_data(data, "module_tensor_descriptor_dtype", module_tensor_descriptor_dtype, ModuleTensorDescriptor)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an ModuleTensorDescriptor instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef ModuleTensorDescriptor obj = ModuleTensorDescriptor.__new__(ModuleTensorDescriptor)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaModuleTensorDescriptor))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaModuleTensorDescriptor *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, ModuleTensorDescriptor):
            obj._owner = (owner, (<ModuleTensorDescriptor>owner)._owner)
        return obj


cdef _get_fence_dtype_offsets():
    cdef CudlaFence *pod = <CudlaFence *>_cyb_calloc(1, sizeof(CudlaFence))
    if pod == NULL:
        raise MemoryError("Error allocating CudlaFence")
    try:
        return _numpy.dtype({
            'names': ['fence', 'type'],
            'formats': [_numpy.intp, _numpy.int32],
            'offsets': [
                (<intptr_t>&(pod.fence)) - (<intptr_t>pod),
                (<intptr_t>&(pod.type)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(CudlaFence),
        })
    finally:
        _cyb_free(pod)

fence_dtype = _get_fence_dtype_offsets()

cdef class Fence:
    r"""Empty-initialize an instance of `CudlaFence`.


    .. seealso:: `CudlaFence`
    """
    cdef:
        CudlaFence _data
        CudlaFence *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.Fence object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Fence other_
        if not isinstance(other, Fence):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(CudlaFence)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(CudlaFence), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(CudlaFence))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This Fence instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(CudlaFence):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(CudlaFence), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(CudlaFence))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def fence(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].fence)

    @fence.setter
    def fence(self, val):
        if self._readonly:
            raise ValueError("This Fence instance is read-only")
        self._ptr[0].fence = <void *><intptr_t>val

    @property
    def type(self):
        r"""int: """
        return <int>(self._ptr[0].type)

    @type.setter
    def type(self, val):
        if self._readonly:
            raise ValueError("This Fence instance is read-only")
        self._ptr[0].type = <cudlaFenceType><int>val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an Fence instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(CudlaFence), Fence)

    @staticmethod
    def from_data(data):
        r"""Create an Fence instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `fence_dtype` holding the data.
        """
        return _cyb_from_data(data, "fence_dtype", fence_dtype, Fence)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an Fence instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Fence obj = Fence.__new__(Fence)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(CudlaFence))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <CudlaFence *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, Fence):
            obj._owner = (owner, (<Fence>owner)._owner)
        return obj


cdef _get_dev_attribute_dtype_offsets():
    cdef cudlaDevAttribute *pod = <cudlaDevAttribute *>_cyb_calloc(1, sizeof(cudlaDevAttribute))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaDevAttribute")
    try:
        return _numpy.dtype({
            'names': ['unified_addressing_supported', 'device_version'],
            'formats': [_numpy.uint8, _numpy.uint32],
            'offsets': [
                (<intptr_t>&(pod.unifiedAddressingSupported)) - (<intptr_t>pod),
                (<intptr_t>&(pod.deviceVersion)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaDevAttribute),
        })
    finally:
        _cyb_free(pod)

dev_attribute_dtype = _get_dev_attribute_dtype_offsets()

cdef class DevAttribute:
    r"""Empty-initialize an instance of `cudlaDevAttribute`.


    .. seealso:: `cudlaDevAttribute`
    """
    cdef:
        cudlaDevAttribute _data
        cudlaDevAttribute *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.DevAttribute object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef DevAttribute other_
        if not isinstance(other, DevAttribute):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaDevAttribute)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaDevAttribute), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaDevAttribute))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This DevAttribute instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaDevAttribute):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaDevAttribute), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaDevAttribute))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def unified_addressing_supported(self):
        r"""int: """
        return self._ptr[0].unifiedAddressingSupported

    @unified_addressing_supported.setter
    def unified_addressing_supported(self, val):
        if self._readonly:
            raise ValueError("This DevAttribute instance is read-only")
        self._ptr[0].unifiedAddressingSupported = val

    @property
    def device_version(self):
        r"""int: """
        return self._ptr[0].deviceVersion

    @device_version.setter
    def device_version(self, val):
        if self._readonly:
            raise ValueError("This DevAttribute instance is read-only")
        self._ptr[0].deviceVersion = val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an DevAttribute instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaDevAttribute), DevAttribute)

    @staticmethod
    def from_data(data):
        r"""Create an DevAttribute instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `dev_attribute_dtype` holding the data.
        """
        return _cyb_from_data(data, "dev_attribute_dtype", dev_attribute_dtype, DevAttribute)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an DevAttribute instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef DevAttribute obj = DevAttribute.__new__(DevAttribute)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaDevAttribute))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaDevAttribute *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, DevAttribute):
            obj._owner = (owner, (<DevAttribute>owner)._owner)
        return obj


cdef _get_module_attribute_dtype_offsets():
    cdef cudlaModuleAttribute *pod = <cudlaModuleAttribute *>_cyb_calloc(1, sizeof(cudlaModuleAttribute))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaModuleAttribute")
    try:
        return _numpy.dtype({
            'names': ['num_input_tensors', 'num_output_tensors', 'input_tensor_desc', 'output_tensor_desc'],
            'formats': [_numpy.uint32, _numpy.uint32, _numpy.intp, _numpy.intp],
            'offsets': [
                (<intptr_t>&(pod.numInputTensors)) - (<intptr_t>pod),
                (<intptr_t>&(pod.numOutputTensors)) - (<intptr_t>pod),
                (<intptr_t>&(pod.inputTensorDesc)) - (<intptr_t>pod),
                (<intptr_t>&(pod.outputTensorDesc)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaModuleAttribute),
        })
    finally:
        _cyb_free(pod)

module_attribute_dtype = _get_module_attribute_dtype_offsets()

cdef class ModuleAttribute:
    r"""Empty-initialize an instance of `cudlaModuleAttribute`.


    .. seealso:: `cudlaModuleAttribute`
    """
    cdef:
        cudlaModuleAttribute _data
        cudlaModuleAttribute *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.ModuleAttribute object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef ModuleAttribute other_
        if not isinstance(other, ModuleAttribute):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaModuleAttribute)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaModuleAttribute), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaModuleAttribute))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This ModuleAttribute instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaModuleAttribute):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaModuleAttribute), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaModuleAttribute))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def num_input_tensors(self):
        r"""int: """
        return self._ptr[0].numInputTensors

    @num_input_tensors.setter
    def num_input_tensors(self, val):
        if self._readonly:
            raise ValueError("This ModuleAttribute instance is read-only")
        self._ptr[0].numInputTensors = val

    @property
    def num_output_tensors(self):
        r"""int: """
        return self._ptr[0].numOutputTensors

    @num_output_tensors.setter
    def num_output_tensors(self, val):
        if self._readonly:
            raise ValueError("This ModuleAttribute instance is read-only")
        self._ptr[0].numOutputTensors = val

    @property
    def input_tensor_desc(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].inputTensorDesc)

    @input_tensor_desc.setter
    def input_tensor_desc(self, val):
        if self._readonly:
            raise ValueError("This ModuleAttribute instance is read-only")
        self._ptr[0].inputTensorDesc = <cudlaModuleTensorDescriptor*><intptr_t>val

    @property
    def output_tensor_desc(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].outputTensorDesc)

    @output_tensor_desc.setter
    def output_tensor_desc(self, val):
        if self._readonly:
            raise ValueError("This ModuleAttribute instance is read-only")
        self._ptr[0].outputTensorDesc = <cudlaModuleTensorDescriptor*><intptr_t>val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an ModuleAttribute instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaModuleAttribute), ModuleAttribute)

    @staticmethod
    def from_data(data):
        r"""Create an ModuleAttribute instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `module_attribute_dtype` holding the data.
        """
        return _cyb_from_data(data, "module_attribute_dtype", module_attribute_dtype, ModuleAttribute)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an ModuleAttribute instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef ModuleAttribute obj = ModuleAttribute.__new__(ModuleAttribute)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaModuleAttribute))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaModuleAttribute *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, ModuleAttribute):
            obj._owner = (owner, (<ModuleAttribute>owner)._owner)
        return obj


cdef _get_wait_events_dtype_offsets():
    cdef cudlaWaitEvents *pod = <cudlaWaitEvents *>_cyb_calloc(1, sizeof(cudlaWaitEvents))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaWaitEvents")
    try:
        return _numpy.dtype({
            'names': ['pre_fences', 'num_events'],
            'formats': [_numpy.intp, _numpy.uint32],
            'offsets': [
                (<intptr_t>&(pod.preFences)) - (<intptr_t>pod),
                (<intptr_t>&(pod.numEvents)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaWaitEvents),
        })
    finally:
        _cyb_free(pod)

wait_events_dtype = _get_wait_events_dtype_offsets()

cdef class WaitEvents:
    r"""Empty-initialize an instance of `cudlaWaitEvents`.


    .. seealso:: `cudlaWaitEvents`
    """
    cdef:
        cudlaWaitEvents _data
        cudlaWaitEvents *_ptr
        object _owner
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False
        self._refs = {}

    def __repr__(self):
        return f"<{__name__}.WaitEvents object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef WaitEvents other_
        if not isinstance(other, WaitEvents):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaWaitEvents)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaWaitEvents), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaWaitEvents))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        cdef bint detaching = self._ptr != &self._data
        if key == 0:
            if self._readonly:
                raise ValueError("This WaitEvents instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaWaitEvents):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaWaitEvents), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaWaitEvents))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                if detaching:
                    self._refs = dict(self._refs)
                if isinstance(val, WaitEvents):
                    src_refs = (<WaitEvents>val)._refs
                    if src_refs is None:
                        self._refs["<source owner>"] = (<WaitEvents>val)._owner
                    else:
                        self._refs.update(src_refs)
                        self._refs["<source owner>"] = ((<WaitEvents>val)._owner, src_refs.get("<source owner>"))
                else:
                    self._refs.pop("<source owner>", None)
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def pre_fences(self):
        r"""int: """
        if self._ptr[0].preFences == NULL or self._ptr[0].numEvents == 0:
            return []
        return Fence.from_ptr(
            <intptr_t>(self._ptr[0].preFences),
            self._ptr[0].numEvents,
            owner=(self, self._refs.get("pre_fences"), self._refs.get("<source owner>"), self._owner),
            readonly=self._readonly
        )

    @pre_fences.setter
    def pre_fences(self, val):
        if self._readonly:
            raise ValueError("This WaitEvents instance is read-only")
        cdef Fence arr = val
        self._ptr[0].preFences = <CudlaFence*><intptr_t>(arr._get_ptr())
        self._ptr[0].numEvents = len(arr)
        self._refs["pre_fences"] = arr

    @staticmethod
    def from_buffer(buffer):
        r"""Create an WaitEvents instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaWaitEvents), WaitEvents)

    @staticmethod
    def from_data(data):
        r"""Create an WaitEvents instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `wait_events_dtype` holding the data.
        """
        return _cyb_from_data(data, "wait_events_dtype", wait_events_dtype, WaitEvents)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an WaitEvents instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef WaitEvents obj = WaitEvents.__new__(WaitEvents)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaWaitEvents))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaWaitEvents *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, WaitEvents):
            obj._owner = (owner, (<WaitEvents>owner)._owner)
        if isinstance(owner, WaitEvents) and <intptr_t>(<WaitEvents>owner)._ptr == ptr:
            if (<WaitEvents>owner)._refs is None:
                (<WaitEvents>owner)._refs = {}
            obj._refs = (<WaitEvents>owner)._refs
        else:
            obj._refs = {}
        return obj


cdef _get_signal_events_dtype_offsets():
    cdef cudlaSignalEvents *pod = <cudlaSignalEvents *>_cyb_calloc(1, sizeof(cudlaSignalEvents))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaSignalEvents")
    try:
        return _numpy.dtype({
            'names': ['dev_ptrs', 'eof_fences', 'num_events'],
            'formats': [_numpy.intp, _numpy.intp, _numpy.uint32],
            'offsets': [
                (<intptr_t>&(pod.devPtrs)) - (<intptr_t>pod),
                (<intptr_t>&(pod.eofFences)) - (<intptr_t>pod),
                (<intptr_t>&(pod.numEvents)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaSignalEvents),
        })
    finally:
        _cyb_free(pod)

signal_events_dtype = _get_signal_events_dtype_offsets()

cdef class SignalEvents:
    r"""Empty-initialize an instance of `cudlaSignalEvents`.


    .. seealso:: `cudlaSignalEvents`
    """
    cdef:
        cudlaSignalEvents _data
        cudlaSignalEvents *_ptr
        object _owner
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False
        self._refs = {}

    def __repr__(self):
        return f"<{__name__}.SignalEvents object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef SignalEvents other_
        if not isinstance(other, SignalEvents):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaSignalEvents)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaSignalEvents), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaSignalEvents))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        cdef bint detaching = self._ptr != &self._data
        if key == 0:
            if self._readonly:
                raise ValueError("This SignalEvents instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaSignalEvents):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaSignalEvents), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaSignalEvents))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                if detaching:
                    self._refs = dict(self._refs)
                if isinstance(val, SignalEvents):
                    src_refs = (<SignalEvents>val)._refs
                    if src_refs is None:
                        self._refs["<source owner>"] = (<SignalEvents>val)._owner
                    else:
                        self._refs.update(src_refs)
                        self._refs["<source owner>"] = ((<SignalEvents>val)._owner, src_refs.get("<source owner>"))
                else:
                    self._refs.pop("<source owner>", None)
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def dev_ptrs(self):
        r"""int: """
        if self._ptr[0].devPtrs == NULL or self._ptr[0].numEvents == 0:
            empty = memoryview(bytearray()).cast("q")
            if self._readonly:
                return empty.toreadonly()
            return empty
        cdef _cyb_MemoryHolder buf = _cyb_MemoryHolder(
            <intptr_t>(self._ptr[0].devPtrs),
            sizeof(intptr_t) * self._ptr[0].numEvents,
            self._readonly,
            (self, self._refs.get("dev_ptrs"), self._refs.get("<source owner>"), self._owner),
        )
        return memoryview(buf).cast("q")

    @dev_ptrs.setter
    def dev_ptrs(self, val):
        if self._readonly:
            raise ValueError("This SignalEvents instance is read-only")
        cdef Py_ssize_t _n = len(val)
        if _n == 0:
            self._ptr[0].numEvents = 0
            return
        cdef bytearray arr = bytearray(_n * sizeof(intptr_t))
        cdef intptr_t* data = <intptr_t*><char*>arr
        cdef Py_ssize_t i
        for i in range(_n):
            data[i] = val[i]
        self._ptr[0].devPtrs = <uint64_t**>data
        self._ptr[0].numEvents = _n
        self._refs["dev_ptrs"] = arr

    @property
    def eof_fences(self):
        r"""int: """
        if self._ptr[0].eofFences == NULL or self._ptr[0].numEvents == 0:
            return []
        return Fence.from_ptr(
            <intptr_t>(self._ptr[0].eofFences),
            self._ptr[0].numEvents,
            owner=(self, self._refs.get("eof_fences"), self._refs.get("<source owner>"), self._owner),
            readonly=self._readonly
        )

    @eof_fences.setter
    def eof_fences(self, val):
        if self._readonly:
            raise ValueError("This SignalEvents instance is read-only")
        cdef Fence arr = val
        self._ptr[0].eofFences = <CudlaFence*><intptr_t>(arr._get_ptr())
        self._ptr[0].numEvents = len(arr)
        self._refs["eof_fences"] = arr

    @staticmethod
    def from_buffer(buffer):
        r"""Create an SignalEvents instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaSignalEvents), SignalEvents)

    @staticmethod
    def from_data(data):
        r"""Create an SignalEvents instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `signal_events_dtype` holding the data.
        """
        return _cyb_from_data(data, "signal_events_dtype", signal_events_dtype, SignalEvents)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an SignalEvents instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef SignalEvents obj = SignalEvents.__new__(SignalEvents)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaSignalEvents))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaSignalEvents *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, SignalEvents):
            obj._owner = (owner, (<SignalEvents>owner)._owner)
        if isinstance(owner, SignalEvents) and <intptr_t>(<SignalEvents>owner)._ptr == ptr:
            if (<SignalEvents>owner)._refs is None:
                (<SignalEvents>owner)._refs = {}
            obj._refs = (<SignalEvents>owner)._refs
        else:
            obj._refs = {}
        return obj


cdef _get_task_dtype_offsets():
    cdef cudlaTask *pod = <cudlaTask *>_cyb_calloc(1, sizeof(cudlaTask))
    if pod == NULL:
        raise MemoryError("Error allocating cudlaTask")
    try:
        return _numpy.dtype({
            'names': ['module_handle', 'output_tensor', 'num_output_tensors', 'num_input_tensors', 'input_tensor', 'wait_events', 'signal_events'],
            'formats': [_numpy.intp, _numpy.intp, _numpy.uint32, _numpy.uint32, _numpy.intp, _numpy.intp, _numpy.intp],
            'offsets': [
                (<intptr_t>&(pod.moduleHandle)) - (<intptr_t>pod),
                (<intptr_t>&(pod.outputTensor)) - (<intptr_t>pod),
                (<intptr_t>&(pod.numOutputTensors)) - (<intptr_t>pod),
                (<intptr_t>&(pod.numInputTensors)) - (<intptr_t>pod),
                (<intptr_t>&(pod.inputTensor)) - (<intptr_t>pod),
                (<intptr_t>&(pod.waitEvents)) - (<intptr_t>pod),
                (<intptr_t>&(pod.signalEvents)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(cudlaTask),
        })
    finally:
        _cyb_free(pod)

task_dtype = _get_task_dtype_offsets()

cdef class Task:
    r"""Empty-initialize an instance of `cudlaTask`.


    .. seealso:: `cudlaTask`
    """
    cdef:
        cudlaTask _data
        cudlaTask *_ptr
        object _owner
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False
        self._refs = {}

    def __repr__(self):
        return f"<{__name__}.Task object at {hex(id(self))}>"

    @property
    def ptr(self):
        r"""Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __index__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Task other_
        if not isinstance(other, Task):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(cudlaTask)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(cudlaTask), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(cudlaTask))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        cdef bint detaching = self._ptr != &self._data
        if key == 0:
            if self._readonly:
                raise ValueError("This Task instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(cudlaTask):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(cudlaTask), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(cudlaTask))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                if detaching:
                    self._refs = dict(self._refs)
                if isinstance(val, Task):
                    src_refs = (<Task>val)._refs
                    if src_refs is None:
                        self._refs["<source owner>"] = (<Task>val)._owner
                    else:
                        self._refs.update(src_refs)
                        self._refs["<source owner>"] = ((<Task>val)._owner, src_refs.get("<source owner>"))
                else:
                    self._refs.pop("<source owner>", None)
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def module_handle(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].moduleHandle)

    @module_handle.setter
    def module_handle(self, val):
        if self._readonly:
            raise ValueError("This Task instance is read-only")
        self._ptr[0].moduleHandle = <cudlaModule><intptr_t>val

    @property
    def output_tensor(self):
        r"""int: """
        if self._ptr[0].outputTensor == NULL or self._ptr[0].numOutputTensors == 0:
            empty = memoryview(bytearray()).cast("q")
            if self._readonly:
                return empty.toreadonly()
            return empty
        cdef _cyb_MemoryHolder buf = _cyb_MemoryHolder(
            <intptr_t>(self._ptr[0].outputTensor),
            sizeof(intptr_t) * self._ptr[0].numOutputTensors,
            self._readonly,
            (self, self._refs.get("output_tensor"), self._refs.get("<source owner>"), self._owner),
        )
        return memoryview(buf).cast("q")

    @output_tensor.setter
    def output_tensor(self, val):
        if self._readonly:
            raise ValueError("This Task instance is read-only")
        cdef Py_ssize_t _n = len(val)
        if _n == 0:
            self._ptr[0].numOutputTensors = 0
            return
        cdef bytearray arr = bytearray(_n * sizeof(intptr_t))
        cdef intptr_t* data = <intptr_t*><char*>arr
        cdef Py_ssize_t i
        for i in range(_n):
            data[i] = val[i]
        self._ptr[0].outputTensor = <uint64_t**>data
        self._ptr[0].numOutputTensors = _n
        self._refs["output_tensor"] = arr

    @property
    def input_tensor(self):
        r"""int: """
        if self._ptr[0].inputTensor == NULL or self._ptr[0].numInputTensors == 0:
            empty = memoryview(bytearray()).cast("q")
            if self._readonly:
                return empty.toreadonly()
            return empty
        cdef _cyb_MemoryHolder buf = _cyb_MemoryHolder(
            <intptr_t>(self._ptr[0].inputTensor),
            sizeof(intptr_t) * self._ptr[0].numInputTensors,
            self._readonly,
            (self, self._refs.get("input_tensor"), self._refs.get("<source owner>"), self._owner),
        )
        return memoryview(buf).cast("q")

    @input_tensor.setter
    def input_tensor(self, val):
        if self._readonly:
            raise ValueError("This Task instance is read-only")
        cdef Py_ssize_t _n = len(val)
        if _n == 0:
            self._ptr[0].numInputTensors = 0
            return
        cdef bytearray arr = bytearray(_n * sizeof(intptr_t))
        cdef intptr_t* data = <intptr_t*><char*>arr
        cdef Py_ssize_t i
        for i in range(_n):
            data[i] = val[i]
        self._ptr[0].inputTensor = <uint64_t**>data
        self._ptr[0].numInputTensors = _n
        self._refs["input_tensor"] = arr

    @property
    def wait_events(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].waitEvents)

    @wait_events.setter
    def wait_events(self, val):
        if self._readonly:
            raise ValueError("This Task instance is read-only")
        self._ptr[0].waitEvents = <cudlaWaitEvents*><intptr_t>val

    @property
    def signal_events(self):
        r"""int: """
        return <intptr_t>(self._ptr[0].signalEvents)

    @signal_events.setter
    def signal_events(self, val):
        if self._readonly:
            raise ValueError("This Task instance is read-only")
        self._ptr[0].signalEvents = <cudlaSignalEvents*><intptr_t>val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an Task instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(cudlaTask), Task)

    @staticmethod
    def from_data(data):
        r"""Create an Task instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `task_dtype` holding the data.
        """
        return _cyb_from_data(data, "task_dtype", task_dtype, Task)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an Task instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Task obj = Task.__new__(Task)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(cudlaTask))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <cudlaTask *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, Task):
            obj._owner = (owner, (<Task>owner)._owner)
        if isinstance(owner, Task) and <intptr_t>(<Task>owner)._ptr == ptr:
            if (<Task>owner)._refs is None:
                (<Task>owner)._refs = {}
            obj._refs = (<Task>owner)._refs
        else:
            obj._refs = {}
        return obj


###############################################################################
# Enum
###############################################################################

class Status(_cyb_FastEnum):
    r"""
    See `cudlaStatus`.
    """
    SUCCESS = cudlaSuccess
    Success = SUCCESS  # backward-compat alias
    ERROR_INVALID_PARAM = cudlaErrorInvalidParam
    ErrorInvalidParam = ERROR_INVALID_PARAM  # backward-compat alias
    ERROR_OUT_OF_RESOURCES = cudlaErrorOutOfResources
    ErrorOutOfResources = ERROR_OUT_OF_RESOURCES  # backward-compat alias
    ERROR_CREATION_FAILED = cudlaErrorCreationFailed
    ErrorCreationFailed = ERROR_CREATION_FAILED  # backward-compat alias
    ERROR_INVALID_ADDRESS = cudlaErrorInvalidAddress
    ErrorInvalidAddress = ERROR_INVALID_ADDRESS  # backward-compat alias
    ERROR_OS = cudlaErrorOs
    ErrorOs = ERROR_OS  # backward-compat alias
    ERROR_CUDA = cudlaErrorCuda
    ErrorCuda = ERROR_CUDA  # backward-compat alias
    ERROR_UMD = cudlaErrorUmd
    ErrorUmd = ERROR_UMD  # backward-compat alias
    ERROR_INVALID_DEVICE = cudlaErrorInvalidDevice
    ErrorInvalidDevice = ERROR_INVALID_DEVICE  # backward-compat alias
    ERROR_INVALID_ATTRIBUTE = cudlaErrorInvalidAttribute
    ErrorInvalidAttribute = ERROR_INVALID_ATTRIBUTE  # backward-compat alias
    ERROR_INCOMPATIBLE_DLA_SW_VERSION = cudlaErrorIncompatibleDlaSWVersion
    ErrorIncompatibleDlaSWVersion = ERROR_INCOMPATIBLE_DLA_SW_VERSION  # backward-compat alias
    ERROR_MEMORY_REGISTERED = cudlaErrorMemoryRegistered
    ErrorMemoryRegistered = ERROR_MEMORY_REGISTERED  # backward-compat alias
    ERROR_INVALID_MODULE = cudlaErrorInvalidModule
    ErrorInvalidModule = ERROR_INVALID_MODULE  # backward-compat alias
    ERROR_UNSUPPORTED_OPERATION = cudlaErrorUnsupportedOperation
    ErrorUnsupportedOperation = ERROR_UNSUPPORTED_OPERATION  # backward-compat alias
    ERROR_NV_SCI = cudlaErrorNvSci
    ErrorNvSci = ERROR_NV_SCI  # backward-compat alias
    ERROR_DRIVER_NOT_FOUND = cudlaErrorDriverNotFound
    ErrorDriverNotFound = ERROR_DRIVER_NOT_FOUND  # backward-compat alias
    ERROR_DLA_ERR_INVALID_INPUT = cudlaErrorDlaErrInvalidInput
    ErrorDlaErrInvalidInput = ERROR_DLA_ERR_INVALID_INPUT  # backward-compat alias
    ERROR_DLA_ERR_INVALID_PRE_ACTION = cudlaErrorDlaErrInvalidPreAction
    ErrorDlaErrInvalidPreAction = ERROR_DLA_ERR_INVALID_PRE_ACTION  # backward-compat alias
    ERROR_DLA_ERR_NO_MEM = cudlaErrorDlaErrNoMem
    ErrorDlaErrNoMem = ERROR_DLA_ERR_NO_MEM  # backward-compat alias
    ERROR_DLA_ERR_PROCESSOR_BUSY = cudlaErrorDlaErrProcessorBusy
    ErrorDlaErrProcessorBusy = ERROR_DLA_ERR_PROCESSOR_BUSY  # backward-compat alias
    ERROR_DLA_ERR_TASK_STATUS_MISMATCH = cudlaErrorDlaErrTaskStatusMismatch
    ErrorDlaErrTaskStatusMismatch = ERROR_DLA_ERR_TASK_STATUS_MISMATCH  # backward-compat alias
    ERROR_DLA_ERR_ENGINE_TIMEOUT = cudlaErrorDlaErrEngineTimeout
    ErrorDlaErrEngineTimeout = ERROR_DLA_ERR_ENGINE_TIMEOUT  # backward-compat alias
    ERROR_DLA_ERR_DATA_MISMATCH = cudlaErrorDlaErrDataMismatch
    ErrorDlaErrDataMismatch = ERROR_DLA_ERR_DATA_MISMATCH  # backward-compat alias
    ERROR_UNKNOWN = cudlaErrorUnknown
    ErrorUnknown = ERROR_UNKNOWN  # backward-compat alias

class Mode(_cyb_FastEnum):
    r"""
    See `cudlaMode`.
    """
    CUDA_DLA = CUDLA_CUDA_DLA
    STANDALONE = CUDLA_STANDALONE

class ModuleAttributeType(_cyb_FastEnum):
    r"""
    See `cudlaModuleAttributeType`.
    """
    NUM_INPUT_TENSORS = CUDLA_NUM_INPUT_TENSORS
    NUM_OUTPUT_TENSORS = CUDLA_NUM_OUTPUT_TENSORS
    INPUT_TENSOR_DESCRIPTORS = CUDLA_INPUT_TENSOR_DESCRIPTORS
    OUTPUT_TENSOR_DESCRIPTORS = CUDLA_OUTPUT_TENSOR_DESCRIPTORS
    NUM_OUTPUT_TASK_STATISTICS = CUDLA_NUM_OUTPUT_TASK_STATISTICS
    OUTPUT_TASK_STATISTICS_DESCRIPTORS = CUDLA_OUTPUT_TASK_STATISTICS_DESCRIPTORS

class FenceType(_cyb_FastEnum):
    r"""
    See `cudlaFenceType`.
    """
    FENCE = CUDLA_NVSCISYNC_FENCE
    NVSCISYNC_FENCE = FENCE  # backward-compat alias
    FENCE_SOF = CUDLA_NVSCISYNC_FENCE_SOF
    NVSCISYNC_FENCE_SOF = FENCE_SOF  # backward-compat alias

class ModuleLoadFlags(_cyb_FastEnum):
    r"""
    See `cudlaModuleLoadFlags`.
    """
    DEFAULT = CUDLA_MODULE_DEFAULT
    MODULE_DEFAULT = DEFAULT  # backward-compat alias
    ENABLE_FAULT_DIAGNOSTICS = CUDLA_MODULE_ENABLE_FAULT_DIAGNOSTICS
    MODULE_ENABLE_FAULT_DIAGNOSTICS = ENABLE_FAULT_DIAGNOSTICS  # backward-compat alias

class SubmissionFlags(_cyb_FastEnum):
    r"""
    See `cudlaSubmissionFlags`.
    """
    NOOP = CUDLA_SUBMIT_NOOP
    SUBMIT_NOOP = NOOP  # backward-compat alias
    SKIP_LOCK_ACQUIRE = CUDLA_SUBMIT_SKIP_LOCK_ACQUIRE
    SUBMIT_SKIP_LOCK_ACQUIRE = SKIP_LOCK_ACQUIRE  # backward-compat alias
    DIAGNOSTICS_TASK = CUDLA_SUBMIT_DIAGNOSTICS_TASK
    SUBMIT_DIAGNOSTICS_TASK = DIAGNOSTICS_TASK  # backward-compat alias

class AccessPermissionFlags(_cyb_FastEnum):
    r"""
    See `cudlaAccessPermissionFlags`.
    """
    READ_WRITE_PERM = CUDLA_READ_WRITE_PERM
    READ_ONLY_PERM = CUDLA_READ_ONLY_PERM
    TASK_STATISTICS = CUDLA_TASK_STATISTICS

class DevAttributeType(_cyb_FastEnum):
    r"""
    See `cudlaDevAttributeType`.
    """
    UNIFIED_ADDRESSING = CUDLA_UNIFIED_ADDRESSING
    DEVICE_VERSION = CUDLA_DEVICE_VERSION

class ScratchMemoryConfig(_cyb_FastEnum):
    r"""
    See `cudlaScratchMemoryConfig`.
    """
    DEFAULT = CUDLA_SCRATCH_MEMORY_DEFAULT
    SCRATCH_MEMORY_DEFAULT = DEFAULT  # backward-compat alias
    SHARED_STATIC = CUDLA_SCRATCH_MEMORY_SHARED_STATIC
    SCRATCH_MEMORY_SHARED_STATIC = SHARED_STATIC  # backward-compat alias
    CONFIG_MAX = CUDLA_SCRATCH_MEMORY_CONFIG_MAX
    MAX = CONFIG_MAX  # backward-compat alias


###############################################################################
# Error handling
###############################################################################

class CudlaError(Exception):

    def __init__(self, status):
        self.status = status
        s = Status(status)
        cdef str err = f"{s.name} ({s.value})"
        super(CudlaError, self).__init__(err)

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != 0:
        raise CudlaError(status)


###############################################################################
# Wrapper functions
###############################################################################

cpdef uint64_t get_version() except? -1:
    cdef uint64_t version
    _cyb_memset(&version, 0, sizeof(version))
    with nogil:
        __status__ = cudlaGetVersion(&version)
    check_status(__status__)
    return version


cpdef uint64_t device_get_count() except? -1:
    cdef uint64_t p_num_devices
    _cyb_memset(&p_num_devices, 0, sizeof(p_num_devices))
    with nogil:
        __status__ = cudlaDeviceGetCount(&p_num_devices)
    check_status(__status__)
    return p_num_devices


cpdef intptr_t create_device(uint64_t device, uint32_t flags) except *:
    cdef DevHandle dev_handle
    _cyb_memset(&dev_handle, 0, sizeof(dev_handle))
    if flags & CUDLA_STANDALONE:
        raise CudlaError(cudlaErrorUnsupportedOperation)
    with nogil:
        __status__ = cudlaCreateDevice(<const uint64_t>device, &dev_handle, <const uint32_t>flags)
    check_status(__status__)
    return <intptr_t>dev_handle


cpdef intptr_t mem_register(intptr_t dev_handle, intptr_t ptr, size_t size, uint32_t flags) except *:
    cdef uint64_t* dev_ptr
    _cyb_memset(&dev_ptr, 0, sizeof(dev_ptr))
    with nogil:
        __status__ = cudlaMemRegister(<const DevHandle>dev_handle, <const uint64_t* const>ptr, <const size_t>size, &dev_ptr, <const uint32_t>flags)
    check_status(__status__)
    return <intptr_t>dev_ptr


cpdef intptr_t module_load_from_memory(intptr_t dev_handle, p_module, size_t module_size, uint32_t flags) except *:
    cdef _cyb_BufferGuard _p_module_guard_ = _cyb_BufferGuard(p_module, module_size, True, True, True)
    cdef void* _p_module_ = _p_module_guard_.ptr
    cdef Module h_module
    _cyb_memset(&h_module, 0, sizeof(h_module))
    with nogil:
        __status__ = cudlaModuleLoadFromMemory(<const DevHandle>dev_handle, <const uint8_t* const>_p_module_, <const size_t>module_size, &h_module, <const uint32_t>flags)
    check_status(__status__)
    return <intptr_t>h_module


cpdef module_unload(intptr_t h_module, uint32_t flags):
    with nogil:
        __status__ = cudlaModuleUnload(<const Module>h_module, <const uint32_t>flags)
    check_status(__status__)


cpdef submit_task(intptr_t dev_handle, ptr_to_tasks, uint32_t num_tasks, intptr_t stream, uint32_t flags):
    cdef intptr_t _ptr_to_tasks_ptr_ = 0 if ptr_to_tasks is None else _cyb_PyNumber_Index(ptr_to_tasks)
    with nogil:
        __status__ = cudlaSubmitTask(<const DevHandle>dev_handle, <const cudlaTask* const>_ptr_to_tasks_ptr_, <const uint32_t>num_tasks, <void* const>stream, <const uint32_t>flags)
    check_status(__status__)


cpdef object device_get_attribute(intptr_t dev_handle, int attrib):
    cdef DevAttribute p_attribute_py = DevAttribute()
    cdef cudlaDevAttribute *p_attribute = <cudlaDevAttribute *><intptr_t>(p_attribute_py._get_ptr())
    with nogil:
        __status__ = cudlaDeviceGetAttribute(<const DevHandle>dev_handle, <const _DevAttributeType>attrib, p_attribute)
    check_status(__status__)
    return p_attribute_py


cpdef mem_unregister(intptr_t dev_handle, intptr_t dev_ptr):
    with nogil:
        __status__ = cudlaMemUnregister(<const DevHandle>dev_handle, <const uint64_t* const>dev_ptr)
    check_status(__status__)


cpdef int get_last_error(intptr_t dev_handle) except? 0:
    cdef int ret
    with nogil:
        ret = <int>cudlaGetLastError(<const DevHandle>dev_handle)
    return ret


cpdef destroy_device(intptr_t dev_handle):
    with nogil:
        __status__ = cudlaDestroyDevice(<const DevHandle>dev_handle)
    check_status(__status__)


cpdef set_task_timeout_in_ms(intptr_t dev_handle, uint32_t timeout):
    with nogil:
        __status__ = cudlaSetTaskTimeoutInMs(<const DevHandle>dev_handle, <const uint32_t>timeout)
    check_status(__status__)


cpdef module_get_attributes(intptr_t h_module, int attr_type):
    r"""Query module attributes, interpreting the cudlaModuleAttribute union
    based on the requested attribute type.

    For count attributes (NUM_INPUT_TENSORS, NUM_OUTPUT_TENSORS,
    NUM_OUTPUT_TASK_STATISTICS), returns an int.

    For descriptor attributes (INPUT_TENSOR_DESCRIPTORS,
    OUTPUT_TENSOR_DESCRIPTORS, OUTPUT_TASK_STATISTICS_DESCRIPTORS),
    returns a list of ModuleTensorDescriptor objects.
    """
    cdef int _attr_type = attr_type
    cdef cudlaModuleAttribute count_attr
    cdef cudlaModuleAttribute num_attr
    cdef cudlaModuleAttribute desc_attr
    cdef uint32_t count
    cdef cudlaModuleTensorDescriptor* desc_buf
    cdef uint32_t i
    cdef int num_attr_type

    if _attr_type == CUDLA_NUM_INPUT_TENSORS or _attr_type == CUDLA_NUM_OUTPUT_TENSORS or _attr_type == CUDLA_NUM_OUTPUT_TASK_STATISTICS:
        with nogil:
            __status__ = cudlaModuleGetAttributes(<const Module>h_module, <const _ModuleAttributeType>_attr_type, &count_attr)
        check_status(__status__)
        return <int>(count_attr.numInputTensors)
    elif _attr_type == CUDLA_INPUT_TENSOR_DESCRIPTORS or _attr_type == CUDLA_OUTPUT_TENSOR_DESCRIPTORS or _attr_type == CUDLA_OUTPUT_TASK_STATISTICS_DESCRIPTORS:
        if _attr_type == CUDLA_INPUT_TENSOR_DESCRIPTORS:
            num_attr_type = CUDLA_NUM_INPUT_TENSORS
        elif _attr_type == CUDLA_OUTPUT_TENSOR_DESCRIPTORS:
            num_attr_type = CUDLA_NUM_OUTPUT_TENSORS
        else:
            num_attr_type = CUDLA_NUM_OUTPUT_TASK_STATISTICS
        with nogil:
            __status__ = cudlaModuleGetAttributes(<const Module>h_module, <const _ModuleAttributeType>num_attr_type, &num_attr)
        check_status(__status__)
        count = num_attr.numInputTensors
        desc_buf = <cudlaModuleTensorDescriptor*>malloc(count * sizeof(cudlaModuleTensorDescriptor))
        if desc_buf == NULL:
            raise MemoryError("Failed to allocate descriptor buffer")
        try:
            desc_attr.inputTensorDesc = desc_buf
            with nogil:
                __status__ = cudlaModuleGetAttributes(<const Module>h_module, <const _ModuleAttributeType>_attr_type, &desc_attr)
            check_status(__status__)
            result = []
            for i in range(count):
                result.append(ModuleTensorDescriptor.from_ptr(<intptr_t>&desc_buf[i], readonly=True))
            return result
        finally:
            free(desc_buf)
    else:
        raise ValueError(f"Unknown attribute type: {attr_type}")
del _cyb_FastEnum
