# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

cimport cpython
from libc.stdint cimport intptr_t
from libcpp.utility cimport move
from cython.operator cimport dereference as deref

cdef extern from *:
    """
    #if defined(__clang__)
        #define _COMPILER_VERSION ("Clang " __clang_version__)
    #elif defined(__GNUC__) || defined(__GNUG__)
        #define _COMPILER_VERSION ("GCC " __VERSION__)
    #elif defined(_MSC_VER)
        #define _COMPILER_VERSION ("MSVC " Py_STRINGIFY(_MSC_VER))
    #else
        #define _COMPILER_VERSION ("Unknown Compiler")
    #endif
    """
    cdef char *_COMPILER_VERSION


cpdef str get_c_compiler():
    """
    Returns a string describing the C compiler used to build cuda.bindings
    """
    return _COMPILER_VERSION.decode()


cdef bint is_nested_sequence(data):
    if not cpython.PySequence_Check(data):
        return False
    else:
        for i in data:
            if not cpython.PySequence_Check(i):
                return False
        else:
            return True


cdef void* get_buffer_pointer(buf, Py_ssize_t size, readonly=True) except*:
    """The caller must ensure ``buf`` is alive when the returned pointer is in use."""
    cdef void* bufPtr
    cdef int flags = cpython.PyBUF_ANY_CONTIGUOUS
    if not readonly:
        flags |= cpython.PyBUF_WRITABLE
    cdef int status = -1
    cdef cpython.Py_buffer view

    if isinstance(buf, int):
        bufPtr = <void*><intptr_t>buf
    else:  # try buffer protocol
        try:
            status = cpython.PyObject_GetBuffer(buf, &view, flags)
            # when the caller does not provide a size, it is set to -1 at generate-time by cybind
            if size != -1:
                assert view.len == size
            assert view.ndim == 1
        except Exception as e:
            adj = "writable " if not readonly else ""
            raise ValueError(
                 "buf must be either a Python int representing the pointer "
                f"address to a valid buffer, or a 1D contiguous {adj}"
                 "buffer, of size bytes") from e
        else:
            bufPtr = view.buf
        finally:
            if status == 0:
                cpython.PyBuffer_Release(&view)

    return bufPtr


cdef int acquire_contiguous_buffer(object obj, Py_buffer* view) except -1:
    """Acquire a buffer view of `obj`, copying `obj` to a C-contiguous array if it is not contiguous.

    The view holds a reference to the object that it exports (the copy included), so the caller only has to
    release it with `PyBuffer_Release`. If this raises, no view has been acquired.

    Only use this for buffers that are read: a copy made for a non-contiguous `obj` is not written back, so
    writes through the view would be lost. Objects that do not support the buffer protocol (e.g. a list)
    raise `TypeError` rather than being converted.
    """
    try:
        cpython.PyObject_GetBuffer(obj, view, cpython.PyBUF_ANY_CONTIGUOUS)
    except (BufferError, ValueError):
        # Imported lazily: numpy is not a build-time dependency of consumers such as cuda.core
        import numpy as _numpy
        cpython.PyObject_GetBuffer(_numpy.ascontiguousarray(obj), view, cpython.PyBUF_ANY_CONTIGUOUS)
    return 0


# Cython can't infer the ResT overload when it is wrapped in nullable_unique_ptr,
# so we need a dummy (__unused) input argument to help it
cdef int get_resource_ptr(nullable_unique_ptr[vector[ResT]] &in_out_ptr, object obj, ResT* __unused) except 1:
    if cpython.PySequence_Check(obj):
        vec = new vector[ResT](len(obj))
        # set the ownership immediately to avoid leaking the `vec` memory in
        # case of exception in the following loop
        in_out_ptr.reset(vec, True)
        for i in range(len(obj)):
            deref(vec)[i] = obj[i]
    elif obj is None:
        in_out_ptr.reset(NULL, False)
    else:
        in_out_ptr.reset(<vector[ResT]*><intptr_t>obj, False)
    return 0


cdef int get_resource_ptrs(nullable_unique_ptr[ vector[PtrT*] ] &in_out_ptr, object obj, PtrT* __unused) except 1:
    if cpython.PySequence_Check(obj):
        vec = new vector[PtrT*](len(obj))
        # set the ownership immediately to avoid leaking the `vec` memory in
        # case of exception in the following loop
        in_out_ptr.reset(vec, True)
        for i in range(len(obj)):
            # `PyNumber_Index` (`__index__`) since the elements may be NumPy integers, which the cast does not accept,
            # and unlike `int()` it rejects floats and strings
            deref(vec)[i] = <PtrT*><intptr_t>cpython.PyNumber_Index(obj[i])
    elif obj is None:
        in_out_ptr.reset(NULL, False)
    else:
        in_out_ptr.reset(<vector[PtrT*]*><intptr_t>obj, False)
    return 0


cdef int get_nested_resource_ptr(nested_resource[ResT] &in_out_ptr, object obj, ResT* __unused) except 1:
    cdef nullable_unique_ptr[ vector[intptr_t] ] nested_ptr
    cdef nullable_unique_ptr[ vector[vector[ResT]] ] nested_res_ptr
    cdef vector[intptr_t]* nested_vec = NULL
    cdef vector[vector[ResT]]* nested_res_vec = NULL
    cdef size_t i = 0, length = 0

    if is_nested_sequence(obj):
        length = len(obj)
        nested_res_vec = new vector[vector[ResT]](length)
        nested_vec = new vector[intptr_t](length)
        # set the ownership immediately to avoid leaking memory in case of
        # exception in the following loop
        nested_res_ptr.reset(nested_res_vec, True)
        nested_ptr.reset(nested_vec, True)
        for i, obj_i in enumerate(obj):
            if ResT is char:
                if isinstance(obj_i, str):
                    obj_i_bytes = obj_i.encode("utf-8")
                elif isinstance(obj_i, bytes):
                    obj_i_bytes = obj_i
                else:
                    raise TypeError(
                        f"Expected str or bytes, got {type(obj_i).__name__}")
                str_len = <size_t>(len(obj_i_bytes)) + 1  # including null termination
                deref(nested_res_vec)[i].resize(str_len)
                obj_i_ptr = <char*>(obj_i_bytes)
                # cast to size_t explicitly to work around a potentially Cython bug
                deref(nested_res_vec)[i].assign(obj_i_ptr, obj_i_ptr + <size_t>str_len)
            else:
                deref(nested_res_vec)[i] = obj_i
            deref(nested_vec)[i] = <intptr_t>(deref(nested_res_vec)[i].data())
    elif cpython.PySequence_Check(obj):
        length = len(obj)
        nested_vec = new vector[intptr_t](length)
        nested_ptr.reset(nested_vec, True)
        for i, addr_obj in enumerate(obj):
            deref(nested_vec)[i] = <intptr_t>cpython.PyNumber_Index(addr_obj)
        nested_res_ptr.reset(NULL, False)
    elif obj is None:
        nested_res_ptr.reset(NULL, False)
        nested_ptr.reset(NULL, False)
    else:
        # obj is an int (ResT**)
        nested_res_ptr.reset(NULL, False)
        nested_ptr.reset(<vector[intptr_t]*><intptr_t>obj, False)

    in_out_ptr.ptrs = move(nested_ptr)
    in_out_ptr.nested_resource_ptr = move(nested_res_ptr)
    return 0


class FunctionNotFoundError(RuntimeError): pass

class NotSupportedError(RuntimeError): pass
