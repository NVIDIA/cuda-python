# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cpython.ref cimport PyObject
from cpython.tuple cimport PyTuple_GET_ITEM, PyTuple_GET_SIZE
from libc.stdint cimport (intptr_t,
                          int8_t, int16_t, int32_t, int64_t,
                          uint8_t, uint16_t, uint32_t, uint64_t,)
from libc.string cimport memcpy
from libcpp cimport bool as cpp_bool
from libcpp.complex cimport complex as cpp_complex

import ctypes
from typing import Sequence, Any

import numpy

from cuda.core._memory import Buffer
from cuda.core._memory._buffer cimport Buffer as cyBuffer, Buffer_check_open
from cuda.core._rt cimport as_intptr
from cuda.core._tensor_map import TensorMapDescriptor as _TensorMapDescriptor_py
from cuda.core._tensor_map cimport TensorMapDescriptor
from cuda.core.graph._graph_definition cimport GraphCondition
from cuda.core._utils.cuda_utils import driver
from cuda.bindings cimport cydriver


ctypedef cpp_complex.complex[float] cpp_single_complex
ctypedef cpp_complex.complex[double] cpp_double_complex


# We need an identifier for fp16 for copying scalars on the host. This is a minimal
# implementation borrowed from cuda_fp16.h.
cdef extern from *:
    """
    #include <complex>
    #include <cstddef>
    #include <cstdint>
    #include <cstring>
    #include <vector>

    #if __cplusplus >= 201103L
    #define __CUDA_ALIGN__(n) alignas(n)    /* C++11 kindly gives us a keyword for this */
    #else
    #if defined(__GNUC__)
    #define __CUDA_ALIGN__(n) __attribute__ ((aligned(n)))
    #elif defined(_MSC_VER)
    #define __CUDA_ALIGN__(n) __declspec(align(n))
    #else
    #define __CUDA_ALIGN__(n)
    #endif /* defined(__GNUC__) */
    #endif /* __cplusplus >= 201103L */

    typedef struct __CUDA_ALIGN__(2) {
        /**
         * Storage field contains bits representation of the \p half floating-point number.
         */
        unsigned short x;
    } __half_raw;

    static_assert(sizeof(std::complex<double>) <= sizeof(_ParamSlot),
                  "ParamSlot must fit the largest supported scalar type");
    static_assert(alignof(std::complex<double>) <= alignof(_ParamSlot),
                  "ParamSlot must satisfy the strictest scalar alignment");

    static constexpr size_t _LAUNCH_PARAM_INLINE_CAPACITY = 512;

    struct _LaunchParamBuffers {
        _ParamSlot inline_values[_LAUNCH_PARAM_INLINE_CAPACITY];
        void* inline_ptrs[_LAUNCH_PARAM_INLINE_CAPACITY];
        std::vector<_ParamSlot> overflow_values;
        std::vector<void*> overflow_ptrs;
        bool in_use = false;

        void ensure(size_t n, _ParamSlot** out_values, void*** out_ptrs) {
            if (n <= _LAUNCH_PARAM_INLINE_CAPACITY) {
                *out_values = inline_values;
                *out_ptrs = inline_ptrs;
                return;
            }
            if (overflow_values.size() < n) {
                overflow_values.resize(n);
            }
            if (overflow_ptrs.size() < n) {
                overflow_ptrs.resize(n);
            }
            *out_values = overflow_values.data();
            *out_ptrs = overflow_ptrs.data();
        }
    };

    static thread_local _LaunchParamBuffers _tls_launch_param_buffers;

    static inline Py_ssize_t _pack_primitive_params(
        PyObject* tuple_obj,
        _ParamSlot* values,
        void** ptrs,
        Py_ssize_t start,
        Py_ssize_t n
    ) {
        static_assert(sizeof(intptr_t) == sizeof(Py_ssize_t),
                      "expected pointer-sized Py_ssize_t");
        for (Py_ssize_t i = start; i < n; ++i) {
            PyObject* a = PyTuple_GET_ITEM(tuple_obj, i);
            PyTypeObject* tp = Py_TYPE(a);
            if (tp == &PyLong_Type) {
                Py_ssize_t v = PyLong_AsSsize_t(a);
                if (v == -1 && PyErr_Occurred()) {
                    return -1;
                }
                intptr_t iv = static_cast<intptr_t>(v);
                std::memcpy(values[i].bytes, &iv, sizeof(iv));
                ptrs[i] = values[i].bytes;
            } else if (tp == &PyFloat_Type) {
                double dv = PyFloat_AS_DOUBLE(a);
                std::memcpy(values[i].bytes, &dv, sizeof(dv));
                ptrs[i] = values[i].bytes;
            } else if (tp == &PyBool_Type) {
                bool bv = (a == Py_True);
                std::memcpy(values[i].bytes, &bv, sizeof(bv));
                ptrs[i] = values[i].bytes;
            } else {
                return i;
            }
        }
        return n;
    }
    """
    ctypedef struct __half_raw:
        unsigned short x

    cdef struct _LaunchParamBuffers:
        cpp_bool in_use
        void ensure(size_t n, _ParamSlot** out_values, void*** out_ptrs) except +

    _LaunchParamBuffers _tls_launch_param_buffers
    Py_ssize_t _pack_primitive_params(
        PyObject* tuple_obj,
        _ParamSlot* values,
        void** ptrs,
        Py_ssize_t start,
        Py_ssize_t n,
    ) except -1


ctypedef fused supported_type:
    cpp_bool
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t
    uint64_t
    __half_raw
    float
    double
    intptr_t
    cpp_single_complex
    cpp_double_complex


# cache ctypes/numpy type objects to avoid attribute access
cdef object ctypes_bool = ctypes.c_bool
cdef object ctypes_int8 = ctypes.c_int8
cdef object ctypes_int16 = ctypes.c_int16
cdef object ctypes_int32 = ctypes.c_int32
cdef object ctypes_int64 = ctypes.c_int64
cdef object ctypes_uint8 = ctypes.c_uint8
cdef object ctypes_uint16 = ctypes.c_uint16
cdef object ctypes_uint32 = ctypes.c_uint32
cdef object ctypes_uint64 = ctypes.c_uint64
cdef object ctypes_float = ctypes.c_float
cdef object ctypes_double = ctypes.c_double
cdef object numpy_bool = numpy.bool_
cdef object numpy_int8 = numpy.int8
cdef object numpy_int16 = numpy.int16
cdef object numpy_int32 = numpy.int32
cdef object numpy_int64 = numpy.int64
cdef object numpy_uint8 = numpy.uint8
cdef object numpy_uint16 = numpy.uint16
cdef object numpy_uint32 = numpy.uint32
cdef object numpy_uint64 = numpy.uint64
cdef object numpy_float16 = numpy.float16
cdef object numpy_float32 = numpy.float32
cdef object numpy_float64 = numpy.float64
cdef object numpy_complex64 = numpy.complex64
cdef object numpy_complex128 = numpy.complex128


cdef object tensor_map_descriptor_type = _TensorMapDescriptor_py


# Cython can't infer the overload without at least one input argument with fused type
cdef inline int prepare_arg(
        _ParamSlot* slots,
        void** data_addresses,
        arg,  # important: keep it a Python object and don't cast
        const size_t idx,
        const supported_type* __unused=NULL) except -1:
    cdef supported_type val
    cdef void* ptr = slots[idx].bytes
    # note: this should also work once ctypes has complex support:
    # python/cpython#121248
    if supported_type is cpp_single_complex:
        val = cpp_complex.complex[float](arg.real, arg.imag)
    elif supported_type is cpp_double_complex:
        val = cpp_complex.complex[double](arg.real, arg.imag)
    elif supported_type is __half_raw:
        val.x = <int16_t>(arg.view(numpy_int16))
    else:
        val = <supported_type>(arg)
    memcpy(ptr, &val, sizeof(supported_type))
    data_addresses[idx] = ptr
    return 0


cdef inline int prepare_tensor_map_arg(
        void** data_addresses,
        TensorMapDescriptor arg,
        const size_t idx) except -1:
    # cuLaunchKernel copies argument bytes during launch, so a TensorMap
    # descriptor can point directly at its internal CUtensorMap storage.
    data_addresses[idx] = arg._get_data_ptr()
    return 0


cdef inline int prepare_ctypes_arg(
        _ParamSlot* slots,
        void** data_addresses,
        arg,
        const size_t idx) except -1:
    cdef object arg_type = type(arg)
    if arg_type is ctypes_bool:
        return prepare_arg[cpp_bool](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int8:
        return prepare_arg[int8_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int16:
        return prepare_arg[int16_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int32:
        return prepare_arg[int32_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int64:
        return prepare_arg[int64_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint8:
        return prepare_arg[uint8_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint16:
        return prepare_arg[uint16_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint32:
        return prepare_arg[uint32_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint64:
        return prepare_arg[uint64_t](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_float:
        return prepare_arg[float](slots, data_addresses, arg.value, idx)
    elif arg_type is ctypes_double:
        return prepare_arg[double](slots, data_addresses, arg.value, idx)
    else:
        # If no exact types are found, fallback to slower `isinstance` check
        if isinstance(arg, ctypes_bool):
            return prepare_arg[cpp_bool](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int8):
            return prepare_arg[int8_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int16):
            return prepare_arg[int16_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int32):
            return prepare_arg[int32_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int64):
            return prepare_arg[int64_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint8):
            return prepare_arg[uint8_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint16):
            return prepare_arg[uint16_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint32):
            return prepare_arg[uint32_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint64):
            return prepare_arg[uint64_t](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_float):
            return prepare_arg[float](slots, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_double):
            return prepare_arg[double](slots, data_addresses, arg.value, idx)
        else:
            return 1


cdef inline int prepare_numpy_arg(
        _ParamSlot* slots,
        void** data_addresses,
        arg,
        const size_t idx) except -1:
    cdef object arg_type = type(arg)
    if arg_type is numpy_int32:
        return prepare_arg[int32_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_int64:
        return prepare_arg[int64_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_float32:
        return prepare_arg[float](slots, data_addresses, arg, idx)
    elif arg_type is numpy_float64:
        return prepare_arg[double](slots, data_addresses, arg, idx)
    elif arg_type is numpy_uint64:
        return prepare_arg[uint64_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_uint32:
        return prepare_arg[uint32_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_bool:
        return prepare_arg[cpp_bool](slots, data_addresses, arg, idx)
    elif arg_type is numpy_int8:
        return prepare_arg[int8_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_int16:
        return prepare_arg[int16_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_uint8:
        return prepare_arg[uint8_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_uint16:
        return prepare_arg[uint16_t](slots, data_addresses, arg, idx)
    elif arg_type is numpy_float16:
        return prepare_arg[__half_raw](slots, data_addresses, arg, idx)
    elif arg_type is numpy_complex64:
        return prepare_arg[cpp_single_complex](slots, data_addresses, arg, idx)
    elif arg_type is numpy_complex128:
        return prepare_arg[cpp_double_complex](slots, data_addresses, arg, idx)
    else:
        # If no exact types are found, fallback to slower `isinstance` check
        if isinstance(arg, numpy_bool):
            return prepare_arg[cpp_bool](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int8):
            return prepare_arg[int8_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int16):
            return prepare_arg[int16_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int32):
            return prepare_arg[int32_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int64):
            return prepare_arg[int64_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint8):
            return prepare_arg[uint8_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint16):
            return prepare_arg[uint16_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint32):
            return prepare_arg[uint32_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint64):
            return prepare_arg[uint64_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_float16):
            return prepare_arg[__half_raw](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_float32):
            return prepare_arg[float](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_float64):
            return prepare_arg[double](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_complex64):
            return prepare_arg[cpp_single_complex](slots, data_addresses, arg, idx)
        elif isinstance(arg, numpy_complex128):
            return prepare_arg[cpp_double_complex](slots, data_addresses, arg, idx)
        else:
            return 1


cdef inline int _pack_arg(
        _ParamSlot* slots,
        void** data_addresses,
        arg,
        const size_t idx) except -1:
    cdef object arg_type = type(arg)
    cdef int not_prepared
    cdef intptr_t buf_ptr
    cdef object handle

    if arg_type is Buffer:
        Buffer_check_open(<cyBuffer>arg)
        buf_ptr = as_intptr((<cyBuffer>arg)._h_ptr)
        memcpy(slots[idx].bytes, &buf_ptr, sizeof(intptr_t))
        data_addresses[idx] = slots[idx].bytes
        return 0
    elif arg_type is bool:
        return prepare_arg[cpp_bool](slots, data_addresses, arg, idx)
    elif arg_type is int:
        # Here's the dilemma: We want to have a fast path to pass in Python
        # integers as pointer addresses, but one could also (mistakenly) pass
        # it with the intention of passing a scalar integer. It's a mistake
        # because a Python int is ambiguous (arbitrary width). Our judgement
        # call here is to treat it as a pointer address, without any warning!
        return prepare_arg[intptr_t](slots, data_addresses, arg, idx)
    elif arg_type is float:
        return prepare_arg[double](slots, data_addresses, arg, idx)
    elif arg_type is complex:
        return prepare_arg[cpp_double_complex](slots, data_addresses, arg, idx)
    elif arg_type is tensor_map_descriptor_type:
        return prepare_tensor_map_arg(data_addresses, <TensorMapDescriptor>arg, idx)

    not_prepared = prepare_numpy_arg(slots, data_addresses, arg, idx)
    if not_prepared:
        not_prepared = prepare_ctypes_arg(slots, data_addresses, arg, idx)
    if not_prepared:
        # TODO: revisit this treatment if we decide to cythonize cuda.core
        if arg_type is driver.CUgraphConditionalHandle:
            return prepare_arg[cydriver.CUgraphConditionalHandle](
                slots, data_addresses, <intptr_t>int(arg), idx
            )
        elif arg_type is GraphCondition:
            return prepare_arg[cydriver.CUgraphConditionalHandle](
                slots,
                data_addresses,
                <intptr_t><unsigned long long>(<GraphCondition>arg)._c_handle,
                idx,
            )
        # If no exact types are found, fallback to slower `isinstance` check
        elif isinstance(arg, Buffer):
            Buffer_check_open(<cyBuffer>arg)
            handle = arg.handle
            if isinstance(handle, int):
                return prepare_arg[intptr_t](slots, data_addresses, handle, idx)
            else:
                data_addresses[idx] = <void*><intptr_t>(handle.getPtr())
                return 0
        elif isinstance(arg, bool):
            return prepare_arg[cpp_bool](slots, data_addresses, arg, idx)
        elif isinstance(arg, int):
            return prepare_arg[intptr_t](slots, data_addresses, arg, idx)
        elif isinstance(arg, float):
            return prepare_arg[double](slots, data_addresses, arg, idx)
        elif isinstance(arg, complex):
            return prepare_arg[cpp_double_complex](slots, data_addresses, arg, idx)
        elif isinstance(arg, driver.CUgraphConditionalHandle):
            return prepare_arg[cydriver.CUgraphConditionalHandle](
                slots, data_addresses, arg, idx
            )
        elif isinstance(arg, GraphCondition):
            return prepare_arg[cydriver.CUgraphConditionalHandle](
                slots,
                data_addresses,
                <intptr_t><unsigned long long>(<GraphCondition>arg)._c_handle,
                idx,
            )
        # TODO: support ctypes/numpy struct
        raise TypeError("the argument is of unsupported type: " + str(type(arg)))
    return 0


cdef bint try_pack_launch_params(tuple kernel_args, void*** out_ptrs) except -1:
    """Pack *kernel_args* into the thread-local launch parameter buffers.

    Uses inline storage for up to 512 arguments and grows reusable overflow
    vectors on demand for wider kernels.

    Returns True when the thread-local buffers were acquired and populated
    (caller must call ``release_launch_param_buffers()`` in a ``finally`` block
    after the driver call returns). Returns False when the buffers cannot be
    used (empty args, or a reentrant call on the same thread), in which case
    the caller falls back to an owned ``ParamHolder``.
    """
    cdef Py_ssize_t n_args = PyTuple_GET_SIZE(kernel_args)
    if n_args == 0:
        out_ptrs[0] = NULL
        return False
    if _tls_launch_param_buffers.in_use:
        return False

    cdef _ParamSlot* values = NULL
    cdef void** ptrs = NULL
    _tls_launch_param_buffers.ensure(<size_t>n_args, &values, &ptrs)

    cdef Py_ssize_t i = 0
    _tls_launch_param_buffers.in_use = True
    try:
        while i < n_args:
            i = _pack_primitive_params(<PyObject*>kernel_args, values, ptrs, i, n_args)
            if i < n_args:
                _pack_arg(values, ptrs, <object>PyTuple_GET_ITEM(kernel_args, i), i)
                i += 1
    except BaseException:
        _tls_launch_param_buffers.in_use = False
        raise
    out_ptrs[0] = ptrs
    return True


cdef void release_launch_param_buffers() noexcept nogil:
    _tls_launch_param_buffers.in_use = False


cdef class ParamHolder:

    def __init__(self, kernel_args: Sequence[Any]) -> None:
        cdef size_t n_args = len(kernel_args)
        if n_args == 0:
            self.ptr = 0
            return

        cdef size_t i
        self.data.resize(n_args)
        self.data_addresses.resize(n_args)
        cdef _ParamSlot* slots = self.data.data()
        cdef void** addrs = self.data_addresses.data()
        for i, arg in enumerate(kernel_args):
            _pack_arg(slots, addrs, arg, i)

        self.kernel_args = kernel_args
        self.ptr = <intptr_t>addrs
