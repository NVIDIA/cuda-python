# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from libc.stdint cimport (intptr_t,
                          int8_t, int16_t, int32_t, int64_t,
                          uint8_t, uint16_t, uint32_t, uint64_t,)
from libc.string cimport memcpy
from libcpp cimport bool as cpp_bool
from libcpp.complex cimport complex as cpp_complex
from libcpp cimport vector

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
    """
    ctypedef struct __half_raw:
        unsigned short x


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
cdef object numpy_generic = numpy.generic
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
        vector.vector[ScalarSlot]& data,
        vector.vector[void*]& data_addresses,
        arg,  # important: keep it a Python object and don't cast
        const size_t idx,
        const supported_type* __unused=NULL) except -1:
    cdef supported_type value
    if sizeof(value) > sizeof(ScalarSlot):
        raise RuntimeError("Kernel argument exceeds scalar storage size")
    # note: this should also work once ctypes has complex support:
    # python/cpython#121248
    if supported_type is cpp_single_complex:
        value = cpp_complex.complex[float](arg.real, arg.imag)
    elif supported_type is cpp_double_complex:
        value = cpp_complex.complex[double](arg.real, arg.imag)
    elif supported_type is __half_raw:
        value.x = <int16_t>(arg.view(numpy_int16))
    else:
        value = <supported_type>(arg)
    memcpy(&data[idx], &value, sizeof(value))
    data_addresses[idx] = &data[idx]
    return 0


cdef inline int prepare_tensor_map_arg(
        vector.vector[void*]& data_addresses,
        TensorMapDescriptor arg,
        const size_t idx) except -1:
    # cuLaunchKernel copies argument bytes during launch, so a TensorMap
    # descriptor can point directly at its internal CUtensorMap storage.
    data_addresses[idx] = arg._get_data_ptr()
    return 0


cdef inline int prepare_ctypes_arg(
        vector.vector[ScalarSlot]& data,
        vector.vector[void*]& data_addresses,
        arg,
        const size_t idx) except -1:
    cdef object arg_type = type(arg)
    if arg_type is ctypes_bool:
        return prepare_arg[cpp_bool](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int8:
        return prepare_arg[int8_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int16:
        return prepare_arg[int16_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int32:
        return prepare_arg[int32_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_int64:
        return prepare_arg[int64_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint8:
        return prepare_arg[uint8_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint16:
        return prepare_arg[uint16_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint32:
        return prepare_arg[uint32_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_uint64:
        return prepare_arg[uint64_t](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_float:
        return prepare_arg[float](data, data_addresses, arg.value, idx)
    elif arg_type is ctypes_double:
        return prepare_arg[double](data, data_addresses, arg.value, idx)
    else:
        # If no exact types are found, fallback to slower `isinstance` check
        if isinstance(arg, ctypes_bool):
            return prepare_arg[cpp_bool](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int8):
            return prepare_arg[int8_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int16):
            return prepare_arg[int16_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int32):
            return prepare_arg[int32_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_int64):
            return prepare_arg[int64_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint8):
            return prepare_arg[uint8_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint16):
            return prepare_arg[uint16_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint32):
            return prepare_arg[uint32_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_uint64):
            return prepare_arg[uint64_t](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_float):
            return prepare_arg[float](data, data_addresses, arg.value, idx)
        elif isinstance(arg, ctypes_double):
            return prepare_arg[double](data, data_addresses, arg.value, idx)
        else:
            return 1


cdef inline int prepare_numpy_arg(
        vector.vector[ScalarSlot]& data,
        vector.vector[void*]& data_addresses,
        arg,
        const size_t idx) except -1:
    cdef object arg_type = type(arg)
    if arg_type is numpy_bool:
        return prepare_arg[cpp_bool](data, data_addresses, arg, idx)
    elif arg_type is numpy_int8:
        return prepare_arg[int8_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_int16:
        return prepare_arg[int16_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_int32:
        return prepare_arg[int32_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_int64:
        return prepare_arg[int64_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_uint8:
        return prepare_arg[uint8_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_uint16:
        return prepare_arg[uint16_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_uint32:
        return prepare_arg[uint32_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_uint64:
        return prepare_arg[uint64_t](data, data_addresses, arg, idx)
    elif arg_type is numpy_float16:
        return prepare_arg[__half_raw](data, data_addresses, arg, idx)
    elif arg_type is numpy_float32:
        return prepare_arg[float](data, data_addresses, arg, idx)
    elif arg_type is numpy_float64:
        return prepare_arg[double](data, data_addresses, arg, idx)
    elif arg_type is numpy_complex64:
        return prepare_arg[cpp_single_complex](data, data_addresses, arg, idx)
    elif arg_type is numpy_complex128:
        return prepare_arg[cpp_double_complex](data, data_addresses, arg, idx)
    else:
        if not isinstance(arg, numpy_generic):
            return 1
        if isinstance(arg, numpy_bool):
            return prepare_arg[cpp_bool](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int8):
            return prepare_arg[int8_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int16):
            return prepare_arg[int16_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int32):
            return prepare_arg[int32_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_int64):
            return prepare_arg[int64_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint8):
            return prepare_arg[uint8_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint16):
            return prepare_arg[uint16_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint32):
            return prepare_arg[uint32_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_uint64):
            return prepare_arg[uint64_t](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_float16):
            return prepare_arg[__half_raw](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_float32):
            return prepare_arg[float](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_float64):
            return prepare_arg[double](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_complex64):
            return prepare_arg[cpp_single_complex](data, data_addresses, arg, idx)
        elif isinstance(arg, numpy_complex128):
            return prepare_arg[cpp_double_complex](data, data_addresses, arg, idx)
        else:
            return 1


cdef class ParamHolder:

    def __init__(self, kernel_args: Sequence[Any]) -> None:
        # Launch already supplies a tuple. Snapshot other sequences before sizing the vectors.
        if type(kernel_args) is not tuple:
            kernel_args = tuple(kernel_args)
        cdef size_t n_args = len(kernel_args)
        if n_args == 0:
            self.ptr = 0
            return

        cdef size_t i
        cdef int not_prepared
        cdef object arg_type
        # Size the storage up front so every address stays valid through the launch.
        self.data.resize(n_args)
        self.data_addresses.resize(n_args)
        for i, arg in enumerate(kernel_args):
            arg_type = type(arg)
            if arg_type is Buffer:
                Buffer_check_open(<cyBuffer>arg)
                self.data[i].pointer = as_intptr((<cyBuffer>arg)._h_ptr)
                self.data_addresses[i] = &self.data[i].pointer
                continue
            elif arg_type is bool:
                prepare_arg[cpp_bool](self.data, self.data_addresses, arg, i)
                continue
            elif arg_type is int:
                # Here's the dilemma: We want to have a fast path to pass in Python
                # integers as pointer addresses, but one could also (mistakenly) pass
                # it with the intention of passing a scalar integer. It's a mistake
                # bacause a Python int is ambiguous (arbitrary width). Our judgement
                # call here is to treat it as a pointer address, without any warning!
                prepare_arg[intptr_t](self.data, self.data_addresses, arg, i)
                continue
            elif arg_type is float:
                prepare_arg[double](self.data, self.data_addresses, arg, i)
                continue
            elif arg_type is complex:
                prepare_arg[cpp_double_complex](self.data, self.data_addresses, arg, i)
                continue
            elif arg_type is tensor_map_descriptor_type:
                prepare_tensor_map_arg(self.data_addresses, <TensorMapDescriptor>arg, i)
                continue

            not_prepared = prepare_numpy_arg(self.data, self.data_addresses, arg, i)
            if not_prepared:
                not_prepared = prepare_ctypes_arg(self.data, self.data_addresses, arg, i)
            if not_prepared:
                # TODO: revisit this treatment if we decide to cythonize cuda.core
                if arg_type is driver.CUgraphConditionalHandle:
                    prepare_arg[cydriver.CUgraphConditionalHandle](self.data, self.data_addresses, <intptr_t>int(arg), i)
                    continue
                elif arg_type is GraphCondition:
                    prepare_arg[cydriver.CUgraphConditionalHandle](
                        self.data, self.data_addresses,
                        <intptr_t><unsigned long long>(<GraphCondition>arg)._c_handle, i)
                    continue
                # If no exact types are found, fallback to slower `isinstance` check
                elif isinstance(arg, Buffer):
                    Buffer_check_open(<cyBuffer>arg)
                    if isinstance(arg.handle, int):
                        prepare_arg[intptr_t](self.data, self.data_addresses, arg.handle, i)
                        continue
                    else:
                        self.data_addresses[i] = <void*><intptr_t>(arg.handle.getPtr())
                        continue
                elif isinstance(arg, bool):
                    prepare_arg[cpp_bool](self.data, self.data_addresses, arg, i)
                    continue
                elif isinstance(arg, int):
                    prepare_arg[intptr_t](self.data, self.data_addresses, arg, i)
                    continue
                elif isinstance(arg, float):
                    prepare_arg[double](self.data, self.data_addresses, arg, i)
                    continue
                elif isinstance(arg, complex):
                    prepare_arg[cpp_double_complex](self.data, self.data_addresses, arg, i)
                    continue
                elif isinstance(arg, driver.CUgraphConditionalHandle):
                    prepare_arg[cydriver.CUgraphConditionalHandle](self.data, self.data_addresses, arg, i)
                    continue
                elif isinstance(arg, GraphCondition):
                    prepare_arg[cydriver.CUgraphConditionalHandle](
                        self.data, self.data_addresses,
                        <intptr_t><unsigned long long>(<GraphCondition>arg)._c_handle, i)
                    continue
                # TODO: support ctypes/numpy struct
                raise TypeError("the argument is of unsupported type: " + str(type(arg)))

        self.kernel_args = kernel_args
        self.ptr = <intptr_t>self.data_addresses.data()
