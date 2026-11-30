# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

cimport cpython
from cpython.object cimport PyObject
from libc.stdint cimport int64_t, int32_t, uint8_t, uint16_t, uint32_t

from cuda.bindings cimport cydriver, cynvrtc, cynvvm, cynvjitlink


ctypedef fused integer_t:
    int64_t
    int32_t


# mimic CU_DEVICE_INVALID
cdef const cydriver.CUcontext CU_CONTEXT_INVALID = <cydriver.CUcontext>(-2)


# Number of threads registered through cuda.core.utils.register. While it is 0,
# a driver call adds only this one load to its success path.
cdef int _driver_log_users


cdef inline int HANDLE_RETURN(cydriver.CUresult err) except?-1 nogil:
    if _driver_log_users:
        return _driver_log_after_call(err)
    if err != cydriver.CUresult.CUDA_SUCCESS:
        return _check_driver_error(err)
    return 0


cdef inline int HANDLE_RETURN_NVRTC(cynvrtc.nvrtcProgram prog, cynvrtc.nvrtcResult err) except?-1 nogil:
    """Handle NVRTC result codes, raising NVRTCError with program log on failure."""
    if err == cynvrtc.nvrtcResult.NVRTC_SUCCESS:
        return 0
    with gil:
        _raise_nvrtc_error(prog, err)


cdef inline int HANDLE_RETURN_NVVM(cynvvm.nvvmProgram prog, cynvvm.nvvmResult err) except?-1 nogil:
    """Handle NVVM result codes, raising nvvmError with program log on failure."""
    if err == cynvvm.nvvmResult.NVVM_SUCCESS:
        return 0
    with gil:
        _raise_nvvm_error(prog, err)


cdef inline int HANDLE_RETURN_NVJITLINK(
        cynvjitlink.nvJitLinkHandle handle, cynvjitlink.nvJitLinkResult err) except?-1 nogil:
    """Handle nvJitLink result codes, raising nvJitLinkError with error log on failure."""
    if err == cynvjitlink.nvJitLinkResult.NVJITLINK_SUCCESS:
        return 0
    with gil:
        _raise_nvjitlink_error(handle, err)


# Helper for retrieving the current CUDA device. Raises if no active context
# is bound to the calling thread.
cdef int _get_current_device_id() except? -1


# Success sentinels compared against by the inline checks below.
cdef object _RUNTIME_SUCCESS
cdef object _NVRTC_SUCCESS

# Out-of-line failure paths for the inline checks below; keeps the error
# formatting (and its Python-level dependencies) out of every cimporting module.
cdef int _raise_driver_error(cydriver.CUresult error) except -1 nogil
cdef int _driver_log_after_call(cydriver.CUresult error) except?-1 nogil
cdef int _raise_runtime_error(error) except -1
cdef int _raise_nvrtc_status_error(error, handle) except -1


# TODO: stop exposing these within the codebase?
cpdef inline int _check_driver_error(cydriver.CUresult error) except?-1 nogil:
    if _driver_log_users:
        return _driver_log_after_call(error)
    if error == cydriver.CUresult.CUDA_SUCCESS:
        return 0
    return _raise_driver_error(error)


cpdef inline int _check_runtime_error(error) except?-1:
    if error == _RUNTIME_SUCCESS:
        return 0
    return _raise_runtime_error(error)


cpdef inline int _check_nvrtc_error(error, handle=None) except?-1:
    if error == _NVRTC_SUCCESS:
        return 0
    return _raise_nvrtc_status_error(error, handle)


cdef int _raise_nvrtc_error(cynvrtc.nvrtcProgram prog, cynvrtc.nvrtcResult err) except -1
cdef int _raise_nvvm_error(cynvvm.nvvmProgram prog, cynvvm.nvvmResult err) except -1
cdef int _raise_nvjitlink_error(cynvjitlink.nvJitLinkHandle handle, cynvjitlink.nvJitLinkResult err) except -1

cpdef check_or_create_options(type cls, options, str options_description=*, bint keep_none=*)

cpdef tuple _parse_fill_value(value)


# Create low-level externs so Cython won't "helpfully" handle reference counting
# for us.  Prefixing with an underscore to distinguish it from the definition in
# cpython.long.
cdef extern from "Python.h":
    PyObject *_PyLong_FromLongLong "PyLong_FromLongLong" (long long val) except NULL
    void _PyTuple_SET_ITEM "PyTuple_SET_ITEM" (object p, Py_ssize_t pos, PyObject *o)


cdef inline tuple carray_integer_t_to_tuple(integer_t *ptr, int length):
    # Construct shape and strides tuples using the Python/C API for speed
    cdef tuple result = cpython.PyTuple_New(length)
    for i in range(length):
        _PyTuple_SET_ITEM(result, i, _PyLong_FromLongLong(ptr[i]))
    return result
