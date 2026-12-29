# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 12.9.0 to 13.5.0. Do not modify it directly.
# CYTHON-BINDINGS-GENERATED-DO-NOT-MODIFY-THIS-FILE: format=1; content-sha256=3f58cecacc2af5b9f356a8291fffa1793c57550de4f12c3f834e27a251f1ae3a


# <<<< PREAMBLE CONTENT >>>>

cimport cpython as _cyb_cpython
cimport cpython.buffer as _cyb_cpython_buffer
from cpython.buffer cimport (
    PyBUF_SIMPLE as _cyb_PyBUF_SIMPLE,
    PyBuffer_Release as _cyb_PyBuffer_Release,
    PyObject_GetBuffer as _cyb_PyObject_GetBuffer,
    Py_buffer as _cyb_Py_buffer,
)
from cython cimport view as _cyb_view
from libc.stdint cimport intptr_t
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
from libcpp.vector cimport vector

from cuda.bindings._internal._fast_enum import FastEnum as _FastEnum


###############################################################################
# Enum
###############################################################################

class Result(_cyb_FastEnum):
    r"""
    The enumerated type `nvrtcResult` defines API call result codes. NVRTC
    API functions return `nvrtcResult` to indicate the call result.

    See `nvrtcResult`.
    """
    SUCCESS = NVRTC_SUCCESS
    ERROR_OUT_OF_MEMORY = NVRTC_ERROR_OUT_OF_MEMORY
    ERROR_PROGRAM_CREATION_FAILURE = NVRTC_ERROR_PROGRAM_CREATION_FAILURE
    ERROR_INVALID_INPUT = NVRTC_ERROR_INVALID_INPUT
    ERROR_INVALID_PROGRAM = NVRTC_ERROR_INVALID_PROGRAM
    ERROR_INVALID_OPTION = NVRTC_ERROR_INVALID_OPTION
    ERROR_COMPILATION = NVRTC_ERROR_COMPILATION
    ERROR_BUILTIN_OPERATION_FAILURE = NVRTC_ERROR_BUILTIN_OPERATION_FAILURE
    ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION
    ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION
    ERROR_NAME_EXPRESSION_NOT_VALID = NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID
    ERROR_INTERNAL_ERROR = NVRTC_ERROR_INTERNAL_ERROR
    ERROR_TIME_FILE_WRITE_FAILED = NVRTC_ERROR_TIME_FILE_WRITE_FAILED
    ERROR_NO_PCH_CREATE_ATTEMPTED = NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED
    ERROR_PCH_CREATE_HEAP_EXHAUSTED = NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED
    ERROR_PCH_CREATE = NVRTC_ERROR_PCH_CREATE
    ERROR_CANCELLED = NVRTC_ERROR_CANCELLED
    ERROR_TIME_TRACE_FILE_WRITE_FAILED = NVRTC_ERROR_TIME_TRACE_FILE_WRITE_FAILED
    ERROR_BUSY = NVRTC_ERROR_BUSY


class InstallHeadersFlag(_FastEnum):
    r"""Flags for :func:`install_bundled_headers`."""
    SKIP_IF_EXISTS = (
        0x0,
        "Skip installation if version marker exists and version matches. "
        "This is the default behavior when flags=0."
    )
    FORCE_OVERWRITE = (
        0x1,
        "Clear existing directory contents before installation. "
        "Guarantees consistency by removing any existing files first."
    )
    NO_WAIT = (
        0x2,
        "Return NVRTC_ERROR_BUSY immediately if installation is in progress "
        "by another process, instead of waiting for the lock. "
        "Can be combined with FORCE_OVERWRITE using bitwise OR. "
        "Do not wait for installation to complete."
    )


###############################################################################
# Error handling
###############################################################################


class NvrtcError(Exception):
    def __init__(self, status):
        self.status = status
        s = get_error_string(status)
        super(NvrtcError, self).__init__(s)

    def __reduce__(self):
        return (type(self), (self.status,))

class OutOfMemoryError(NvrtcError):
    pass
class ProgramCreationFailureError(NvrtcError):
    pass
class InvalidInputError(NvrtcError):
    pass
class InvalidProgramError(NvrtcError):
    pass
class InvalidOptionError(NvrtcError):
    pass
class CompilationError(NvrtcError):
    pass
class BuiltinOperationFailureError(NvrtcError):
    pass
class NoNameExpressionsAfterCompilationError(NvrtcError):
    pass
class NoLoweredNamesBeforeCompilationError(NvrtcError):
    pass
class NameExpressionNotValidError(NvrtcError):
    pass
class InternalError(NvrtcError):
    pass
class TimeFileWriteFailedError(NvrtcError):
    pass
class NoPchCreateAttemptedError(NvrtcError):
    pass
class PchCreateHeapExhaustedError(NvrtcError):
    pass
class PchCreateError(NvrtcError):
    pass
class CancelledError(NvrtcError):
    pass
class TimeTraceFileWriteFailedError(NvrtcError):
    pass
class BusyError(NvrtcError):
    pass
cdef object _nvrtc_error_factory(int status):
    cdef object pystatus = status
    if status == 1:
        return OutOfMemoryError(pystatus)
    elif status == 2:
        return ProgramCreationFailureError(pystatus)
    elif status == 3:
        return InvalidInputError(pystatus)
    elif status == 4:
        return InvalidProgramError(pystatus)
    elif status == 5:
        return InvalidOptionError(pystatus)
    elif status == 6:
        return CompilationError(pystatus)
    elif status == 7:
        return BuiltinOperationFailureError(pystatus)
    elif status == 8:
        return NoNameExpressionsAfterCompilationError(pystatus)
    elif status == 9:
        return NoLoweredNamesBeforeCompilationError(pystatus)
    elif status == 10:
        return NameExpressionNotValidError(pystatus)
    elif status == 11:
        return InternalError(pystatus)
    elif status == 12:
        return TimeFileWriteFailedError(pystatus)
    elif status == 13:
        return NoPchCreateAttemptedError(pystatus)
    elif status == 14:
        return PchCreateHeapExhaustedError(pystatus)
    elif status == 15:
        return PchCreateError(pystatus)
    elif status == 16:
        return CancelledError(pystatus)
    elif status == 17:
        return TimeTraceFileWriteFailedError(pystatus)
    elif status == 18:
        return BusyError(pystatus)
    return NvrtcError(status)


@cython.profile(False)
cdef int check_status(int status) except 1 nogil:
    if status != 0:
        with gil:
            raise _nvrtc_error_factory(status)
    return status


###############################################################################
# POD definitions
###############################################################################

cdef _get_bundled_headers_info_dtype_offsets():
    cdef nvrtcBundledHeadersInfo *pod = <nvrtcBundledHeadersInfo *>_cyb_calloc(1, sizeof(nvrtcBundledHeadersInfo))
    if pod == NULL:
        raise MemoryError("Error allocating nvrtcBundledHeadersInfo")
    try:
        return _numpy.dtype({
            'names': ['available', 'compressed_size', 'uncompressed_size', 'cuda_version_major', 'cuda_version_minor', 'num_files'],
            'formats': [_numpy.int32, _numpy.uint64, _numpy.uint64, _numpy.int32, _numpy.int32, _numpy.uint32],
            'offsets': [
                (<intptr_t>&(pod.available)) - (<intptr_t>pod),
                (<intptr_t>&(pod.compressedSize)) - (<intptr_t>pod),
                (<intptr_t>&(pod.uncompressedSize)) - (<intptr_t>pod),
                (<intptr_t>&(pod.cudaVersionMajor)) - (<intptr_t>pod),
                (<intptr_t>&(pod.cudaVersionMinor)) - (<intptr_t>pod),
                (<intptr_t>&(pod.numFiles)) - (<intptr_t>pod),
            ],
            'itemsize': sizeof(nvrtcBundledHeadersInfo),
        })
    finally:
        _cyb_free(pod)

bundled_headers_info_dtype = _get_bundled_headers_info_dtype_offsets()

cdef class BundledHeadersInfo:
    r"""Empty-initialize an instance of `nvrtcBundledHeadersInfo`.


    .. seealso:: `nvrtcBundledHeadersInfo`
    """
    cdef:
        nvrtcBundledHeadersInfo _data
        nvrtcBundledHeadersInfo *_ptr
        object _owner
        bint _readonly

    def __init__(self):
        self._ptr = &self._data
        self._owner = None
        self._readonly = False

    def __repr__(self):
        return f"<{__name__}.BundledHeadersInfo object at {hex(id(self))}>"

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
        cdef BundledHeadersInfo other_
        if not isinstance(other, BundledHeadersInfo):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(nvrtcBundledHeadersInfo)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(nvrtcBundledHeadersInfo), self._readonly)

    def __bytes__(self):
        # bytes() would otherwise prefer __index__ and allocate that many zero bytes.
        return _cyb_cpython.PyBytes_FromStringAndSize(<char *>self._ptr, sizeof(nvrtcBundledHeadersInfo))

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef _cyb_Py_buffer view
        if key == 0:
            if self._readonly:
                raise ValueError("This BundledHeadersInfo instance is read-only")
            _cyb_PyObject_GetBuffer(val, &view, _cyb_PyBUF_SIMPLE)
            try:
                if <size_t>view.len < sizeof(nvrtcBundledHeadersInfo):
                    raise ValueError(
                        "source buffer too small: expected at least %d bytes, got %d" % (sizeof(nvrtcBundledHeadersInfo), view.len)
                    )
                _cyb_memmove(<void*>&self._data, view.buf, sizeof(nvrtcBundledHeadersInfo))
                self._ptr = &self._data
                self._readonly = view.readonly != 0
                self._owner = None
            finally:
                _cyb_PyBuffer_Release(&view)
        else:
            setattr(self, key, val)

    @property
    def available(self):
        r"""int: Non-zero if bundled headers are available"""
        return self._ptr[0].available

    @available.setter
    def available(self, val):
        if self._readonly:
            raise ValueError("This BundledHeadersInfo instance is read-only")
        self._ptr[0].available = val

    @property
    def compressed_size(self):
        r"""int: Size of compressed archive in bytes"""
        return self._ptr[0].compressedSize

    @compressed_size.setter
    def compressed_size(self, val):
        if self._readonly:
            raise ValueError("This BundledHeadersInfo instance is read-only")
        self._ptr[0].compressedSize = val

    @property
    def uncompressed_size(self):
        r"""int: Estimated size when extracted in bytes"""
        return self._ptr[0].uncompressedSize

    @uncompressed_size.setter
    def uncompressed_size(self, val):
        if self._readonly:
            raise ValueError("This BundledHeadersInfo instance is read-only")
        self._ptr[0].uncompressedSize = val

    @property
    def cuda_version_major(self):
        r"""int: CUDA major version of bundled headers"""
        return self._ptr[0].cudaVersionMajor

    @cuda_version_major.setter
    def cuda_version_major(self, val):
        if self._readonly:
            raise ValueError("This BundledHeadersInfo instance is read-only")
        self._ptr[0].cudaVersionMajor = val

    @property
    def cuda_version_minor(self):
        r"""int: CUDA minor version of bundled headers"""
        return self._ptr[0].cudaVersionMinor

    @cuda_version_minor.setter
    def cuda_version_minor(self, val):
        if self._readonly:
            raise ValueError("This BundledHeadersInfo instance is read-only")
        self._ptr[0].cudaVersionMinor = val

    @property
    def num_files(self):
        r"""int: Number of header files in the bundle"""
        return self._ptr[0].numFiles

    @num_files.setter
    def num_files(self, val):
        if self._readonly:
            raise ValueError("This BundledHeadersInfo instance is read-only")
        self._ptr[0].numFiles = val

    @staticmethod
    def from_buffer(buffer):
        r"""Create an BundledHeadersInfo instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(nvrtcBundledHeadersInfo), BundledHeadersInfo)

    @staticmethod
    def from_data(data):
        r"""Create an BundledHeadersInfo instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `bundled_headers_info_dtype` holding the data.
        """
        return _cyb_from_data(data, "bundled_headers_info_dtype", bundled_headers_info_dtype, BundledHeadersInfo)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        r"""Create an BundledHeadersInfo instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef BundledHeadersInfo obj = BundledHeadersInfo.__new__(BundledHeadersInfo)
        if owner is None:
            _cyb_memcpy(<void*>&obj._data, <void*>ptr, sizeof(nvrtcBundledHeadersInfo))
            obj._ptr = &obj._data
            obj._owner = None
        else:
            obj._ptr = <nvrtcBundledHeadersInfo *>ptr
            obj._owner = owner
        obj._readonly = readonly
        if isinstance(owner, BundledHeadersInfo):
            obj._owner = (owner, (<BundledHeadersInfo>owner)._owner)
        return obj


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t create_program(bytes src, name, headers=None, include_names=None) except? 0:
    r"""nvrtcCreateProgram creates an instance of nvrtcProgram with the given input parameters.

    Args:
        src (bytes): CUDA program source.
        name (bytes | None): CUDA program name. ``None`` or ``""`` causes ``"default_program"``
            to be used.
        headers (list[bytes] | None): Sources of the headers. ``None`` is treated as an empty
            list (no headers).
        include_names (list[bytes] | None): Name of each header by which it can be included in
            the CUDA program source. Must have the same length as *headers*.

    Returns:
        intptr_t: Opaque handle to the created program. Pass to :func:`destroy_program` when done.

    .. seealso:: `nvrtcCreateProgram`
    """
    if headers is None:
        headers = []
    if include_names is None:
        include_names = []
    if len(headers) != len(include_names):
        raise ValueError(
            f"headers and include_names must have the same length "
            f"({len(headers)} != {len(include_names)})"
        )
    cdef int num_headers = len(headers)
    cdef Program prog
    cdef const char* c_src = src
    cdef bytes _name
    if name is None:
        _name = b""
    else:
        _name = name
    cdef const char* c_name = _name
    cdef vector[const char*] cy_headers = headers
    cdef vector[const char*] cy_include_names = include_names
    cdef const char** hdr_data = NULL
    cdef const char** inc_data = NULL
    if num_headers:
        hdr_data = cy_headers.data()
        inc_data = cy_include_names.data()
    with nogil:
        __status__ = nvrtcCreateProgram(&prog, c_src, c_name, num_headers, hdr_data, inc_data)
    check_status(__status__)
    return <intptr_t>prog


cpdef compile_program(intptr_t prog, options=None):
    r"""nvrtcCompileProgram compiles the given program.

    It supports compile options listed in Supported Compile Options.

    Args:
        prog (intptr_t): CUDA Runtime Compilation program.
        options (list[bytes] | None): Compiler options as a list of byte strings.
            May be ``None`` or an empty list for no options.

    .. seealso:: `nvrtcCompileProgram`
    """
    if options is None:
        options = []
    cdef int num_options = len(options)
    cdef vector[const char*] cy_options = options
    cdef const char** opt_data = NULL
    if num_options:
        opt_data = cy_options.data()
    with nogil:
        __status__ = nvrtcCompileProgram(<Program>prog, num_options, opt_data)
    check_status(__status__)


cpdef set_flow_callback(intptr_t prog, intptr_t callback, intptr_t payload):
    r"""nvrtcSetFlowCallback registers a callback that the compiler invokes during :func:`compile_program`.

    The callback signature must be ``int callback(void *param1, void *param2)``.
    The compiler passes *payload* as *param1* and ``NULL`` as *param2* (reserved).
    Return 1 to cancel compilation, 0 to continue; the callback must return
    consistently, be thread-safe, and must not call any NVRTC/libnvvm/PTX APIs.

    Pass *callback* as a raw C function-pointer integer (e.g. via ``ctypes.cast``).
    Pass 0 for *callback* to clear a previously registered callback.

    Args:
        prog (intptr_t): CUDA Runtime Compilation program.
        callback (intptr_t): C function pointer ``int (*)(void*, void*)`` cast to an integer,
            or 0 to clear.
        payload (intptr_t): Opaque pointer passed to the callback as its first argument.

    .. seealso:: `nvrtcSetFlowCallback`
    """
    with nogil:
        __status__ = nvrtcSetFlowCallback(<Program>prog, <void*>callback, <void*>payload)
    check_status(__status__)


cpdef str get_error_string(int result):
    r"""nvrtcGetErrorString is a helper function that returns a string describing the given ``nvrtcResult`` code, e.g., NVRTC_SUCCESS to ``"NVRTC_SUCCESS"``. For unrecognized enumeration values, it returns ``"NVRTC_ERROR unknown"``.


    Args:
        result (Result): CUDA Runtime Compilation API result code.

    .. seealso:: `nvrtcGetErrorString`
    """
    cdef const char *_output_cstr_
    cdef bytes _output_
    with nogil:
        _output_cstr_ = nvrtcGetErrorString(<nvrtcResult>result)
    _output_ = _output_cstr_
    return _output_.decode()


cpdef tuple version():
    r"""nvrtcVersion sets the output parameters ``major`` and ``minor`` with the CUDA Runtime Compilation version number.


    Returns:
        A 2-tuple containing:
        - int: CUDA Runtime Compilation major version number.
        - int: CUDA Runtime Compilation minor version number.

    .. seealso:: `nvrtcVersion`
    """
    cdef int major
    _cyb_memset(&major, 0, sizeof(major))
    cdef int minor
    _cyb_memset(&minor, 0, sizeof(minor))
    with nogil:
        __status__ = nvrtcVersion(&major, &minor)
    check_status(__status__)
    return (major, minor)


cpdef int get_num_supported_archs() except? -1:
    r"""nvrtcGetNumSupportedArchs sets the output parameter ``num_archs`` with the number of architectures supported by NVRTC. This can then be used to pass an array to ``nvrtcGetSupportedArchs`` to get the supported architectures.

    see ``nvrtcGetSupportedArchs``.

    Returns:
        int: number of supported architectures.

    .. seealso:: `nvrtcGetNumSupportedArchs`
    """
    cdef int num_archs
    _cyb_memset(&num_archs, 0, sizeof(num_archs))
    with nogil:
        __status__ = nvrtcGetNumSupportedArchs(&num_archs)
    check_status(__status__)
    return num_archs


cpdef object get_supported_archs():
    r"""nvrtcGetSupportedArchs populates the array passed via the output parameter ``supported_archs`` with the architectures supported by NVRTC. The array is sorted in the ascending order. The size of the array to be passed can be determined using ``nvrtcGetNumSupportedArchs``.

    see ``nvrtcGetNumSupportedArchs``.

    Returns:
        int: sorted array of supported architectures.

    .. seealso:: `nvrtcGetSupportedArchs`
    """
    cdef int numArchs
    with nogil:
        __status__ = nvrtcGetNumSupportedArchs(&numArchs)
    check_status(__status__)
    cdef _cyb_view.array _supported_archs_alloc_ = _cyb_view.array(shape=(max(<Py_ssize_t>numArchs, 1),), itemsize=sizeof(int), format="i", mode="c")
    cdef int *supported_archs_ptr = <int *>(_supported_archs_alloc_.data)
    cdef object supported_archs = _supported_archs_alloc_[:numArchs]
    _cyb_memset(<void *>supported_archs_ptr, 0, max(<Py_ssize_t>numArchs, 1) * sizeof(int))
    if numArchs != 0:
        with nogil:
            __status__ = nvrtcGetSupportedArchs(supported_archs_ptr)
        check_status(__status__)
    return supported_archs


cpdef destroy_program(intptr_t prog):
    r"""nvrtcDestroyProgram destroys the given program.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    .. seealso:: `nvrtcDestroyProgram`
    """
    cdef nvrtcProgram _prog_ = <nvrtcProgram>prog
    with nogil:
        __status__ = nvrtcDestroyProgram(&_prog_)
    check_status(__status__)


cpdef size_t get_ptx_size(intptr_t prog) except? 0:
    r"""nvrtcGetPTXSize sets the value of ``ptx_size_ret`` with the size of the PTX generated by the previous compilation of ``prog`` (including the trailing ``NULL``).


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: Size of the generated PTX (including the trailing
            ``NULL``).

    .. seealso:: `nvrtcGetPTXSize`
    """
    cdef size_t ptx_size_ret
    _cyb_memset(&ptx_size_ret, 0, sizeof(ptx_size_ret))
    with nogil:
        __status__ = nvrtcGetPTXSize(<nvrtcProgram>prog, &ptx_size_ret)
    check_status(__status__)
    return ptx_size_ret


cpdef bytes get_ptx(intptr_t prog):
    r"""nvrtcGetPTX stores the PTX generated by the previous compilation of ``prog`` in the memory pointed by ``ptx``.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        bytes: Compiled result.

    .. seealso:: `nvrtcGetPTX`
    """
    cdef size_t ptxSizeRet
    with nogil:
        __status__ = nvrtcGetPTXSize(<nvrtcProgram>prog, &ptxSizeRet)
    check_status(__status__)
    cdef bytes _ptx_ = bytes(ptxSizeRet)
    cdef char* ptx = _ptx_
    if ptxSizeRet != 0:
        with nogil:
            __status__ = nvrtcGetPTX(<nvrtcProgram>prog, ptx)
        check_status(__status__)
    return _ptx_


cpdef size_t get_cubin_size(intptr_t prog) except? 0:
    r"""nvrtcGetCUBINSize sets the value of ``cubin_size_ret`` with the size of the cubin generated by the previous compilation of ``prog``. The value of cubin_size_ret is set to 0 if the value specified to ``-arch`` is a virtual architecture instead of an actual architecture.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: Size of the generated cubin.

    .. seealso:: `nvrtcGetCUBINSize`
    """
    cdef size_t cubin_size_ret
    _cyb_memset(&cubin_size_ret, 0, sizeof(cubin_size_ret))
    with nogil:
        __status__ = nvrtcGetCUBINSize(<nvrtcProgram>prog, &cubin_size_ret)
    check_status(__status__)
    return cubin_size_ret


cpdef bytes get_cubin(intptr_t prog):
    r"""nvrtcGetCUBIN stores the cubin generated by the previous compilation of ``prog`` in the memory pointed by ``cubin``. No cubin is available if the value specified to ``-arch`` is a virtual architecture instead of an actual architecture. The cubin does not contain code for the Tile functions (``__tile__`` / ``__tile_global__``) or variables (``__tile__``); use :func:`get_tile_ir` to extract the cuda_tile IR generated for Tile code.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        bytes: Compiled and assembled result.

    .. seealso:: `nvrtcGetCUBIN`
    """
    cdef size_t cubinSizeRet
    with nogil:
        __status__ = nvrtcGetCUBINSize(<nvrtcProgram>prog, &cubinSizeRet)
    check_status(__status__)
    cdef bytes _cubin_ = bytes(cubinSizeRet)
    cdef char* cubin = _cubin_
    if cubinSizeRet != 0:
        with nogil:
            __status__ = nvrtcGetCUBIN(<nvrtcProgram>prog, cubin)
        check_status(__status__)
    return _cubin_


cpdef size_t get_ltoir_size(intptr_t prog) except? 0:
    r"""nvrtcGetLTOIRSize sets the value of ``ltoir_size_ret`` with the size of the LTO IR generated by the previous compilation of ``prog``. The value of ltoir_size_ret is set to 0 if the program was not compiled with ``-dlto``.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: Size of the generated LTO IR.

    .. seealso:: `nvrtcGetLTOIRSize`
    """
    cdef size_t ltoir_size_ret
    _cyb_memset(&ltoir_size_ret, 0, sizeof(ltoir_size_ret))
    with nogil:
        __status__ = nvrtcGetLTOIRSize(<nvrtcProgram>prog, &ltoir_size_ret)
    check_status(__status__)
    return ltoir_size_ret


cpdef bytes get_ltoir(intptr_t prog):
    r"""nvrtcGetltoir stores the LTO IR generated by the previous compilation of ``prog`` in the memory pointed by ``ltoir``. No LTO IR is available if the program was compiled without ``-dlto``.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        bytes: Compiled result.

    .. seealso:: `nvrtcGetLTOIR`
    """
    cdef size_t LTOIRSizeRet
    with nogil:
        __status__ = nvrtcGetLTOIRSize(<nvrtcProgram>prog, &LTOIRSizeRet)
    check_status(__status__)
    cdef bytes _ltoir_ = bytes(LTOIRSizeRet)
    cdef char* ltoir = _ltoir_
    if LTOIRSizeRet != 0:
        with nogil:
            __status__ = nvrtcGetLTOIR(<nvrtcProgram>prog, ltoir)
        check_status(__status__)
    return _ltoir_


cpdef size_t get_optix_ir_size(intptr_t prog) except? 0:
    r"""nvrtcGetOptiXIRSize sets the value of ``optixir_size_ret`` with the size of the OptiX IR generated by the previous compilation of ``prog``. The value of nvrtcGetOptiXIRSize is set to 0 if the program was compiled with options incompatible with OptiX IR generation.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: Size of the generated LTO IR.

    .. seealso:: `nvrtcGetOptiXIRSize`
    """
    cdef size_t optixir_size_ret
    _cyb_memset(&optixir_size_ret, 0, sizeof(optixir_size_ret))
    with nogil:
        __status__ = nvrtcGetOptiXIRSize(<nvrtcProgram>prog, &optixir_size_ret)
    check_status(__status__)
    return optixir_size_ret


cpdef bytes get_optix_ir(intptr_t prog):
    r"""nvrtcGetOptiXIR stores the OptiX IR generated by the previous compilation of ``prog`` in the memory pointed by ``optixir``. No OptiX IR is available if the program was compiled with options incompatible with OptiX IR generation.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        bytes: Optix IR Compiled result.

    .. seealso:: `nvrtcGetOptiXIR`
    """
    cdef size_t optixirSizeRet
    with nogil:
        __status__ = nvrtcGetOptiXIRSize(<nvrtcProgram>prog, &optixirSizeRet)
    check_status(__status__)
    cdef bytes _optixir_ = bytes(optixirSizeRet)
    cdef char* optixir = _optixir_
    if optixirSizeRet != 0:
        with nogil:
            __status__ = nvrtcGetOptiXIR(<nvrtcProgram>prog, optixir)
        check_status(__status__)
    return _optixir_


cpdef size_t get_program_log_size(intptr_t prog) except? 0:
    r"""nvrtcGetProgramLogSize sets ``log_size_ret`` with the size of the log generated by the previous compilation of ``prog`` (including the trailing ``NULL``).

    Note that compilation log may be generated with warnings and informative
    messages, even when the compilation of ``prog`` succeeds.

    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: Size of the compilation log (including the trailing
            ``NULL``).

    .. seealso:: `nvrtcGetProgramLogSize`
    """
    cdef size_t log_size_ret
    _cyb_memset(&log_size_ret, 0, sizeof(log_size_ret))
    with nogil:
        __status__ = nvrtcGetProgramLogSize(<nvrtcProgram>prog, &log_size_ret)
    check_status(__status__)
    return log_size_ret


cpdef bytes get_program_log(intptr_t prog):
    r"""nvrtcGetProgramLog stores the log generated by the previous compilation of ``prog`` in the memory pointed by ``log``.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        bytes: Compilation log.

    .. seealso:: `nvrtcGetProgramLog`
    """
    cdef size_t logSizeRet
    with nogil:
        __status__ = nvrtcGetProgramLogSize(<nvrtcProgram>prog, &logSizeRet)
    check_status(__status__)
    cdef bytes _log_ = bytes(logSizeRet)
    cdef char* log = _log_
    if logSizeRet != 0:
        with nogil:
            __status__ = nvrtcGetProgramLog(<nvrtcProgram>prog, log)
        check_status(__status__)
    return _log_


cpdef add_name_expression(intptr_t prog, name_expression):
    r"""nvrtcAddNameExpression notes the given name expression denoting the address of a global function or device/__constant__ variable.

    The identical name expression string must be provided on a subsequent call to
    nvrtcGetLoweredName to extract the lowered name.

    Args:
        prog (intptr_t): CUDA Runtime Compilation program.
        name_expression (str): constant expression denoting the address of
            a global function or device/__constant__ variable.

    .. seealso:: `nvrtcAddNameExpression`
    """
    if not isinstance(name_expression, str):
        raise TypeError("name_expression must be a Python str")
    cdef bytes _temp_name_expression_ = (<str>name_expression).encode()
    cdef char* _name_expression_ = _temp_name_expression_
    with nogil:
        __status__ = nvrtcAddNameExpression(<nvrtcProgram>prog, <const char*>_name_expression_)
    check_status(__status__)


cpdef bytes get_lowered_name(intptr_t prog, name_expression):
    r"""nvrtcGetLoweredName extracts the lowered (mangled) name for a global function or device/__constant__ variable, and updates \*lowered_name to point to it. The memory containing the name is released when the NVRTC program is destroyed by nvrtcDestroyProgram. The identical name expression must have been previously provided to nvrtcAddNameExpression.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.
        name_expression (str): constant expression denoting the address of
            a global function or device/__constant__ variable.

    Returns:
        bytes: initialized by the function to point to a C string
            containing the lowered (mangled) name corresponding to the
            provided name expression.

    .. seealso:: `nvrtcGetLoweredName`
    """
    if not isinstance(name_expression, str):
        raise TypeError("name_expression must be a Python str")
    cdef bytes _temp_name_expression_ = (<str>name_expression).encode()
    cdef char* _name_expression_ = _temp_name_expression_
    cdef const char* lowered_name = NULL
    with nogil:
        __status__ = nvrtcGetLoweredName(<nvrtcProgram>prog, <const char*>_name_expression_, &lowered_name)
    check_status(__status__)
    return (<bytes>lowered_name) if lowered_name != NULL else b""


cpdef size_t get_pch_heap_size() except? 0:
    r"""retrieve the current size of the PCH Heap.


    Returns:
        size_t: pointer to location where the size of the PCH Heap will be
            stored.

    .. seealso:: `nvrtcGetPCHHeapSize`
    """
    cdef size_t ret
    _cyb_memset(&ret, 0, sizeof(ret))
    with nogil:
        __status__ = nvrtcGetPCHHeapSize(&ret)
    check_status(__status__)
    return ret


cpdef set_pch_heap_size(size_t size):
    r"""set the size of the PCH Heap.

    The requested size may be rounded up to a platform dependent alignment (e.g.
    page size). If the PCH Heap has already been allocated, the heap memory will be
    freed and a new PCH Heap will be allocated.

    Args:
        size (size_t): requested size of the PCH Heap, in bytes.

    .. seealso:: `nvrtcSetPCHHeapSize`
    """
    with nogil:
        __status__ = nvrtcSetPCHHeapSize(size)
    check_status(__status__)


cpdef int get_pch_create_status(intptr_t prog) except? -1:
    r"""returns the PCH creation status.

    NVRTC_SUCCESS indicates that the PCH was successfully created.
    NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED indicates that no PCH creation was
    attempted, either because PCH functionality was not requested during the
    preceding nvrtcCompileProgram call, or automatic PCH processing was requested,
    and compiler chose not to create a PCH file.
    NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED indicates that a PCH file could
    potentially have been created, but the compiler ran out space in the PCH heap.
    In this scenario, the :func:`get_pch_heap_size_required` can be used to query
    the required heap size, the heap can be reallocated for this size with
    :func:`set_pch_heap_size` and PCH creation may be reattempted again invoking
    :func:`compile_program` with a new NVRTC program instance.
    NVRTC_ERROR_PCH_CREATE indicates that an error condition prevented the PCH file
    from being created.

    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    .. seealso:: `nvrtcGetPCHCreateStatus`
    """
    cdef int ret
    with nogil:
        ret = <int>nvrtcGetPCHCreateStatus(<nvrtcProgram>prog)
    return ret


cpdef size_t get_pch_heap_size_required(intptr_t prog) except? 0:
    r"""retrieve the required size of the PCH heap required to compile the given program.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: pointer to location where the required size of the PCH
            Heap will be stored.

    .. seealso:: `nvrtcGetPCHHeapSizeRequired`
    """
    cdef size_t size
    _cyb_memset(&size, 0, sizeof(size))
    with nogil:
        __status__ = nvrtcGetPCHHeapSizeRequired(<nvrtcProgram>prog, &size)
    check_status(__status__)
    return size


cpdef size_t get_tile_ir_size(intptr_t prog) except? 0:
    r"""nvrtcGetTileIRSize sets the value of ``tile_ir_size_ret`` with the size of the cuda_tile IR generated by the previous compilation of ``prog``.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        size_t: Size of the generated cuda_tile IR.

    .. seealso:: `nvrtcGetTileIRSize`
    """
    cdef size_t tile_ir_size_ret
    _cyb_memset(&tile_ir_size_ret, 0, sizeof(tile_ir_size_ret))
    with nogil:
        __status__ = nvrtcGetTileIRSize(<nvrtcProgram>prog, &tile_ir_size_ret)
    check_status(__status__)
    return tile_ir_size_ret


cpdef bytes get_tile_ir(intptr_t prog):
    r"""nvrtcGettile_ir stores the cuda_tile IR generated by the previous compilation of ``prog`` in the memory pointed by ``tile_ir``.


    Args:
        prog (intptr_t): CUDA Runtime Compilation program.

    Returns:
        bytes: Generated cuda_tile IR.

    .. seealso:: `nvrtcGetTileIR`
    """
    cdef size_t TileIRSizeRet
    with nogil:
        __status__ = nvrtcGetTileIRSize(<nvrtcProgram>prog, &TileIRSizeRet)
    check_status(__status__)
    cdef bytes _tile_ir_ = bytes(TileIRSizeRet)
    cdef char* tile_ir = _tile_ir_
    if TileIRSizeRet != 0:
        with nogil:
            __status__ = nvrtcGetTileIR(<nvrtcProgram>prog, tile_ir)
        check_status(__status__)
    return _tile_ir_


cpdef bytes install_bundled_headers(install_path, unsigned int flags):
    r"""nvrtcInstallBundledHeaders extracts CUDA headers bundled with NVRTC to a specified directory for use during compilation.

    NVRTC bundles a set of CUDA Toolkit headers and CUDA C++ Core Libraries (CCCL)
    within libnvrtc-builtins. This function extracts these headers to the specified
    directory, allowing NVRTC programs to compile without requiring a separate CUDA
    Toolkit installation. The bundled headers match those available in the CUDA
    Toolkit plus CCCL libraries.
    After extraction, users can compile kernels by passing appropriate include
    paths (such as "-I<install_path>" and "-I<install_path>/cccl") to
    nvrtcCompileProgram.
    A version marker file (.nvrtc_headers_version) is created in the installation
    directory to track the installed version.
    This function is thread-safe and process-safe. Concurrent calls from multiple
    threads or processes will be serialized using file locking. By default, the
    function waits for the lock; use NVRTC_INSTALL_HEADERS_NO_WAIT to return
    immediately with NVRTC_ERROR_BUSY if another process holds the lock.

    Args:
        install_path (str): Path where headers should be extracted (UTF-8
            encoded). The directory will be created if it doesn't exist.
        flags (unsigned int): NVRTC_INSTALL_HEADERS_* flags:.

    Returns:
        bytes: Optional pointer to receive detailed error message on
            failure. If non-NULL, ``*error_log`` will be set to point to a
            string describing the error cause. Note: subsequent API calls
            from the same thread may overwrite this message. May be NULL
            if error details are not needed.

    .. note::
        Use NVRTC_INSTALL_HEADERS_SKIP_IF_EXISTS to avoid reinstalling if headers
        already exist. Use NVRTC_INSTALL_HEADERS_FORCE_OVERWRITE to guarantee
        consistency by clearing the directory first.
    .. seealso:: `nvrtcInstallBundledHeaders`
    """
    if not isinstance(install_path, str):
        raise TypeError("install_path must be a Python str")
    cdef bytes _temp_install_path_ = (<str>install_path).encode()
    cdef char* _install_path_ = _temp_install_path_
    cdef const char* error_log = NULL
    with nogil:
        __status__ = nvrtcInstallBundledHeaders(<const char*>_install_path_, flags, &error_log)
    check_status(__status__)
    return (<bytes>error_log) if error_log != NULL else b""


cpdef tuple get_bundled_headers_info():
    r"""nvrtcGetBundledHeadersInfo queries information about the bundled headers without extracting them.

    This function allows users to determine if bundled headers are available and
    get size estimates before calling nvrtcInstallBundledHeaders.

    Returns:
        A 2-tuple containing:
        - nvrtcBundledHeadersInfo: Pointer to structure to receive header
                information.
        - bytes: Optional pointer to receive detailed error message on
                failure. If non-NULL, ``*error_log`` will be set to point to a
                string describing the error cause. Note: subsequent API calls
                from the same thread may overwrite this message. May be NULL
                if error details are not needed.

    .. seealso:: `nvrtcGetBundledHeadersInfo`
    """
    cdef BundledHeadersInfo info_py = BundledHeadersInfo()
    cdef nvrtcBundledHeadersInfo *info = <nvrtcBundledHeadersInfo *><intptr_t>(info_py._get_ptr())
    cdef const char* error_log = NULL
    with nogil:
        __status__ = nvrtcGetBundledHeadersInfo(info, &error_log)
    check_status(__status__)
    return (info_py, (<bytes>error_log) if error_log != NULL else b"")


cpdef bytes remove_bundled_headers(install_path):
    r"""nvrtcRemoveBundledHeaders removes previously installed bundled headers.

    This function removes the headers installed by nvrtcInstallBundledHeaders,
    helping users manage disk space. It recursively removes all files and
    subdirectories within the installation directory.

    Args:
        install_path (str): Path where headers were previously installed.
            Must be the same path used with nvrtcInstallBundledHeaders.

    Returns:
        bytes: Optional pointer to receive detailed error message on
            failure. If non-NULL, ``*error_log`` will be set to point to a
            string describing the error cause. Note: subsequent API calls
            from the same thread may overwrite this message. May be NULL
            if error details are not needed.

    .. note::
        This function will remove ALL contents of the specified directory, not just
        files installed by NVRTC. Use with caution.
    .. seealso:: `nvrtcRemoveBundledHeaders`
    """
    if not isinstance(install_path, str):
        raise TypeError("install_path must be a Python str")
    cdef bytes _temp_install_path_ = (<str>install_path).encode()
    cdef char* _install_path_ = _temp_install_path_
    cdef const char* error_log = NULL
    with nogil:
        __status__ = nvrtcRemoveBundledHeaders(<const char*>_install_path_, &error_log)
    check_status(__status__)
    return (<bytes>error_log) if error_log != NULL else b""
del _cyb_FastEnum
