# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
import multiprocessing
import platform
import threading
import warnings
from collections.abc import Sequence
from typing import Any, Callable, NamedTuple

from cuda.bindings import driver as driver, nvrtc as nvrtc, runtime as runtime

# Module-level annotations that reference `driver`, `nvrtc`, and `runtime` so
# that stubgen-pyx keeps these imports in the generated `.pyi` (it would
# otherwise trim them as unused). These names are not assigned, so they only
# affect __annotations__ and have no runtime cost.
_keep_driver_in_stub: 'driver.CUresult'
_keep_nvrtc_in_stub: 'nvrtc.nvrtcResult'
_keep_runtime_in_stub: 'runtime.cudaError_t'

from cuda.bindings.nvvm import nvvmError
from cuda.bindings.nvjitlink import nvJitLinkError

from cpython.buffer cimport PyObject_GetBuffer, PyBuffer_Release, Py_buffer, PyBUF_SIMPLE

from cuda.bindings cimport cynvrtc, cynvvm, cynvjitlink
from cuda.core._rt cimport (
    register_warning_category,
    take_last_error_detail,
)

from cuda.core._utils.driver_cu_result_explanations import DRIVER_CU_RESULT_EXPLANATIONS
from cuda.core._utils.runtime_cuda_error_explanations import RUNTIME_CUDA_ERROR_EXPLANATIONS


class CUDAError(Exception):
    """Raised when a CUDA driver or runtime call fails.

    The message names the CUDA error and, when one is known, explains it. A
    secondary failure observed while the error was being raised, such as a
    failed restoration of the caller's CUDA context, is attached as a note
    (``__notes__``). See the error handling page of the ``cuda.core``
    documentation for the guarantees an exception provides.
    """


class CUDAOutOfMemoryError(CUDAError, MemoryError):
    """Raised when a CUDA driver or runtime call fails for lack of memory.

    ``CUDA_ERROR_OUT_OF_MEMORY`` and ``cudaErrorMemoryAllocation`` raise this
    class. It is both a :class:`CUDAError` and a :class:`MemoryError`, so code
    that catches :class:`MemoryError` to retry with a smaller request handles
    ``cuda.core`` the same way as other array libraries.

    .. versionadded:: 1.3.0
    """


class CUDAWarning(RuntimeWarning):
    """Warning issued when ``cuda.core`` hits a CUDA error it cannot raise.

    ``cuda.core`` raises exceptions for failures in ordinary calls. Some failures
    happen where no exception can propagate: while a resource is released by the
    garbage collector or by a CUDA callback, including the driver calls that
    switch and restore the CUDA context around such a release. Those failures
    are reported as this warning instead, and the affected resource may have
    leaked.

    Filter on this category to make such failures fatal in tests::

        warnings.filterwarnings("error", category=cuda.core.CUDAWarning)

    Because the report comes from a destructor, an escalated warning cannot be
    raised into user code; it is delivered through :func:`sys.unraisablehook`
    (which pytest surfaces as ``PytestUnraisableExceptionWarning``).

    .. versionadded:: 1.3.0
    """


# Route the C++ handle layer's non-propagating reports through this category.
register_warning_category(<PyObject*>CUDAWarning)


class NVRTCError(CUDAError):
    """Raised when an NVRTC call fails; the compiler log is appended when available."""



class ComputeCapability(NamedTuple):
    """A named tuple of (major, minor) CUDA compute capability version numbers."""
    major: int
    minor: int


def cast_to_3_tuple(label: str, cfg: int | tuple[int, ...]) -> tuple[int, int, int]:
    cfg_orig = cfg
    if isinstance(cfg, int):
        cfg = (cfg,)
    else:
        common = "must be an int, or a tuple with up to 3 ints"
        if not isinstance(cfg, tuple):
            raise ValueError(f"{label} {common} (got {type(cfg)})")
        if len(cfg) > 3:
            raise ValueError(f"{label} {common} (got tuple with length {len(cfg)})")
        if any(not isinstance(val, int) for val in cfg):
            raise ValueError(f"{label} {common} (got {cfg})")
    if any(val < 1 for val in cfg):
        plural_s = "" if len(cfg) == 1 else "s"
        raise ValueError(f"{label} value{plural_s} must be >= 1 (got {cfg_orig})")
    return cfg + (1,) * (3 - len(cfg))


cdef int _get_current_device_id() except? -1:
    """Return the current thread's bound CUdevice ordinal."""
    cdef cydriver.CUdevice dev
    with nogil:
        HANDLE_RETURN(cydriver.cuCtxGetDevice(&dev))
    return <int>dev


cdef int _raise_nvrtc_error(cynvrtc.nvrtcProgram prog, cynvrtc.nvrtcResult err) except -1:
    """Build error message with program log and raise NVRTCError."""
    cdef const char* err_str = cynvrtc.nvrtcGetErrorString(err)
    cdef size_t logsize = 0
    if prog != NULL:
        cynvrtc.nvrtcGetProgramLogSize(prog, &logsize)
    cdef bytes log_bytes
    cdef str log_str = ""
    if logsize > 1 and prog != NULL:
        log_bytes = b" " * logsize
        if cynvrtc.nvrtcGetProgramLog(prog, <char*>log_bytes) == cynvrtc.nvrtcResult.NVRTC_SUCCESS:
            log_str = log_bytes.decode("utf-8", errors="backslashreplace")
    err_msg = f"{err}: {err_str.decode()}" if err_str != NULL else f"NVRTC error {err}"
    if log_str:
        err_msg += f", compilation log:\n\n{log_str}"
    raise NVRTCError(err_msg)


cdef int _raise_nvvm_error(cynvvm.nvvmProgram prog, cynvvm.nvvmResult err) except -1:
    """Raise nvvmError annotated with the program log."""
    cdef size_t logsize = 0
    if prog != NULL:
        cynvvm.nvvmGetProgramLogSize(prog, &logsize)
    cdef bytes log_bytes
    cdef str log_str = ""
    if logsize > 1 and prog != NULL:
        log_bytes = b" " * logsize
        if cynvvm.nvvmGetProgramLog(prog, <char*>log_bytes) == cynvvm.nvvmResult.NVVM_SUCCESS:
            log_str = log_bytes.decode("utf-8", errors="backslashreplace")
    cdef object exc = nvvmError(err)
    if log_str:
        exc.args = (exc.args[0] + f"\nNVVM program log: {log_str}", *exc.args[1:])
    raise exc


cdef int _raise_nvjitlink_error(
        cynvjitlink.nvJitLinkHandle handle, cynvjitlink.nvJitLinkResult err) except -1:
    """Raise nvJitLinkError annotated with the error log."""
    cdef size_t logsize = 0
    if handle != NULL:
        cynvjitlink.nvJitLinkGetErrorLogSize(handle, &logsize)
    cdef bytes log_bytes
    cdef str log_str = ""
    if logsize > 1 and handle != NULL:
        log_bytes = b" " * logsize
        if cynvjitlink.nvJitLinkGetErrorLog(handle, <char*>log_bytes) == \
                cynvjitlink.nvJitLinkResult.NVJITLINK_SUCCESS:
            log_str = log_bytes.decode("utf-8", errors="backslashreplace")
    cdef object exc = nvJitLinkError(err)
    if log_str:
        exc.args = (exc.args[0] + f"\nnvJitLink error log: {log_str}", *exc.args[1:])
    raise exc


_RUNTIME_SUCCESS = runtime.cudaError_t.cudaSuccess
cdef object _RUNTIME_OUT_OF_MEMORY = runtime.cudaError_t.cudaErrorMemoryAllocation
_NVRTC_SUCCESS = nvrtc.nvrtcResult.NVRTC_SUCCESS


cdef inline void _attach_detail(exc, str detail):
    # PEP 678 notes keep the detail separable from the message.
    exc.add_note(detail)


# Driver log messages (cuda.core.utils.register). The state is a C++
# thread_local defined only in this module, so each thread has one instance
# shared by every cuda.core module.
cdef extern from *:
    """
    #include <cstdlib>
    #include <cstring>
    #include <cuda.h>
    #ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #define NOMINMAX
    #endif
    #include <windows.h>
    static long cuda_core_thread_id(int kernel) { (void)kernel; return (long)GetCurrentThreadId(); }
    #else
    #include <pthread.h>
    #include <sys/syscall.h>
    #include <unistd.h>
    // The driver prints the kernel thread id (kernel=1) or the pthread id.
    static long cuda_core_thread_id(int kernel) {
        return kernel ? (long)syscall(SYS_gettid) : (long)pthread_self();
    }
    #endif

    struct CudaCoreDriverLog { int mode; CUlogIterator it; long tid; };
    static thread_local CudaCoreDriverLog cuda_core_driver_log = {0, 0, 0};

    // Keeps, in place, the lines of buf whose "[time][tid][lib][E/W] " prefix
    // carries tid, and returns their total length.
    static size_t cuda_core_keep_thread_lines(char *buf, size_t n, long tid) {
        size_t out = 0;
        for (size_t i = 0; i < n;) {
            const char *line = buf + i;
            const char *nl = (const char *)memchr(line, '\\n', n - i);
            size_t len = nl ? (size_t)(nl - line) + 1 : n - i;
            const char *p = line[0] == '[' ? (const char *)memchr(line, ']', len) : NULL;
            if (p && p[1] == '[') {
                char *end;
                long t = strtol(p + 2, &end, 10);
                if (end != p + 2 && *end == ']' && t == tid) {
                    memmove(buf + out, line, len);
                    out += len;
                }
            }
            i += len;
        }
        return out;
    }
    """
    ctypedef struct CudaCoreDriverLog:
        int mode
        cydriver.CUlogIterator it
        long tid
    CudaCoreDriverLog cuda_core_driver_log
    long cuda_core_thread_id(int kernel) nogil
    size_t cuda_core_keep_thread_lines(char* buf, size_t n, long tid) nogil


cdef enum:
    _LOG_TO_LOGGER = 1      # register(logger): Sections 2 and 3 of the design
    _LOG_TO_NOTES = 2       # register(None): Section 4 of the design
    _LOG_DUMP_SIZE = 25600  # cuLogsDumpToMemory overruns smaller buffers (NVBug 7140899)

# First driver version whose log prefix carries the kernel thread id instead of
# the pthread id: 13.0 prints the pthread id and 13.4 the kernel thread id.
# TODO: confirm the exact version between 13000 and 13040.
cdef int _TID_SWITCH_VERSION = 13040

_driver_log_users = 0
_driver_log_users_lock = threading.Lock()
_driver_log_settings = threading.local()  # logger and levels of this thread


cdef int _check_log_call(cydriver.CUresult err) except -1 nogil:
    if err != cydriver.CUresult.CUDA_SUCCESS:
        with gil:
            raise RuntimeError(f"internal cuda.core error, please report: driver log call returned {err}")
    return 0


cdef Py_ssize_t _dump_thread_lines(char* buf) except -1 nogil:
    # Dumps the messages logged since this thread's mark, advances the mark,
    # and keeps this thread's lines in buf.
    cdef size_t size = _LOG_DUMP_SIZE
    _check_log_call(cydriver.cuLogsDumpToMemory(&cuda_core_driver_log.it, buf, &size, 0))
    return cuda_core_keep_thread_lines(buf, size, cuda_core_driver_log.tid)


def _parse_driver_log(lines: bytes) -> list[tuple[str, str]]:
    """Split "[time][tid][lib][E/W] message" lines into (level, message) pairs."""
    result = []
    for line in lines.decode(errors="backslashreplace").splitlines():
        tagged = line.split("]", 3)[3]  # "[E] message"
        result.append((tagged[1], tagged[3:].strip()))
    return result


def _log_driver_messages(lines: bytes) -> None:
    settings = _driver_log_settings
    for level, message in _parse_driver_log(lines):
        settings.logger.log(settings.warn_level if level == "W" else settings.error_level, message)


cdef int _driver_log_after_call(cydriver.CUresult error) except?-1 nogil:
    cdef cydriver.CUlogIterator end
    cdef char buf[_LOG_DUMP_SIZE + 1]
    cdef Py_ssize_t n
    if cuda_core_driver_log.mode == _LOG_TO_LOGGER:
        _check_log_call(cydriver.cuLogsCurrent(&end, 0))
        if end != cuda_core_driver_log.it:
            n = _dump_thread_lines(buf)
            if n:
                with gil:
                    _log_driver_messages(buf[:n])
    if error != cydriver.CUresult.CUDA_SUCCESS:
        return _raise_driver_error(error)
    return 0


# The level defaults are the values of logging.ERROR and logging.WARNING. They
# are literals so that importing cuda.core reads nothing from logging.
def register(
    logger: logging.Logger | None = None,
    *,
    cuda_error_as: int = 40,
    cuda_warn_as: int = 30,
) -> None:
    """Report the CUDA driver's log messages for the calling thread's cuda.core calls.

    With a ``logger``, the messages that the driver logs for the calling
    thread are passed to ``logger`` after each cuda.core driver call. With
    ``None``, they are instead attached as notes (``__notes__``) to the
    :class:`~cuda.core.CUDAError` that a failing cuda.core driver call raises.
    Messages logged before this call are excluded. Calling it again on a
    registered thread has no effect.

    Parameters
    ----------
    logger : logging.Logger, optional
        The logger that receives the messages, or ``None`` for exception notes.
    cuda_error_as : int, optional
        The logging level of the driver's error messages. Default:
        ``logging.ERROR``.
    cuda_warn_as : int, optional
        The logging level of the driver's warning messages. Default:
        ``logging.WARNING``.

    Raises
    ------
    RuntimeError
        If the CUDA driver is older than 12.9, which has no log.
    """
    global _driver_log_users
    cdef int ver
    if cuda_core_driver_log.mode:
        return
    HANDLE_RETURN(cydriver.cuDriverGetVersion(&ver))
    if ver < 12090:
        raise RuntimeError(f"cuda.core.utils.register requires a CUDA 12.9 or newer driver, found {ver}")
    _check_log_call(cydriver.cuLogsCurrent(&cuda_core_driver_log.it, 0))
    cuda_core_driver_log.tid = cuda_core_thread_id(ver >= _TID_SWITCH_VERSION)
    _driver_log_settings.logger = logger
    _driver_log_settings.error_level = cuda_error_as
    _driver_log_settings.warn_level = cuda_warn_as
    cuda_core_driver_log.mode = _LOG_TO_NOTES if logger is None else _LOG_TO_LOGGER
    with _driver_log_users_lock:
        _driver_log_users += 1


def unregister() -> None:
    """Stop reporting the driver's log messages for the calling thread.

    Undoes :func:`register`. Calling it on a thread that is not registered has
    no effect.
    """
    global _driver_log_users
    if not cuda_core_driver_log.mode:
        return
    cuda_core_driver_log.mode = 0
    _driver_log_settings.logger = None
    with _driver_log_users_lock:
        _driver_log_users -= 1


cdef int _raise_driver_error(cydriver.CUresult error) except -1 nogil:
    cdef const char* name
    cdef const char* desc
    cdef char log_buf[_LOG_DUMP_SIZE + 1]
    cdef Py_ssize_t log_len = 0
    if cuda_core_driver_log.mode == _LOG_TO_NOTES:
        log_len = _dump_thread_lines(log_buf)
    # A context-scoped helper in the handle layer may have recorded why this
    # status needs more explanation (e.g. the caller's context was not restored).
    cdef const char* detail = take_last_error_detail(error)
    name_err = cydriver.cuGetErrorName(error, &name)
    if name_err != cydriver.CUresult.CUDA_SUCCESS:
        raise CUDAError(f"UNEXPECTED ERROR CODE: {error}")
    desc_err = cydriver.cuGetErrorString(error, &desc)
    with gil:
        exc_type = (
            CUDAOutOfMemoryError if error == cydriver.CUresult.CUDA_ERROR_OUT_OF_MEMORY
            else CUDAError
        )
        # TODO: consider lower this to Cython
        expl = DRIVER_CU_RESULT_EXPLANATIONS.get(int(error))
        if expl is not None:
            exc = exc_type(f"{name.decode()}: {expl}")
        elif desc_err != cydriver.CUresult.CUDA_SUCCESS:
            exc = exc_type(name.decode())
        else:
            exc = exc_type(f"{name.decode()}: {desc.decode()}")
        if detail != NULL:
            _attach_detail(exc, detail.decode())
        if log_len:
            for _, message in _parse_driver_log(log_buf[:log_len]):
                if not message.startswith("Returning "):  # already in the message
                    _attach_detail(exc, "driver log: " + message)
        raise exc


cdef int _raise_runtime_error(error) except -1:
    # `_check_error()` reaches this path only for `runtime.cudaError_t` values.
    # Use the enum name directly because Windows hybrid cudart can lag that table.
    name = error.name
    exc_type = CUDAOutOfMemoryError if error == _RUNTIME_OUT_OF_MEMORY else CUDAError
    expl = RUNTIME_CUDA_ERROR_EXPLANATIONS.get(int(error))
    if expl is not None:
        raise exc_type(f"{name}: {expl}")
    desc_err, desc = runtime.cudaGetErrorString(error)
    if desc_err != _RUNTIME_SUCCESS:
        raise exc_type(f"{name}")
    desc = desc.decode()
    raise exc_type(f"{name}: {desc}")


cdef int _raise_nvrtc_status_error(error, handle) except -1:
    err = f"{error}: {nvrtc.nvrtcGetErrorString(error)[1].decode()}"
    if handle is not None:
        _, logsize = nvrtc.nvrtcGetProgramLogSize(handle)
        log = b" " * logsize
        _ = nvrtc.nvrtcGetProgramLog(handle, log)
        err += f", compilation log:\n\n{log.decode('utf-8', errors='backslashreplace')}"
    raise NVRTCError(err)


cdef inline int _check_error(error, handle=None) except?-1:
    if isinstance(error, driver.CUresult):
        return _check_driver_error(error)
    elif isinstance(error, runtime.cudaError_t):
        return _check_runtime_error(error)
    elif isinstance(error, nvrtc.nvrtcResult):
        return _check_nvrtc_error(error, handle=handle)
    else:
        raise RuntimeError(f"Unknown error type: {error}")


def handle_return(result: tuple[Any, ...], handle: object = None) -> Any:
    _check_error(result[0], handle=handle)
    cdef int out_len = len(result)
    if out_len == 1:
        return
    elif out_len == 2:
        return result[1]
    else:
        return result[1:]


cpdef object check_or_create_options(type cls, object options, str options_description="", bint keep_none=False):
    """
    Create the specified options dataclass from a dictionary of options or None.
    """
    if options is None:
        if keep_none:
            return options
        return cls()
    elif isinstance(options, cls):
        return options
    elif isinstance(options, dict):
        return cls(**options)
    else:
        raise TypeError(
            f"The {options_description} must be provided as an object "
            f"of type {cls.__name__} or as a dict with valid {options_description}. "
            f"The provided object is '{options}'."
        )


def _handle_boolean_option(option: bool) -> str:
    """
    Convert a boolean option to a string representation.
    """
    return "true" if bool(option) else "false"


def precondition(checker: Callable[..., None], str what="") -> Callable[..., Any]:
    """
    A decorator that adds checks to ensure any preconditions are met.

    Args:
        checker: The function to call to check whether the preconditions are met. It has
        the same signature as the wrapped function with the addition of the keyword argument `what`.
        what: A string that is passed in to `checker` to provide context information.

    Returns:
        Callable: A decorator that creates the wrapping.
    """

    def outer(wrapped_function: Callable) -> Callable:
        """
        A decorator that actually wraps the function for checking preconditions.
        """

        @functools.wraps(wrapped_function)
        def inner(*args, **kwargs) -> Any:
            """
            Check preconditions and if they are met, call the wrapped function.
            """
            checker(*args, **kwargs, what=what)
            result = wrapped_function(*args, **kwargs)

            return result

        return inner

    return outer


def is_sequence(obj: object) -> bool:
    """
    Check if the given object is a sequence (list or tuple).
    """
    return isinstance(obj, Sequence)


def is_nested_sequence(obj: object) -> bool:
    """
    Check if the given object is a nested sequence (list or tuple with atleast one list or tuple element).
    """
    return is_sequence(obj) and any(is_sequence(elem) for elem in obj)


# Track whether we've already warned about fork method
_fork_warning_checked = False


def reset_fork_warning() -> None:
    """Reset the fork warning check flag for testing purposes.

    This function is intended for use in tests to allow multiple test runs
    to check the warning behavior.
    """
    global _fork_warning_checked
    _fork_warning_checked = False


cdef inline tuple _read_fill_ptr(const char* ptr, Py_ssize_t width):
    """Extract (value, element_size) from a raw pointer of known width."""
    cdef unsigned int val
    if width == 1:
        val = (<uint8_t*>ptr)[0]
    elif width == 2:
        val = (<uint16_t*>ptr)[0]
    elif width == 4:
        val = (<uint32_t*>ptr)[0]
    else:
        raise ValueError(f"value must be 1, 2, or 4 bytes, got {width}")
    return (val, <unsigned int>width)


cpdef tuple _parse_fill_value(value):
    """Parse a fill/memset value into (raw_value, element_size).

    Parameters
    ----------
    value : int or buffer-protocol object
        - int: Must be in range [0, 256). Treated as 1-byte fill.
        - bytes or buffer-protocol: Must be 1, 2, or 4 bytes.

    Returns
    -------
    tuple of (int, int)
        (raw_value, element_size) where element_size is 1, 2, or 4.

    Raises
    ------
    OverflowError
        If int value is outside [0, 256).
    TypeError
        If value is not an int and does not support the buffer protocol.
    ValueError
        If value byte length is not 1, 2, or 4.
    """
    cdef uint8_t byte_val
    cdef Py_buffer buf

    if isinstance(value, int):
        byte_val = value
        return (<unsigned int>byte_val, <unsigned int>1)

    if isinstance(value, bytes):
        return _read_fill_ptr(<const char*><bytes>value, <Py_ssize_t>len(value))

    if PyObject_GetBuffer(value, &buf, PyBUF_SIMPLE) != 0:
        raise TypeError(
            f"value must be an int or support the buffer protocol, "
            f"got {type(value).__name__}"
        )
    try:
        return _read_fill_ptr(<const char*>buf.buf, buf.len)
    finally:
        PyBuffer_Release(&buf)


def check_multiprocessing_start_method() -> None:
    """Check if multiprocessing start method is 'fork' and warn if so."""
    global _fork_warning_checked
    if _fork_warning_checked:
        return
    _fork_warning_checked = True

    # Common warning message parts
    common_message = (
        "CUDA does not support. Forked subprocesses exhibit undefined behavior, "
        "including failure to initialize CUDA contexts and devices. Set the start method "
        "to 'spawn' before creating processes that use CUDA. "
        "Use: multiprocessing.set_start_method('spawn')"
    )

    try:
        start_method = multiprocessing.get_start_method()
        if start_method == "fork":
            message = f"multiprocessing start method is 'fork', which {common_message}"
            warnings.warn(message, UserWarning, stacklevel=3)
    except RuntimeError:
        # get_start_method() can raise RuntimeError if start method hasn't been set
        # In this case, default is 'fork' on Linux, so we should warn
        if platform.system() == "Linux":
            message = (
                f"multiprocessing start method is not set and defaults to 'fork' on Linux, "
                f"which {common_message}"
            )
            warnings.warn(message, UserWarning, stacklevel=3)
