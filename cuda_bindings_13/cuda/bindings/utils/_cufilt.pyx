# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Python binding to the CUDA C++ name demangler (__cu_demangle) from the
# static libcufilt library that ships with the CUDA Toolkit, see
# https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#library-availability

from libc.stdlib cimport free


cdef extern from "nv_decode.h" nogil:
    char* __cu_demangle(const char* id, char* output_buffer, size_t* length, int* status)


def demangle(name: str | bytes) -> str:
    """Demangle a CUDA C++ symbol name. This calls ``__cu_demangle`` from the
    CUDA Toolkit's ``libcufilt`` library.

    Parameters
    ----------
    name : str or bytes
        A mangled symbol name, for example ``"_Z3addPfS_S_"``. A ``str`` is
        encoded as UTF-8.

    Returns
    -------
    str
        The demangled name, for example ``"add(float *, float *, float *)"``.

    Raises
    ------
    TypeError
        If ``name`` is neither ``str`` nor ``bytes``.
    ValueError
        If ``name`` contains a NUL character or is not a valid mangled name.
    MemoryError
        If the demangler fails to allocate memory.

    Notes
    -----
    Currently available on Linux only.
    """
    cdef bytes name_bytes
    if isinstance(name, str):
        name_bytes = (<str>name).encode("utf-8")
    elif isinstance(name, bytes):
        name_bytes = <bytes>name
    else:
        raise TypeError(f"name must be str or bytes, not {type(name).__name__}")
    if b"\0" in name_bytes:
        raise ValueError(f"name must not contain NUL characters: {name!r}")

    cdef const char* c_name = name_bytes
    cdef char* result = NULL
    cdef int status = 0
    # Pass a NULL output buffer so that the demangler allocates the result
    # itself; it must then be released with free() from the same C runtime.
    with nogil:
        result = __cu_demangle(c_name, NULL, NULL, &status)

    if status != 0 or result == NULL:
        if status == -1:
            raise MemoryError(f"__cu_demangle failed to allocate memory for {name!r}")
        if status == -2:
            raise ValueError(f"not a valid mangled name: {name!r}")
        if status == -3:
            raise ValueError(f"__cu_demangle rejected its arguments for {name!r}")
        raise RuntimeError(f"__cu_demangle failed for {name!r} with status {status}")

    try:
        return result.decode("utf-8")
    finally:
        free(result)
