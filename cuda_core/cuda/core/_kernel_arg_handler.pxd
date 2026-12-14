# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from libc.stdint cimport intptr_t
from libcpp cimport vector


cdef extern from *:
    """
    #include <cstddef>

    struct alignas(16) _ParamSlot {
        unsigned char bytes[16];
    };
    """
    ctypedef struct _ParamSlot:
        unsigned char bytes[16]


cdef class ParamHolder:

    cdef:
        vector.vector[_ParamSlot] data
        vector.vector[void*] data_addresses
        object kernel_args
        readonly intptr_t ptr


cdef bint try_pack_launch_params(tuple kernel_args, void*** out_ptrs) except -1
cdef void release_launch_param_buffers() noexcept nogil
