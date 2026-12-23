# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from libc.stdint cimport intptr_t
from libcpp cimport vector


# The largest supported scalar is a complex double. Tensor maps use their own storage.
cdef union ScalarSlot:
    double real_imag[2]
    intptr_t pointer


cdef class ParamHolder:

    cdef:
        vector.vector[ScalarSlot] data
        vector.vector[void*] data_addresses
        object kernel_args
        readonly intptr_t ptr
