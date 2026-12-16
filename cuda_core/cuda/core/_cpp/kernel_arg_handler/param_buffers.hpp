// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <Python.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cuda_core::kernel_arg_handler {

inline constexpr std::size_t kParamSlotBytes = 16;
inline constexpr std::size_t kLaunchParamInlineCapacity = 512;

// 16-byte-aligned slot holding any supported kernel scalar value.
struct alignas(kParamSlotBytes) ParamSlot {
    unsigned char bytes[kParamSlotBytes];
};

// Minimal fp16 storage representation borrowed from cuda_fp16.h for copying
// float16 scalars on the host without requiring toolkit fp16 headers.
struct alignas(2) HalfRaw {
    unsigned short x;
};

static_assert(
    sizeof(std::complex<double>) <= sizeof(ParamSlot), "ParamSlot must fit the largest supported scalar type"
);
static_assert(
    alignof(std::complex<double>) <= alignof(ParamSlot), "ParamSlot must satisfy the strictest scalar alignment"
);
static_assert(sizeof(std::intptr_t) == sizeof(Py_ssize_t), "expected pointer-sized Py_ssize_t");

// Per-thread reusable value and pointer buffers for launch().
//
// Keeps inline storage for up to kLaunchParamInlineCapacity arguments (zero
// heap allocations on common launches) and grows overflow std::vectors on
// demand to each thread's high-water mark for wider kernels. Guarded by in_use
// so a reentrant launch on the same thread falls back to an owned ParamHolder.
struct LaunchParamBuffers {
    ParamSlot inline_values[kLaunchParamInlineCapacity]{};
    void *inline_ptrs[kLaunchParamInlineCapacity]{};
    std::vector<ParamSlot> overflow_values;
    std::vector<void *> overflow_ptrs;
    bool in_use = false;

    void resize_safe_extract_data(std::size_t n, ParamSlot **out_values, void ***out_ptrs);
};

LaunchParamBuffers &tls_launch_param_buffers() noexcept;

// Pack a contiguous run of exact Python int / float / bool elements from
// tuple_obj[start:n] into values/ptrs using borrowed tuple references.
// Returns the index of the first non-primitive element (or n if all elements
// were packed), or -1 if a Python exception (e.g. OverflowError) was set.
Py_ssize_t pack_primitive_params(PyObject *tuple_obj, ParamSlot *values, void **ptrs, Py_ssize_t start, Py_ssize_t n);

}  // namespace cuda_core::kernel_arg_handler
