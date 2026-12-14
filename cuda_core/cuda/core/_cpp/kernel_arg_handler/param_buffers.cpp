// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "param_buffers.hpp"

#include <cstring>

namespace cuda_core::kernel_arg_handler {

void
LaunchParamBuffers::resize_safe_extract_data(std::size_t n, ParamSlot **out_values, void ***out_ptrs)
{
    if (n <= kLaunchParamInlineCapacity) {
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

LaunchParamBuffers &
tls_launch_param_buffers() noexcept
{
    static thread_local LaunchParamBuffers buffers;
    return buffers;
}

Py_ssize_t
pack_primitive_params(PyObject *tuple_obj, ParamSlot *values, void **ptrs, Py_ssize_t start, Py_ssize_t n)
{
    for (Py_ssize_t i = start; i < n; ++i) {
        PyObject *arg = PyTuple_GET_ITEM(tuple_obj, i);
        PyTypeObject *tp = Py_TYPE(arg);
        if (tp == &PyLong_Type) {
            Py_ssize_t v = PyLong_AsSsize_t(arg);
            if (v == -1 && PyErr_Occurred()) {
                return -1;
            }
            auto iv = static_cast<std::intptr_t>(v);
            std::memcpy(values[i].bytes, &iv, sizeof(iv));
            ptrs[i] = values[i].bytes;
        }
        else if (tp == &PyFloat_Type) {
            double dv = PyFloat_AS_DOUBLE(arg);
            std::memcpy(values[i].bytes, &dv, sizeof(dv));
            ptrs[i] = values[i].bytes;
        }
        else if (tp == &PyBool_Type) {
            bool bv = (arg == Py_True);
            std::memcpy(values[i].bytes, &bv, sizeof(bv));
            ptrs[i] = values[i].bytes;
        }
        else {
            return i;
        }
    }
    return n;
}

}  // namespace cuda_core::kernel_arg_handler
