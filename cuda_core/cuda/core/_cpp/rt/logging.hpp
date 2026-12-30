// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <string>
#include <vector>

namespace cuda_core::rt {

// ============================================================================
// Driver log error notes (issue 671)
//
// A process-wide switch registers a driver log callback (cuLogsRegisterCallback,
// CUDA 12.9). The driver calls it once per log line. The callback keeps the
// newest lines of each thread in a thread-local buffer. When a cuda.core driver call fails, the Cython error
// path drains this thread's buffer and attaches the lines to the CUDAError
// as notes. A successful call does nothing.
//
// The Cython layer gates register/unregister on the driver version, so the
// driver provides cuLogsRegisterCallback and cuLogsUnregisterCallback whenever
// they are called. No function raises; register/unregister return the
// driver's status for the caller to pass to HANDLE_RETURN.
// ============================================================================

// Register the callback. Idempotent: returns CUDA_SUCCESS if already registered.
CUresult driver_log_register_callback() noexcept;

// Unregister the callback. Not registered: a silent no-op.
CUresult driver_log_unregister_callback() noexcept;

// Whether the callback is registered. Lock-free.
bool driver_log_is_registered() noexcept;

// The most log lines each thread keeps (default 10). When the buffer is full,
// a new line drops the oldest one. The caller checks
// 1 <= n <= _MAX_ERROR_NOTE_BUFFER_SIZE (1000).
int driver_log_get_error_note_buffer_size() noexcept;
void driver_log_set_error_note_buffer_size(int n) noexcept;

// Copy this thread's log lines, oldest first, into `out` and clear the buffer.
void driver_log_drain_error_notes(std::vector<std::string> &out) noexcept;

}  // namespace cuda_core::rt
