// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

// Driver log error notes. See driver_log.hpp.
//
// The callback runs on the thread that made the failing driver call, under the
// driver's log lock. It makes no driver call, takes no GIL and never throws.
// Every thread keeps its own buffer, so the callback and the drain on one
// thread never race. The switch is process-wide: g_handle is non-null iff the
// callback is registered.
//
// ASSUMPTION: the driver calls the callback on the thread that made the failing
// call, before it returns. The CUDA docs do not guarantee this. If the callback
// thread differs from the driver call thread, notes are missing; the error is
// unaffected.

#include "driver_api.hpp"
#include "driver_log.hpp"
#include <atomic>
#include <cstddef>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace cuda_core::rt {

namespace {

constexpr int kDefaultBufferSize = 10;

std::atomic<int> g_buffer_size{kDefaultBufferSize};

// The switch: non-null iff registered. Guarded by reg_mutex() for writes, so
// register/unregister never run concurrently and two callbacks are never
// registered. Read lock-free.
std::atomic<CUlogsCallbackHandle> g_handle{nullptr};

// This thread's log lines, oldest first. The driver calls on_driver_log once
// per line. Uses std::vector (not std::deque) so empty buffers allocate nothing
// and error_note_drain() can O(1) swap with the caller's vector; buffer_size is
// small (default 10), so erasing from the front only shifts a few strings.
thread_local std::vector<std::string> t_msgs;

// Guards only error_note_register() and error_note_unregister(), so that two
// threads never call cuLogsRegisterCallback/cuLogsUnregisterCallback at the
// same time. The log callback does not take it.
// Never destroyed. See "Process-wide state" in REGISTRY_DESIGN.md.
std::mutex &
reg_mutex() noexcept
{
    alignas(std::mutex) static unsigned char storage[sizeof(std::mutex)];
    static auto *mutex = new (storage) std::mutex;
    return *mutex;
}

void CUDA_CB
on_driver_log(void * /*data*/, CUlogLevel /*level*/, char *message, std::size_t length) noexcept
{
    try {
        // FIFO: keep the newest buffer_size lines.
        const auto limit = static_cast<std::size_t>(g_buffer_size.load());
        while (t_msgs.size() >= limit) {
            t_msgs.erase(t_msgs.begin());
        }
        t_msgs.emplace_back(message, length);
    }
    // NOLINTNEXTLINE(bugprone-empty-catch): the callback must not throw.
    catch (...) {
        // Out of memory: drop this line. The callback must not throw.
    }
}

}  // namespace

CUresult
error_note_register() noexcept
{
    // Resolve the table before the lock: a fill acquires the GIL.
    if (!ensure_fn_table(FnTable::driver)) {
        report_unavailable_fn(FnTable::driver, "cuLogsRegisterCallback");
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    std::scoped_lock lock(reg_mutex());
    if (g_handle.load() != nullptr) {
        return CUDA_SUCCESS;
    }
    if (p_cuLogsRegisterCallback == nullptr) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUlogsCallbackHandle handle = nullptr;
    CUresult status = p_cuLogsRegisterCallback(on_driver_log, nullptr, &handle);  // raw: under reg_mutex()
    if (status == CUDA_SUCCESS) {
        g_handle.store(handle);
    }
    return status;
}

CUresult
error_note_unregister() noexcept
{
    if (!ensure_fn_table(FnTable::driver)) {
        report_unavailable_fn(FnTable::driver, "cuLogsUnregisterCallback");
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    std::scoped_lock lock(reg_mutex());
    CUlogsCallbackHandle handle = g_handle.load();
    if (handle == nullptr) {
        return CUDA_SUCCESS;
    }
    if (p_cuLogsUnregisterCallback == nullptr) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    // Returns after the driver stops calling on_driver_log.
    CUresult status = p_cuLogsUnregisterCallback(handle);  // raw: under reg_mutex()
    if (status == CUDA_SUCCESS) {
        g_handle.store(nullptr);
    }
    return status;
}

bool
error_note_is_registered() noexcept
{
    return g_handle.load() != nullptr;
}

int
error_note_get_buffer_size() noexcept
{
    return g_buffer_size.load();
}

void
error_note_set_buffer_size(int n) noexcept
{
    g_buffer_size.store(n);
}

void
error_note_drain(std::vector<std::string> &out) noexcept
{
    out.swap(t_msgs);
    t_msgs.clear();  // in case `out` was not empty
}

}  // namespace cuda_core::rt
