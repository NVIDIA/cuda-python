// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

// Logging (driver log callback and error notes). See logging.hpp.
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
#include "logging.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuda_core::rt {

namespace {

constexpr int kDefaultBufferSize = 10;
// Performance hint: current drivers cap log lines at 255 chars (not an ABI
// guarantee). Reserving 256 avoids callback allocations; std::string still grows if needed.
constexpr std::size_t kSlotReserveHint = 256;

std::atomic<int> g_buffer_size{kDefaultBufferSize};

// The switch: non-null iff registered. Guarded by reg_mutex() for writes, so
// register/unregister never run concurrently and two callbacks are never
// registered. Read lock-free.
std::atomic<CUlogsCallbackHandle> g_handle{nullptr};

// Trivially destructible per-thread lifetime state: remains safe to read after
// ~LogBuffer() runs on an exiting thread, until the thread is completely gone.
enum class BufState : unsigned char { unset, live, dead };
static_assert(std::is_trivially_destructible_v<BufState>);
thread_local BufState t_buf_state = BufState::unset;

// Per-thread ring buffer. Resized only on first use or buffer_size change;
// writes overwrite existing slots in O(1) with no allocation.
struct LogBuffer {
    std::vector<std::string> slots;
    std::size_t next = 0;
    std::size_t count = 0;

    LogBuffer() noexcept { t_buf_state = BufState::live; }
    ~LogBuffer() { t_buf_state = BufState::dead; }
};

// Returns this thread's buffer, or nullptr once it has been destroyed.
// Checks t_buf_state first so a late callback never touches a destroyed buffer.
LogBuffer *
current_buffer() noexcept
{
    if (t_buf_state == BufState::dead) {
        return nullptr;
    }
    thread_local LogBuffer buf;
    return &buf;
}

void
resize_buffer(LogBuffer &buf, std::size_t limit)
{
    const std::size_t kept = std::min(buf.count, limit);
    std::vector<std::string> resized(limit);
    for (std::size_t i = kept; i < limit; ++i) {
        resized[i].reserve(kSlotReserveHint);
    }
    if (kept > 0) {
        const std::size_t old_size = buf.slots.size();
        const std::size_t start = (buf.next + old_size - kept) % old_size;
        for (std::size_t i = 0; i < kept; ++i) {
            resized[i] = std::move(buf.slots[(start + i) % old_size]);
        }
    }
    buf.slots = std::move(resized);
    buf.count = kept;
    buf.next = kept % limit;
}

// Guards only driver_log_register_callback() and
// driver_log_unregister_callback(), so that two threads never call
// cuLogsRegisterCallback/cuLogsUnregisterCallback at the same time. The log
// callback does not take it.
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
        LogBuffer *buf = current_buffer();
        if (buf == nullptr) {
            return;
        }
        // FIFO: keep the newest buffer_size lines.
        const auto limit = static_cast<std::size_t>(g_buffer_size.load());
        if (limit == 0) {
            return;
        }
        if (buf->slots.size() != limit) {
            resize_buffer(*buf, limit);
        }
        buf->slots[buf->next].assign(message, length);
        buf->next = (buf->next + 1) % limit;
        if (buf->count < limit) {
            ++buf->count;
        }
    }
    // NOLINTNEXTLINE(bugprone-empty-catch): the callback must not throw.
    catch (...) {
        // Out of memory: drop this line. The callback must not throw.
    }
}

}  // namespace

CUresult
driver_log_register_callback() noexcept
{
    // Resolve before the lock: filling the table acquires the GIL.
    auto fn = DRIVER_FN(cuLogsRegisterCallback);
    std::scoped_lock lock(reg_mutex());
    if (g_handle.load() != nullptr) {
        return CUDA_SUCCESS;
    }
    CUlogsCallbackHandle handle = nullptr;
    CUresult status = fn(on_driver_log, nullptr, &handle);
    if (status == CUDA_SUCCESS) {
        g_handle.store(handle);
    }
    return status;
}

CUresult
driver_log_unregister_callback() noexcept
{
    if (g_handle.load() == nullptr) {
        return CUDA_SUCCESS;
    }
    auto fn = DRIVER_FN(cuLogsUnregisterCallback);
    std::scoped_lock lock(reg_mutex());
    CUlogsCallbackHandle handle = g_handle.load();
    if (handle == nullptr) {
        return CUDA_SUCCESS;
    }
    // Returns after the driver stops calling on_driver_log.
    CUresult status = fn(handle);
    if (status == CUDA_SUCCESS) {
        g_handle.store(nullptr);
    }
    return status;
}

bool
driver_log_is_registered() noexcept
{
    return g_handle.load() != nullptr;
}

int
driver_log_get_error_note_buffer_size() noexcept
{
    return g_buffer_size.load();
}

void
driver_log_set_error_note_buffer_size(int n) noexcept
{
    g_buffer_size.store(n);
}

void
driver_log_drain_error_notes(std::vector<std::string> &out) noexcept
{
    out.clear();
    if (t_buf_state != BufState::live) {
        return;
    }
    LogBuffer *buf = current_buffer();
    if (buf == nullptr || buf->count == 0) {
        return;
    }
    const std::size_t size = buf->slots.size();
    const std::size_t start = (buf->next + size - buf->count) % size;
    try {
        out.reserve(buf->count);
        for (std::size_t i = 0; i < buf->count; ++i) {
            out.push_back(buf->slots[(start + i) % size]);
        }
    }
    // NOLINTNEXTLINE(bugprone-empty-catch): drain is noexcept on the error path.
    catch (...) {
        // Out of memory: return any notes already copied and still clear below.
    }
    buf->count = 0;
    buf->next = 0;
}

}  // namespace cuda_core::rt
