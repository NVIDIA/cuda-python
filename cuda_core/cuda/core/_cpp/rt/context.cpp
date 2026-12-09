// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "py.hpp"
#include "api.hpp"
#include "context_scope.hpp"
#include "driver_api.hpp"
#include "error.hpp"
#include "internal.hpp"
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace cuda_core::rt {

using namespace detail;

namespace detail {
// Make a context current and record the state needed to restore it.
// An empty handle is a no-op: the operation runs in the caller's current
// context, and nothing is restored on exit. invoke_in_context and
// invoke_in_context_or_undo reject empty handles before getting here; only
// graph_node_set_params relies on the no-op (pre-13.2 node updates run in the
// caller's context).
CUresult
enter_context(const ContextHandle &h_context, CUcontext *previous, int *changed) noexcept
{
    *previous = nullptr;
    *changed = 0;
    clear_last_error_detail();
    CUcontext target = as_cu(h_context);
    if (!target) {
        return CUDA_SUCCESS;
    }

    GILReleaseGuard gil;
    CUresult status = DRIVER_CALL(cuCtxGetCurrent, previous);
    if (status != CUDA_SUCCESS || *previous == target) {
        return status;
    }
    status = DRIVER_CALL(cuCtxSetCurrent, target);
    *changed = status == CUDA_SUCCESS;
    return status;
}

// Restore the caller's context. Returns the restoration status.
CUresult
restore_context(CUcontext previous) noexcept
{
    GILReleaseGuard gil;
    return DRIVER_CALL(cuCtxSetCurrent, previous);
}
// Restore the previous context and preserve an earlier operation error. The
// operation error, if any, is returned; otherwise the restoration status is.
// Either way a restoration failure is recorded as the detail of the returned
// status, so the eventual CUDAError explains it (see take_last_error_detail()).
CUresult
exit_context(CUcontext previous, int changed, CUresult operation_status) noexcept
{
    CUresult restore_status = changed ? restore_context(previous) : CUDA_SUCCESS;
    if (restore_status == CUDA_SUCCESS) {
        return operation_status;
    }
    note_context_not_restored(previous, operation_status, restore_status);
    return operation_status != CUDA_SUCCESS ? operation_status : restore_status;
}
}  // namespace detail

// Synchronize the provided context.
CUresult
context_synchronize(const ContextHandle &h_context) noexcept
{
    GILReleaseGuard gil;
    return invoke_in_context(h_context, []() noexcept { return DRIVER_FN(cuCtxSynchronize)(); });
}

// Query the stream priority range for the provided context.
CUresult
context_get_stream_priority_range(const ContextHandle &h_context, int *least_priority, int *greatest_priority) noexcept
{
    GILReleaseGuard gil;
    return invoke_in_context(h_context, [&]() noexcept {
        return DRIVER_CALL(cuCtxGetStreamPriorityRange, least_priority, greatest_priority);
    });
}

// Query the device of the provided context.
CUresult
context_get_device(const ContextHandle &h_context, CUdevice *device) noexcept
{
    return invoke_in_context(h_context, [&]() noexcept { return DRIVER_CALL(cuCtxGetDevice, device); });
}

// ============================================================================
// Context Handles
// ============================================================================

namespace {
struct ContextBox {
    CUcontext resource;
    GreenCtxHandle h_green_ctx;
};

struct GreenCtxBox {
    CUgreenCtx resource;
};

const ContextBox *
get_box(const ContextHandle &h) noexcept
{
    const CUcontext *p = h.get();
    return reinterpret_cast<const ContextBox *>(reinterpret_cast<const char *>(p) - offsetof(ContextBox, resource));
}

// See REGISTRY_DESIGN.md (Level 1: Driver Handle -> Resource Handle).
// Holds green contexts only. Primary contexts cuda.core has retained live in
// primary_context_cache, and plain handles are never registered.
// Never destroyed: a thread still in nogil code, or a handle deleter, can reach
// it during static destruction. See "Process-wide state" in REGISTRY_DESIGN.md.
HandleRegistry<CUcontext, ContextHandle> &
context_registry()
{
    static auto *registry = new HandleRegistry<CUcontext, ContextHandle>;
    return *registry;
}

// Process-wide cache of the primary contexts cuda.core has retained: one
// owning handle per device, indexed by device ID and filled on first use. A
// slot is written once and holds its retain until process exit.
// mutex guards entries. Hold it for the vector access only: never across a
// driver call, a report, or the release of a handle.
struct PrimaryContextEntry {
    CUcontext ctx = nullptr;
    ContextHandle h;
};
struct PrimaryContextCache {
    std::mutex mutex;
    std::vector<PrimaryContextEntry> entries;
};

// Never destroyed, so a cached box's deleter never runs and its retain lasts
// until process teardown. Destroying the cache at exit would release the
// retains from static destructors after Python has finalized, and a thread
// still in nogil code could reach a destroyed mutex or vector. The static
// pointer keeps the memory reachable for leak checkers.
PrimaryContextCache &
primary_context_cache()
{
    static auto *cache = new PrimaryContextCache;
    return *cache;
}

// The cached primary context of a device, or an empty handle.
ContextHandle
lookup_primary_context(int device_id)
{
    const auto index = static_cast<size_t>(device_id);
    PrimaryContextCache &cache = primary_context_cache();
    std::scoped_lock lock(cache.mutex);
    if (index < cache.entries.size()) {
        return cache.entries[index].h;
    }
    return {};
}

// The cached primary context whose driver handle is ctx, or an empty handle.
ContextHandle
find_primary_context(CUcontext ctx)
{
    PrimaryContextCache &cache = primary_context_cache();
    std::scoped_lock lock(cache.mutex);
    for (const PrimaryContextEntry &entry : cache.entries) {
        if (entry.ctx == ctx) {
            return entry.h;
        }
    }
    return {};
}

// Store h as the primary context of a device unless another thread already
// stored one. Returns the handle that is cached afterwards.
ContextHandle
publish_primary_context(int device_id, CUcontext ctx, const ContextHandle &h)
{
    const auto index = static_cast<size_t>(device_id);
    PrimaryContextCache &cache = primary_context_cache();
    std::scoped_lock lock(cache.mutex);
    if (index >= cache.entries.size()) {
        cache.entries.resize(index + 1);
    }
    PrimaryContextEntry &entry = cache.entries[index];
    if (!entry.h) {
        entry = PrimaryContextEntry{ctx, h};
    }
    return entry.h;
}

// Create a context handle reference, with optional green context as source.
// Only owning handles are findable: a retained primary context in
// primary_context_cache, or a green context's box in context_registry(). Any
// other context gets a new plain handle that is not registered. It carries no
// metadata, and Context compares raw CUcontext values, so sharing it would
// gain nothing. A registered plain handle could outlive its context and later
// be returned for a new green context at the same address, dropping that
// context's only owner (#3533).
ContextHandle
create_context_handle_ref(CUcontext ctx, GreenCtxHandle h_green_ctx)
{
    if (!ctx) {
        return {};
    }
    if (auto h = find_primary_context(ctx)) {
        return h;
    }
    // A live entry is a green context's box. Its deleter erases the entry
    // before the green context can be destroyed, so the entry cannot belong to
    // an earlier context at a reused address.
    if (auto h = context_registry().lookup(ctx)) {
        return h;
    }
    if (!h_green_ctx) {
        auto box = std::make_shared<const ContextBox>(ContextBox{ctx, {}});
        return ContextHandle(box, &box->resource);
    }
    // clang-format off
    auto box = std::shared_ptr<const ContextBox>(
        new ContextBox{ctx, std::move(h_green_ctx)},
        [](const ContextBox *b) {
            context_registry().unregister_handle(b->resource);
            delete b;
        }
    );
    // clang-format on
    ContextHandle h(box, &box->resource);
    context_registry().register_handle(ctx, h);
    return h;
}
}  // namespace

ContextHandle
create_context_handle_ref(CUcontext ctx)
{
    return create_context_handle_ref(ctx, {});
}

ContextHandle
create_context_handle_from_green_ctx(const GreenCtxHandle &h_green_ctx)
{
    GILReleaseGuard gil;
    if (!h_green_ctx) {
        return {};
    }
    CUcontext ctx = nullptr;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuCtxFromGreenCtx, &ctx, as_cu(h_green_ctx)))) {
        return {};
    }

    return create_context_handle_ref(ctx, h_green_ctx);
}

GreenCtxHandle
get_context_green_ctx(const ContextHandle &h) noexcept
{
    if (!h) {
        return {};
    }
    return get_box(h)->h_green_ctx;
}

GreenCtxHandle
create_green_ctx_handle(CUdevResource *resources, unsigned int nbResources, CUdevice dev, unsigned int flags)
{
    GILReleaseGuard gil;
    CUdevResourceDesc desc = nullptr;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuDevResourceGenerateDesc, &desc, resources, nbResources))) {
        return {};
    }

    CUgreenCtx green_ctx = nullptr;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuGreenCtxCreate, &green_ctx, desc, dev, flags))) {
        return {};
    }

    // clang-format off
    auto box = std::shared_ptr<const GreenCtxBox>(
        new GreenCtxBox{green_ctx},
        [](const GreenCtxBox *b) {
            GILReleaseGuard gil;
            pw_cuGreenCtxDestroy(b->resource);
            delete b;
        }
    );
    // clang-format on
    return GreenCtxHandle(box, &box->resource);
}

GreenCtxHandle
create_green_ctx_handle_ref(CUgreenCtx green_ctx)
{
    if (!green_ctx) {
        return {};
    }
    auto box = std::make_shared<const GreenCtxBox>(GreenCtxBox{green_ctx});
    return GreenCtxHandle(box, &box->resource);
}

ContextHandle
get_primary_context(int device_id)
{
    ContextHandle h = lookup_primary_context(device_id);
    if (!h) {
        // Not retained yet. Retain with no lock held: the driver call can run
        // Python (see driver_api.hpp).
        GILReleaseGuard gil;
        CUcontext ctx;
        if (CUDA_SUCCESS != (err = DRIVER_CALL(cuDevicePrimaryCtxRetain, &ctx, device_id))) {
            return {};
        }

        // clang-format off
        auto box = std::shared_ptr<const ContextBox>(
            new ContextBox{ctx, {}},
            [device_id](const ContextBox *b) {
                GILReleaseGuard gil;
                pw_cuDevicePrimaryCtxRelease(device_id);
                delete b;
            }
        );
        // clang-format on
        // If another thread published first, its handle is returned and this
        // thread's box dies at the end of this block, outside the lock and
        // with the GIL still released, which drops the extra retain.
        h = publish_primary_context(device_id, ctx, ContextHandle(box, &box->resource));
    }

    return h;
}

ContextHandle
get_current_context()
{
    GILReleaseGuard gil;
    CUcontext ctx = nullptr;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuCtxGetCurrent, &ctx))) {
        return {};
    }
    if (!ctx) {
        return {};  // No current context (not an error)
    }
    return create_context_handle_ref(ctx);
}

}  // namespace cuda_core::rt
