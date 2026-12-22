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

// Own one driver retain without publishing it to the primary-context cache.
// The caller has released the GIL and holds no C++ lock.
ContextHandle
retain_primary_context(int device_id)
{
    // Allocate the box before retaining so allocation failure cannot leak a retain.
    // clang-format off
    auto box = std::shared_ptr<ContextBox>(
        new ContextBox{nullptr, {}},
        [device_id](const ContextBox *b) {
            if (b->resource) {
                GILReleaseGuard gil;
                pw_cuDevicePrimaryCtxRelease(device_id);
            }
            delete b;
        }
    );
    // clang-format on
    CUcontext ctx = nullptr;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuDevicePrimaryCtxRetain, &ctx, device_id))) {
        return {};
    }
    box->resource = ctx;
    return ContextHandle(box, &box->resource);
}

// Wrap the CUcontext view of a green context that cuda.core just created, and
// register the box so later lookups find it. registry must be the result of
// context_registry(), so the registry is already initialized when the box's
// deleter runs.
//
// There is deliberately no lookup first. A green box erases its entry before
// its green context is destroyed, and plain handles are never registered, so
// no live entry can exist for the address of a context that was just created.
// Returning an existing handle here would discard h_green_ctx and destroy the
// new green context when the caller returns (#3533).
ContextHandle
register_green_context(
    HandleRegistry<CUcontext, ContextHandle> &registry, CUcontext ctx, const GreenCtxHandle &h_green_ctx
)
{
    // clang-format off
    auto box = std::shared_ptr<const ContextBox>(
        new ContextBox{ctx, h_green_ctx},
        [](const ContextBox *b) {
            context_registry().unregister_handle(b->resource);
            delete b;
        }
    );
    // clang-format on
    ContextHandle h(box, &box->resource);
    registry.register_handle(ctx, h);
    return h;
}
}  // namespace

// Only owning handles are findable: a retained primary context in
// primary_context_cache, or a green context's box in context_registry(). Any
// other context gets a new plain handle that is not registered. It carries no
// metadata, and Context compares raw CUcontext values, so sharing it would
// gain nothing. A registered plain handle could outlive its context and later
// be returned for a new green context at the same address, dropping that
// context's only owner (#3533).
ContextHandle
create_context_handle_ref(CUcontext ctx)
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
    auto box = std::make_shared<const ContextBox>(ContextBox{ctx, {}});
    return ContextHandle(box, &box->resource);
}

ContextHandle
create_context_handle_from_green_ctx(const GreenCtxHandle &h_green_ctx)
{
    // Initialize the registry before constructing the context box, so its
    // deleter never has to initialize it. If initialization fails, the caller
    // still owns the green context and will release it while unwinding.
    auto &registry = context_registry();
    GILReleaseGuard gil;
    if (!h_green_ctx) {
        return {};
    }
    CUcontext ctx = nullptr;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuCtxFromGreenCtx, &ctx, as_cu(h_green_ctx)))) {
        return {};
    }

    return register_green_context(registry, ctx, h_green_ctx);
}

GreenCtxHandle
get_context_green_ctx(const ContextHandle &h) noexcept
{
    if (!h) {
        return {};
    }
    return get_box(h)->h_green_ctx;
}

#ifdef _WIN32
namespace {
// The sticky error of the device's primary context, or CUDA_SUCCESS when that
// context is inactive or healthy. An inactive primary context cannot hold a
// sticky error, so it is not retained just to be probed.
CUresult
primary_context_sticky_error(CUdevice dev)
{
    unsigned int flags = 0;
    int active = 0;
    CUresult status = DRIVER_CALL(cuDevicePrimaryCtxGetState, dev, &flags, &active);
    if (status != CUDA_SUCCESS || !active) {
        return status;
    }
    // Reuse cuda.core's retain if there is one. Otherwise borrow the active
    // context only for the duration of the probe.
    ContextHandle h_primary = lookup_primary_context(static_cast<int>(dev));
    if (!h_primary) {
        h_primary = retain_primary_context(static_cast<int>(dev));
        if (!h_primary) {
            return err;
        }
    }
    // Unlike querying the default stream, this observes the context error
    // without invalidating captures in the primary context.
    return invoke_in_context(h_primary, []() noexcept {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        return DRIVER_CALL(cuMemGetInfo, &free_bytes, &total_bytes);
    });
}
}  // namespace
#endif

GreenCtxHandle
create_green_ctx_handle(CUdevResource *resources, unsigned int nbResources, CUdevice dev, unsigned int flags)
{
    GILReleaseGuard gil;
#ifdef _WIN32
    // The Windows driver's cuGreenCtxCreate dereferences NULL instead of
    // returning the sticky error when the device's primary context is
    // poisoned (#3888).
    if (CUDA_SUCCESS != (err = primary_context_sticky_error(dev))) {
        return {};
    }
#endif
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

ContextHandle
get_primary_context(int device_id)
{
    if (ContextHandle h = lookup_primary_context(device_id)) {
        return h;
    }
    // Retain with no lock held: the driver call can run Python. If another
    // thread publishes first, h drops the extra retain outside the lock.
    GILReleaseGuard gil;
    ContextHandle h = retain_primary_context(device_id);
    if (!h) {
        return {};
    }
    return publish_primary_context(device_id, as_cu(h), h);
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
