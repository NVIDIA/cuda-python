// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "py.hpp"
#include "api.hpp"
#include "driver_api.hpp"
#include "error.hpp"
#include "internal.hpp"
#include <cstddef>
#include <memory>
#include <utility>

namespace cuda_core::rt {

using namespace detail;

// ============================================================================
// Library Handles
// ============================================================================

namespace {
struct LibraryBox {
    CUlibrary resource;
};
}  // namespace

LibraryHandle
create_library_handle_from_file(const char *path)
{
    GILReleaseGuard gil;
    CUlibrary library;
    if (CUDA_SUCCESS !=
        (err = DRIVER_CALL(cuLibraryLoadFromFile, &library, path, nullptr, nullptr, 0, nullptr, nullptr, 0))) {
        return {};
    }

    // clang-format off
    auto box = std::shared_ptr<const LibraryBox>(
        new LibraryBox{library},
        [](const LibraryBox *b) {
            GILReleaseGuard gil;
            // TODO: re-enable once LibraryBox tracks its owning context
            // p_cuLibraryUnload(b->resource);
            delete b;
        }
    );
    // clang-format on
    return LibraryHandle(box, &box->resource);
}

LibraryHandle
create_library_handle_from_data(const void *data)
{
    GILReleaseGuard gil;
    CUlibrary library;
    if (CUDA_SUCCESS !=
        (err = DRIVER_CALL(cuLibraryLoadData, &library, data, nullptr, nullptr, 0, nullptr, nullptr, 0))) {
        return {};
    }

    // clang-format off
    auto box = std::shared_ptr<const LibraryBox>(
        new LibraryBox{library},
        [](const LibraryBox *b) {
            GILReleaseGuard gil;
            // TODO: re-enable once LibraryBox tracks its owning context
            // p_cuLibraryUnload(b->resource);
            delete b;
        }
    );
    // clang-format on
    return LibraryHandle(box, &box->resource);
}

LibraryHandle
create_library_handle_ref(CUlibrary library)
{
    auto box = std::make_shared<const LibraryBox>(LibraryBox{library});
    return LibraryHandle(box, &box->resource);
}

// ============================================================================
// Kernel Handles
// ============================================================================

namespace {
struct KernelBox {
    CUkernel resource;
    LibraryHandle h_library;
};
}  // namespace

static const KernelBox *
get_box(const KernelHandle &h)
{
    const CUkernel *p = h.get();
    return reinterpret_cast<const KernelBox *>(reinterpret_cast<const char *>(p) - offsetof(KernelBox, resource));
}

// See REGISTRY_DESIGN.md (Level 1: Driver Handle -> Resource Handle)
// Never destroyed: a thread still in nogil code, or a handle deleter, can reach
// it during static destruction. See "Process-wide state" in REGISTRY_DESIGN.md.
static HandleRegistry<CUkernel, KernelHandle> &
kernel_registry()
{
    static auto *registry = new HandleRegistry<CUkernel, KernelHandle>;
    return *registry;
}

KernelHandle
create_kernel_handle(const LibraryHandle &h_library, const char *name)
{
    GILReleaseGuard gil;
    CUkernel kernel;
    if (CUDA_SUCCESS != (err = DRIVER_CALL(cuLibraryGetKernel, &kernel, *h_library, name))) {
        return {};
    }

    // Repeated queries can return the same CUkernel. Share the live box so
    // dropping a later wrapper cannot hide the library from raw-handle lookups.
    return kernel_registry().get_or_create(kernel, [kernel, &h_library] {
        auto box = std::make_shared<const KernelBox>(KernelBox{kernel, h_library});
        return KernelHandle(box, &box->resource);
    });
}

KernelHandle
create_kernel_handle_ref(CUkernel kernel)
{
    if (auto h = kernel_registry().lookup(kernel)) {
        return h;
    }
    auto box = std::make_shared<const KernelBox>(KernelBox{kernel, {}});
    return KernelHandle(box, &box->resource);
}

LibraryHandle
get_kernel_library(const KernelHandle &h) noexcept
{
    if (!h) {
        return {};
    }
    return get_box(h)->h_library;
}

// ============================================================================
// NVRTC Program Handles
// ============================================================================

namespace {
struct NvrtcProgramBox {
    nvrtcProgram resource;
};
}  // namespace

NvrtcProgramHandle
create_nvrtc_program_handle(nvrtcProgram prog)
{
    // Resolve the table now, while the library that created `prog` is loaded,
    // so that the deleter never triggers a fill.
    ensure_fn_table(FnTable::nvrtc);
    // clang-format off
    auto box = std::shared_ptr<NvrtcProgramBox>(
        new NvrtcProgramBox{prog},
        [](NvrtcProgramBox *b) {
            // Note: nvrtcDestroyProgram takes nvrtcProgram* and nulls it,
            // but we're deleting the box anyway so nulling is harmless.
            GILReleaseGuard gil;
            pw_nvrtcDestroyProgram(&b->resource);
            delete b;
        }
    );
    // clang-format on
    return NvrtcProgramHandle(box, &box->resource);
}

NvrtcProgramHandle
create_nvrtc_program_handle_ref(nvrtcProgram prog)
{
    auto box = std::make_shared<NvrtcProgramBox>(NvrtcProgramBox{prog});
    return NvrtcProgramHandle(box, &box->resource);
}

// ============================================================================
// NVVM Program Handles
// ============================================================================

namespace {
struct NvvmProgramBox {
    NvvmProgramValue resource;
};
}  // namespace

NvvmProgramHandle
create_nvvm_program_handle(nvvmProgram prog)
{
    ensure_fn_table(FnTable::nvvm);
    // clang-format off
    auto box = std::shared_ptr<NvvmProgramBox>(
        new NvvmProgramBox{{prog}},
        [](NvvmProgramBox *b) {
            // Note: nvvmDestroyProgram takes nvvmProgram* and nulls it,
            // but we're deleting the box anyway so nulling is harmless.
            GILReleaseGuard gil;
            pw_nvvmDestroyProgram(&b->resource.raw);
            delete b;
        }
    );
    // clang-format on
    return NvvmProgramHandle(box, &box->resource);
}

NvvmProgramHandle
create_nvvm_program_handle_ref(nvvmProgram prog)
{
    auto box = std::make_shared<NvvmProgramBox>(NvvmProgramBox{{prog}});
    return NvvmProgramHandle(box, &box->resource);
}

// ============================================================================
// nvJitLink Handles
// ============================================================================

namespace {
struct NvJitLinkBox {
    NvJitLinkValue resource;
};
}  // namespace

NvJitLinkHandle
create_nvjitlink_handle(nvJitLink_t handle)
{
    ensure_fn_table(FnTable::nvjitlink);
    // clang-format off
    auto box = std::shared_ptr<NvJitLinkBox>(
        new NvJitLinkBox{{handle}},
        [](NvJitLinkBox *b) {
            // Note: nvJitLinkDestroy takes nvJitLinkHandle* and nulls it,
            // but we're deleting the box anyway so nulling is harmless.
            GILReleaseGuard gil;
            pw_nvJitLinkDestroy(&b->resource.raw);
            delete b;
        }
    );
    // clang-format on
    return NvJitLinkHandle(box, &box->resource);
}

NvJitLinkHandle
create_nvjitlink_handle_ref(nvJitLink_t handle)
{
    auto box = std::make_shared<NvJitLinkBox>(NvJitLinkBox{{handle}});
    return NvJitLinkHandle(box, &box->resource);
}

// ============================================================================
// cuLink Handles
// ============================================================================

namespace {
struct CuLinkBox {
    CUlinkState resource;
};
}  // namespace

CuLinkHandle
create_culink_handle(CUlinkState state)
{
    ensure_fn_table(FnTable::driver);
    // clang-format off
    auto box = std::shared_ptr<CuLinkBox>(
        new CuLinkBox{state},
        [](CuLinkBox *b) {
            // cuLinkDestroy takes CUlinkState by value (not pointer).
            GILReleaseGuard gil;
            pw_cuLinkDestroy(b->resource);
            delete b;
        }
    );
    // clang-format on
    return CuLinkHandle(box, &box->resource);
}

CuLinkHandle
create_culink_handle_ref(CUlinkState state)
{
    auto box = std::make_shared<CuLinkBox>(CuLinkBox{state});
    return CuLinkHandle(box, &box->resource);
}

}  // namespace cuda_core::rt
