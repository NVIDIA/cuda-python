# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cpython.object cimport PyObject
from libc.stddef cimport size_t
from libc.stdint cimport intptr_t

from libcpp cimport bool as cpp_bool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector

from cuda.bindings cimport cydriver
from cuda.bindings cimport cynvrtc
from cuda.bindings cimport cynvvm
from cuda.bindings cimport cynvjitlink


# =============================================================================
# Handle type aliases and inline helpers (declared from C++ header)
# =============================================================================

cdef extern from "_cpp/rt/handles.hpp" namespace "cuda_core::rt":
    # Handle types
    ctypedef shared_ptr[const cydriver.CUcontext] ContextHandle
    ctypedef shared_ptr[const cydriver.CUgreenCtx] GreenCtxHandle
    ctypedef shared_ptr[const cydriver.CUstream] StreamHandle
    ctypedef shared_ptr[const cydriver.CUevent] EventHandle
    ctypedef shared_ptr[const cydriver.CUmemoryPool] MemoryPoolHandle
    ctypedef shared_ptr[const cydriver.CUdeviceptr] DevicePtrHandle
    ctypedef shared_ptr[const cydriver.CUlibrary] LibraryHandle
    ctypedef shared_ptr[const cydriver.CUkernel] KernelHandle
    ctypedef shared_ptr[const cydriver.CUgraph] GraphHandle
    ctypedef shared_ptr[const cydriver.CUgraphExec] GraphExecHandle
    ctypedef shared_ptr[const cydriver.CUgraphNode] GraphNodeHandle
    ctypedef shared_ptr[const cydriver.CUgraphicsResource] GraphicsResourceHandle
    ctypedef shared_ptr[const cynvrtc.nvrtcProgram] NvrtcProgramHandle

    # NvvmProgramValue and NvJitLinkValue are TaggedHandle<void*, Tag>
    # instantiations that make each shared_ptr type distinct for overloading.
    cppclass NvvmProgramValue "cuda_core::rt::NvvmProgramValue":
        pass
    cppclass NvJitLinkValue "cuda_core::rt::NvJitLinkValue":
        pass
    ctypedef shared_ptr[const NvvmProgramValue] NvvmProgramHandle
    ctypedef shared_ptr[const NvJitLinkValue] NvJitLinkHandle

    ctypedef shared_ptr[const cydriver.CUlinkState] CuLinkHandle
    ctypedef shared_ptr[const int] FileDescriptorHandle
    ctypedef shared_ptr[const cydriver.CUarray] OpaqueArrayHandle
    ctypedef shared_ptr[const cydriver.CUmipmappedArray] MipmappedArrayHandle

    # CUtexObject / CUsurfObject are both `unsigned long long` (as is CUdeviceptr),
    # so they are wrapped in distinct tagged value types to keep each handle's
    # as_cu/as_intptr/as_py overloads distinct.
    cppclass TexObjectValue "cuda_core::rt::TexObjectValue":
        pass
    cppclass SurfObjectValue "cuda_core::rt::SurfObjectValue":
        pass
    ctypedef shared_ptr[const TexObjectValue] TexObjectHandle
    ctypedef shared_ptr[const SurfObjectValue] SurfObjectHandle

    # Virtual memory management (VMM_DESIGN.md): tagged values for the
    # physical allocation, the address reservation and the mapping, plus the
    # opaque range a buffer owns.
    cppclass MemAllocationValue "cuda_core::rt::MemAllocationValue":
        pass
    cppclass VaReservationValue "cuda_core::rt::VaReservationValue":
        pass
    cppclass VaMappingValue "cuda_core::rt::VaMappingValue":
        pass
    cppclass VmmRange "cuda_core::rt::VmmRange":
        pass
    ctypedef shared_ptr[const MemAllocationValue] MemAllocationHandle
    ctypedef shared_ptr[const VaReservationValue] VaReservationHandle
    ctypedef shared_ptr[const VaMappingValue] VaMappingHandle
    ctypedef shared_ptr[const VmmRange] VmmRangeHandle

    # Type-erased shared owner for resources attached to graph node slots.
    # Typed handles above assign directly to an OpaqueHandle (shared control
    # block); make_opaque_py / make_opaque_malloc cover the two cases needing a
    # custom deleter.
    ctypedef shared_ptr[const void] OpaqueHandle

    cppclass PreparedAttachmentState:
        pass
    cppclass PreparedAttachmentDeleter:
        pass
    ctypedef unique_ptr[
        PreparedAttachmentState, PreparedAttachmentDeleter
    ] PreparedAttachment

    cppclass PreparedChildGraphUpdateState:
        pass
    ctypedef shared_ptr[
        PreparedChildGraphUpdateState
    ] PreparedChildGraphUpdate

    cppclass PreparedExecAttachmentState:
        pass
    cppclass PreparedExecAttachmentDeleter:
        pass
    ctypedef unique_ptr[
        PreparedExecAttachmentState, PreparedExecAttachmentDeleter
    ] PreparedExecAttachment

    # as_cu() - extract the raw CUDA handle (inline C++)
    cydriver.CUcontext as_cu(ContextHandle h) noexcept nogil
    cydriver.CUgreenCtx as_cu(GreenCtxHandle h) noexcept nogil
    cydriver.CUstream as_cu(StreamHandle h) noexcept nogil
    cydriver.CUevent as_cu(EventHandle h) noexcept nogil
    cydriver.CUmemoryPool as_cu(MemoryPoolHandle h) noexcept nogil
    cydriver.CUdeviceptr as_cu(DevicePtrHandle h) noexcept nogil
    cydriver.CUlibrary as_cu(LibraryHandle h) noexcept nogil
    cydriver.CUmodule as_cu(cydriver.CUmodule h) noexcept nogil
    cydriver.CUkernel as_cu(KernelHandle h) noexcept nogil
    cydriver.CUgraph as_cu(GraphHandle h) noexcept nogil
    cydriver.CUgraphExec as_cu(GraphExecHandle h) noexcept nogil
    cydriver.CUgraphNode as_cu(GraphNodeHandle h) noexcept nogil
    cydriver.CUgraphicsResource as_cu(GraphicsResourceHandle h) noexcept nogil
    cynvrtc.nvrtcProgram as_cu(NvrtcProgramHandle h) noexcept nogil
    cynvvm.nvvmProgram as_cu(NvvmProgramHandle h) noexcept nogil
    cynvjitlink.nvJitLinkHandle as_cu(NvJitLinkHandle h) noexcept nogil
    cydriver.CUlinkState as_cu(CuLinkHandle h) noexcept nogil
    cydriver.CUarray as_cu(OpaqueArrayHandle h) noexcept nogil
    cydriver.CUmipmappedArray as_cu(MipmappedArrayHandle h) noexcept nogil
    cydriver.CUtexObject as_cu(TexObjectHandle h) noexcept nogil
    cydriver.CUsurfObject as_cu(SurfObjectHandle h) noexcept nogil
    cydriver.CUmemGenericAllocationHandle as_cu(MemAllocationHandle h) noexcept nogil
    cydriver.CUdeviceptr as_cu(VaReservationHandle h) noexcept nogil
    cydriver.CUdeviceptr as_cu(VaMappingHandle h) noexcept nogil

    # as_intptr() - extract handle as intptr_t for Python interop (inline C++)
    intptr_t as_intptr(ContextHandle h) noexcept nogil
    intptr_t as_intptr(GreenCtxHandle h) noexcept nogil
    intptr_t as_intptr(StreamHandle h) noexcept nogil
    intptr_t as_intptr(EventHandle h) noexcept nogil
    intptr_t as_intptr(MemoryPoolHandle h) noexcept nogil
    intptr_t as_intptr(DevicePtrHandle h) noexcept nogil
    intptr_t as_intptr(LibraryHandle h) noexcept nogil
    intptr_t as_intptr(const cydriver.CUmodule& h) noexcept nogil
    intptr_t as_intptr(KernelHandle h) noexcept nogil
    intptr_t as_intptr(GraphHandle h) noexcept nogil
    intptr_t as_intptr(GraphExecHandle h) noexcept nogil
    intptr_t as_intptr(GraphNodeHandle h) noexcept nogil
    intptr_t as_intptr(GraphicsResourceHandle h) noexcept nogil
    intptr_t as_intptr(NvrtcProgramHandle h) noexcept nogil
    intptr_t as_intptr(NvvmProgramHandle h) noexcept nogil
    intptr_t as_intptr(NvJitLinkHandle h) noexcept nogil
    intptr_t as_intptr(CuLinkHandle h) noexcept nogil
    intptr_t as_intptr(FileDescriptorHandle h) noexcept nogil
    intptr_t as_intptr(OpaqueArrayHandle h) noexcept nogil
    intptr_t as_intptr(MipmappedArrayHandle h) noexcept nogil
    intptr_t as_intptr(TexObjectHandle h) noexcept nogil
    intptr_t as_intptr(SurfObjectHandle h) noexcept nogil
    intptr_t as_intptr(MemAllocationHandle h) noexcept nogil
    intptr_t as_intptr(VaReservationHandle h) noexcept nogil
    intptr_t as_intptr(VaMappingHandle h) noexcept nogil

    # as_py() - convert handle to Python wrapper object (inline C++; requires GIL)
    object as_py(ContextHandle h)
    object as_py(GreenCtxHandle h)
    object as_py(StreamHandle h)
    object as_py(EventHandle h)
    object as_py(MemoryPoolHandle h)
    object as_py(DevicePtrHandle h)
    object as_py(LibraryHandle h)
    object as_py(const cydriver.CUmodule& h)
    object as_py(KernelHandle h)
    object as_py(GraphHandle h)
    object as_py(GraphExecHandle h)
    object as_py(GraphNodeHandle h)
    object as_py(GraphicsResourceHandle h)
    object as_py(NvrtcProgramHandle h)
    object as_py(NvvmProgramHandle h)
    object as_py(NvJitLinkHandle h)
    object as_py(CuLinkHandle h)
    object as_py(FileDescriptorHandle h)
    object as_py(OpaqueArrayHandle h)
    object as_py(MipmappedArrayHandle h)
    object as_py(TexObjectHandle h)
    object as_py(SurfObjectHandle h)
    object as_py(MemAllocationHandle h)
    object as_py(VaReservationHandle h)
    object as_py(VaMappingHandle h)


# =============================================================================
# Wrapper function declarations (implemented in _rt.pyx)
#
# Consumer modules cimport these. Calls go through _rt.so.
#
# A consumer calls each function through a pointer of the type declared here,
# not the type in the C++ header, so return types must match the C++ exactly.
# Declare a C++ bool return as cpp_bool, never bint (int): MSVC sets only the
# low byte of the return register for a bool, so reading it as int on Windows
# can turn false into true.
# =============================================================================

# Thread-local error handling
cdef cydriver.CUresult get_last_error() noexcept nogil
cdef cydriver.CUresult peek_last_error() noexcept nogil
cdef void clear_last_error() noexcept nogil

# Non-propagating error reporting (never raises; emits cuda.core.CUDAWarning
# when possible, else writes to stderr)
cdef void register_warning_category(PyObject* category) noexcept
cdef void report_cuda_error(
    const char* operation, cydriver.CUresult status, const char* detail) noexcept nogil
cdef void report_message(const char* message) noexcept nogil
cdef void report_status_code(const char* operation, long code) noexcept nogil
cdef void attach_rollback_failure(
    const char* operation, cydriver.CUresult status, const char* detail) noexcept nogil
cdef const char* take_last_error_detail(cydriver.CUresult status) noexcept nogil
cdef void clear_last_error_detail() noexcept nogil

# Driver log (see _cpp/rt/logging.hpp)
cdef cydriver.CUresult driver_log_register_callback() noexcept nogil
cdef cydriver.CUresult driver_log_unregister_callback() noexcept nogil
cdef cpp_bool driver_log_is_registered() noexcept nogil
cdef int driver_log_get_error_note_buffer_size() noexcept nogil
cdef void driver_log_set_error_note_buffer_size(int n) noexcept nogil
cdef void driver_log_drain_error_notes(vector[string]& out) noexcept nogil

# Context handles
cdef ContextHandle create_context_handle_ref(cydriver.CUcontext ctx) except+ nogil
cdef ContextHandle create_context_handle_from_green_ctx(const GreenCtxHandle& h_green_ctx) except+ nogil
cdef GreenCtxHandle get_context_green_ctx(const ContextHandle& h) noexcept nogil
cdef GreenCtxHandle create_green_ctx_handle(
    cydriver.CUdevResource* resources, unsigned int nbResources,
    cydriver.CUdevice dev, unsigned int flags) except+ nogil
cdef ContextHandle get_primary_context(int device_id) except+ nogil
cdef ContextHandle get_current_context() except+ nogil
cdef cydriver.CUresult context_synchronize(
    const ContextHandle& h_context) noexcept nogil
cdef cydriver.CUresult context_get_stream_priority_range(
    const ContextHandle& h_context,
    int* least_priority,
    int* greatest_priority) noexcept nogil
cdef cydriver.CUresult context_get_device(
    const ContextHandle& h_context, cydriver.CUdevice* device) noexcept nogil
cdef cydriver.CUresult graph_node_set_params(
    cydriver.CUgraphNode node, cydriver.CUgraphNodeParams* params,
    const ContextHandle& h_context, cydriver.CUresult* restore_status) noexcept nogil

# Stream handles
cdef StreamHandle create_stream_handle(
    const ContextHandle& h_ctx, unsigned int flags, int priority) except+ nogil
cdef StreamHandle create_stream_handle_ref(cydriver.CUstream stream) except+ nogil
cdef StreamHandle create_stream_handle_with_owner(cydriver.CUstream stream, object owner) except+ nogil
cdef void retry_deferred_cleanup() noexcept
cdef cydriver.CUresult launch_host_function(
    cydriver.CUstream stream, cydriver.CUhostFn fn, void* user_data,
    OpaqueHandle fn_owner, OpaqueHandle data_owner) noexcept nogil
cdef ContextHandle get_stream_context(const StreamHandle& h) noexcept nogil
cdef StreamHandle get_legacy_stream() except+ nogil
cdef StreamHandle get_per_thread_stream() except+ nogil
cdef StreamHandle create_legacy_stream_for_context(
    const ContextHandle& h_context) except+ nogil

# Event handles
cdef EventHandle create_event_handle(
    const ContextHandle& h_ctx, unsigned int flags,
    bint timing_enabled, bint is_blocking_sync,
    bint ipc_enabled, int device_id) except+ nogil
cdef EventHandle create_event_handle_for_stream(
    cydriver.CUstream stream, unsigned int flags) except+ nogil
cdef EventHandle create_event_handle_ref(cydriver.CUevent event) except+ nogil
cdef EventHandle create_event_handle_ipc(
    const cydriver.CUipcEventHandle& ipc_handle, bint is_blocking_sync) except+ nogil

# Event metadata getters
cdef cpp_bool get_event_timing_enabled(const EventHandle& h) noexcept nogil
cdef cpp_bool get_event_is_blocking_sync(const EventHandle& h) noexcept nogil
cdef cpp_bool get_event_ipc_enabled(const EventHandle& h) noexcept nogil
cdef int get_event_device_id(const EventHandle& h) noexcept nogil
cdef ContextHandle get_event_context(const EventHandle& h) noexcept nogil

# Memory pool handles
cdef MemoryPoolHandle create_mempool_handle(
    const cydriver.CUmemPoolProps& props) except+ nogil
cdef MemoryPoolHandle create_mempool_handle_ref(cydriver.CUmemoryPool pool) except+ nogil
cdef MemoryPoolHandle get_device_mempool(int device_id) except+ nogil
cdef MemoryPoolHandle create_mempool_handle_ipc(
    int fd, cydriver.CUmemAllocationHandleType handle_type) except+ nogil

# Device pointer handles
cdef DevicePtrHandle deviceptr_alloc_from_pool(
    size_t size, const MemoryPoolHandle& h_pool, const StreamHandle& h_stream) except+ nogil
cdef DevicePtrHandle deviceptr_alloc_async(size_t size, const StreamHandle& h_stream) except+ nogil
cdef cydriver.CUresult deviceptr_alloc_raw(
    cydriver.CUdeviceptr* ptr, size_t size, const ContextHandle& h_context) noexcept nogil
cdef DevicePtrHandle deviceptr_alloc_host(size_t size) except+ nogil
cdef DevicePtrHandle deviceptr_create_ref(cydriver.CUdeviceptr ptr) except+ nogil
cdef DevicePtrHandle deviceptr_create_with_owner(cydriver.CUdeviceptr ptr, object owner) except+ nogil
cdef DevicePtrHandle deviceptr_create_mapped_graphics(
    cydriver.CUdeviceptr ptr,
    const GraphicsResourceHandle& h_resource,
    const StreamHandle& h_stream) except+ nogil
cdef DevicePtrHandle deviceptr_create_with_mr(
    cydriver.CUdeviceptr ptr, size_t size, object mr) except+ nogil

# MR deallocation callback type and registration
ctypedef void (*MRDeallocCallback)(
    object mr, cydriver.CUdeviceptr ptr, size_t size,
    const StreamHandle& stream) noexcept
cdef void register_mr_dealloc_callback(MRDeallocCallback cb) noexcept

cdef DevicePtrHandle deviceptr_import_ipc(
    const MemoryPoolHandle& h_pool, const void* export_data, const StreamHandle& h_stream) except+ nogil
cdef StreamHandle deallocation_stream(const DevicePtrHandle& h) noexcept nogil
cdef cydriver.CUresult set_deallocation_stream(const DevicePtrHandle& h, const StreamHandle& h_stream) except+ nogil

# Virtual memory management (VMM_DESIGN.md)
cdef MemAllocationHandle create_mem_allocation_handle(
    size_t size, const cydriver.CUmemAllocationProp& prop,
    const cydriver.CUmemAccessDesc* descs, size_t count) except+ nogil
cdef size_t mem_allocation_size(const MemAllocationHandle& h) noexcept nogil
cdef cpp_bool mem_allocation_is_imported(const MemAllocationHandle& h) noexcept nogil
cdef MemAllocationHandle import_mem_allocation_handle(
    void* os_handle, cydriver.CUmemAllocationHandleType handle_type, size_t size,
    const cydriver.CUmemAccessDesc* descs, size_t count) except+ nogil
cdef VaReservationHandle create_va_reservation_handle(
    size_t size, size_t alignment, cydriver.CUdeviceptr hint) except+ nogil
cdef size_t va_reservation_size(const VaReservationHandle& h) noexcept nogil

# Test-suite instrumentation: process-wide counts of live owned pools and VA
# reservations (see api.hpp). Read by conftest.py to gate the per-test collect.
cdef long long live_owned_mempool_count() noexcept nogil
cdef long long live_va_reservation_count() noexcept nogil
cdef VaMappingHandle create_va_mapping_handle(
    cydriver.CUdeviceptr ptr, const MemAllocationHandle& h_alloc,
    const VaReservationHandle& h_res) except+ nogil
cdef size_t va_mapping_size(const VaMappingHandle& h) noexcept nogil
cdef MemAllocationHandle va_mapping_allocation(const VaMappingHandle& h) noexcept nogil
cdef VmmRangeHandle create_vmm_range(const vector[VaMappingHandle]& mappings) except+ nogil
cdef VmmRangeHandle vmm_range(const DevicePtrHandle& h) noexcept nogil
cdef vector[VaMappingHandle] vmm_range_mappings(const VmmRangeHandle& range) except+ nogil
cdef size_t vmm_range_total(const VmmRangeHandle& range) noexcept nogil
cdef DevicePtrHandle deviceptr_create_vmm(
    cydriver.CUdeviceptr base, const VmmRangeHandle& range) except+ nogil

# Library handles
cdef LibraryHandle create_library_handle_from_file(const char* path) except+ nogil
cdef LibraryHandle create_library_handle_from_data(const void* data) except+ nogil
cdef LibraryHandle create_library_handle_ref(cydriver.CUlibrary library) except+ nogil

# Kernel handles
cdef KernelHandle create_kernel_handle(const LibraryHandle& h_library, const char* name) except+ nogil
cdef KernelHandle create_kernel_handle_ref(cydriver.CUkernel kernel) except+ nogil
cdef LibraryHandle get_kernel_library(const KernelHandle& h) noexcept nogil

# Graph handles
cdef GraphHandle create_graph_handle(cydriver.CUgraph graph) except+ nogil
cdef cydriver.CUresult clone_graph_definition(
    const GraphHandle& h_source, GraphHandle* out_clone) except+
cdef cydriver.CUresult rollback_graph_clone(GraphHandle& h_clone) noexcept
cdef GraphHandle create_child_graph_handle(
    cydriver.CUgraph child_graph, const GraphHandle& h_parent,
    cydriver.CUgraphNode owner_node) except+ nogil

# Graph node attachments
cdef OpaqueHandle make_opaque_py(object obj) except+
cdef OpaqueHandle make_opaque_malloc(void* buf) except+
cdef cydriver.CUresult graph_get_attachment(
    const GraphHandle& h_graph, cydriver.CUgraphNode node,
    OpaqueHandle* owner0, OpaqueHandle* owner1) except+
cdef cydriver.CUresult graph_prepare_attachment(
    const GraphHandle& h_graph, OpaqueHandle owner0, OpaqueHandle owner1,
    PreparedAttachment* out_prepared) except+
cdef cydriver.CUresult graph_commit_attachment(
    PreparedAttachment& prepared, cydriver.CUgraphNode node) except+
cdef cydriver.CUresult graph_clone_attachments(
    const GraphHandle& h_clone, const GraphHandle& h_source) except+
cdef cydriver.CUresult graph_prepare_child_graph_update(
    const GraphHandle& h_parent, const GraphHandle& h_old_child,
    cydriver.CUgraphNode owner_node, const GraphHandle& h_source,
    PreparedChildGraphUpdate* out_prepared) except+
cdef cydriver.CUresult graph_commit_child_graph_update(
    PreparedChildGraphUpdate& prepared, GraphHandle* out_child) except+
cdef void invalidate_child_graph_state(
    const GraphHandle& h_parent, cydriver.CUgraphNode owner_node) noexcept
cdef void invalidate_root_graph_state(const GraphHandle& h_root) noexcept

# Graph exec handles
cdef GraphExecHandle create_graph_exec_handle(
    const GraphHandle& h_source,
    cydriver.CUDA_GRAPH_INSTANTIATE_PARAMS* params) except+
cdef cydriver.CUresult graph_exec_update(
    const GraphExecHandle& h_exec,
    const GraphHandle& h_source,
    cydriver.CUgraphExecUpdateResultInfo* result_info) except+
cdef cydriver.CUresult graph_prepare_exec_attachment(
    const GraphExecHandle& h_exec,
    OpaqueHandle owner0,
    OpaqueHandle owner1,
    PreparedExecAttachment* out_prepared) except+
cdef void graph_commit_exec_attachment(
    PreparedExecAttachment& prepared) noexcept

# Graph node handles
cdef GraphNodeHandle create_graph_node_handle(cydriver.CUgraphNode node, const GraphHandle& h_graph) except+ nogil
cdef GraphHandle graph_node_get_graph(const GraphNodeHandle& h) noexcept nogil
cdef void invalidate_graph_node(const GraphNodeHandle& h) noexcept nogil

# Graphics resource handles
cdef GraphicsResourceHandle create_graphics_resource_handle(
    cydriver.CUgraphicsResource resource) except+ nogil

# NVRTC Program handles
cdef NvrtcProgramHandle create_nvrtc_program_handle(cynvrtc.nvrtcProgram prog) except+ nogil
cdef NvrtcProgramHandle create_nvrtc_program_handle_ref(cynvrtc.nvrtcProgram prog) except+ nogil

# NVVM Program handles
cdef NvvmProgramHandle create_nvvm_program_handle(cynvvm.nvvmProgram prog) except+ nogil
cdef NvvmProgramHandle create_nvvm_program_handle_ref(cynvvm.nvvmProgram prog) except+ nogil

# nvJitLink handles
cdef NvJitLinkHandle create_nvjitlink_handle(cynvjitlink.nvJitLinkHandle handle) except+ nogil
cdef NvJitLinkHandle create_nvjitlink_handle_ref(cynvjitlink.nvJitLinkHandle handle) except+ nogil

# cuLink handles
cdef CuLinkHandle create_culink_handle(cydriver.CUlinkState state) except+ nogil
cdef CuLinkHandle create_culink_handle_ref(cydriver.CUlinkState state) except+ nogil

# File descriptor handles
cdef FileDescriptorHandle create_fd_handle(int fd) except+ nogil
cdef FileDescriptorHandle create_fd_handle_ref(int fd) except+ nogil

# Array / mipmapped-array / texture / surface handles (PR #467)
cdef OpaqueArrayHandle create_array_handle(
    const ContextHandle& h_context, const cydriver.CUDA_ARRAY3D_DESCRIPTOR& desc) except+ nogil
cdef OpaqueArrayHandle create_array_handle_ref(cydriver.CUarray arr) except+ nogil
cdef OpaqueArrayHandle create_array_handle_owning(cydriver.CUarray arr) except+ nogil
cdef ContextHandle get_array_context(const OpaqueArrayHandle& h) noexcept nogil
cdef OpaqueArrayHandle create_array_level_handle(const MipmappedArrayHandle& h_mip, unsigned int level) except+ nogil
cdef MipmappedArrayHandle create_mipmapped_array_handle(
    const ContextHandle& h_context, const cydriver.CUDA_ARRAY3D_DESCRIPTOR& desc,
    unsigned int num_levels) except+ nogil
cdef ContextHandle get_mipmapped_array_context(
    const MipmappedArrayHandle& h) noexcept nogil
cdef TexObjectHandle create_tex_object_handle_array(
    const ContextHandle& h_context, const cydriver.CUDA_RESOURCE_DESC& res,
    const cydriver.CUDA_TEXTURE_DESC& tex, const OpaqueArrayHandle& h_backing) except+ nogil
cdef TexObjectHandle create_tex_object_handle_mipmap(
    const ContextHandle& h_context, const cydriver.CUDA_RESOURCE_DESC& res,
    const cydriver.CUDA_TEXTURE_DESC& tex, const MipmappedArrayHandle& h_backing) except+ nogil
cdef TexObjectHandle create_tex_object_handle_linear(
    const ContextHandle& h_context, const cydriver.CUDA_RESOURCE_DESC& res,
    const cydriver.CUDA_TEXTURE_DESC& tex, const DevicePtrHandle& h_backing) except+ nogil
cdef SurfObjectHandle create_surf_object_handle(
    const ContextHandle& h_context, const cydriver.CUDA_RESOURCE_DESC& res,
    const OpaqueArrayHandle& h_backing) except+ nogil
