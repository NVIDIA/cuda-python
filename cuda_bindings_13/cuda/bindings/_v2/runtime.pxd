# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 12.9.0 to 13.5.0. Do not modify it directly.
# CYTHON-BINDINGS-GENERATED-DO-NOT-MODIFY-THIS-FILE: format=1; content-sha256=5b5fb6001920f87f5ecafec5d4ce1e146e3328b013f6c8730218d0111873080d


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t


# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t, uint32_t, uint64_t

from ..cyruntime cimport *
cimport cuda.bindings.cyruntime as cyruntime


###############################################################################
# Types
###############################################################################

ctypedef cudaArray_t Array
ctypedef cudaArray_const_t ArrayConst
ctypedef cudaMipmappedArray_t MipmappedArray
ctypedef cudaMipmappedArray_const_t MipmappedArrayConst
ctypedef cudaAsyncCallbackHandle_t AsyncCallbackHandle
ctypedef cudaHostFn_t HostFn
ctypedef cudaLogsCallback_t LogsCallback
ctypedef cudaStreamCallback_t StreamCallback
ctypedef cudaLaunchConfig_t LaunchConfig
ctypedef cudaGraphRecaptureCallback_t GraphRecaptureCallback


###############################################################################
# Enum
###############################################################################

ctypedef cudaError_t _Error
ctypedef cudaChannelFormatKind _ChannelFormatKind
ctypedef cudaMemoryType _MemoryType
ctypedef cudaMemcpyKind _MemCpyKind
ctypedef cudaAccessProperty _AccessProperty
ctypedef cudaStreamCaptureStatus _StreamCaptureStatus
ctypedef cudaStreamCaptureMode _StreamCaptureMode
ctypedef cudaSynchronizationPolicy _SynchronizationPolicy
ctypedef cudaClusterSchedulingPolicy _ClusterSchedulingPolicy
ctypedef cudaStreamUpdateCaptureDependenciesFlags _StreamUpdateCaptureDependenciesFlags
ctypedef cudaUserObjectFlags _UserObjectFlags
ctypedef cudaUserObjectRetainFlags _UserObjectRetainFlags
ctypedef cudaGraphicsRegisterFlags _GraphicsRegisterFlags
ctypedef cudaGraphicsMapFlags _GraphicsMapFlags
ctypedef cudaGraphicsCubeFace _GraphicsCubeFace
ctypedef cudaResourceType _ResourceType
ctypedef cudaResourceViewFormat _ResourceViewFormat
ctypedef cudaFuncAttribute _FuncAttribute
ctypedef cudaFuncCache _FuncCache
ctypedef cudaSharedMemConfig _SharedMemConfig
ctypedef cudaSharedCarveout _SharedCarveout
ctypedef cudaComputeMode _ComputeMode
ctypedef cudaLimit _Limit
ctypedef cudaMemoryAdvise _MemoryAdvise
ctypedef cudaMemRangeAttribute _MemRangeAttribute
ctypedef cudaFlushGPUDirectRDMAWritesOptions _FlushGPUDirectRDMAWritesOptions
ctypedef cudaGPUDirectRDMAWritesOrdering _GPUDirectRDMAWritesOrdering
ctypedef cudaFlushGPUDirectRDMAWritesScope _FlushGPUDirectRDMAWritesScope
ctypedef cudaFlushGPUDirectRDMAWritesTarget _FlushGPUDirectRDMAWritesTarget
ctypedef cudaDeviceAttr _DeviceAttr
ctypedef cudaMemPoolAttr _MemPoolAttr
ctypedef cudaMemLocationType _MemLocationType
ctypedef cudaMemAccessFlags _MemAccessFlags
ctypedef cudaMemAllocationType _MemAllocationType
ctypedef cudaMemAllocationHandleType _MemAllocationHandleType
ctypedef cudaGraphMemAttributeType _GraphMemAttributeType
ctypedef cudaMemcpyFlags _MemCpyFlags
ctypedef cudaMemcpySrcAccessOrder _MemCpySrcAccessOrder
ctypedef cudaMemcpy3DOperandType _MemCpy3dOperandType
ctypedef cudaDeviceP2PAttr _DeviceP2PAttr
ctypedef cudaExternalMemoryHandleType _ExternalMemoryHandleType
ctypedef cudaExternalSemaphoreHandleType _ExternalSemaphoreHandleType
ctypedef cudaJitOption _JitOption
ctypedef cudaLibraryOption _LibraryOption
ctypedef cudaJit_CacheMode _JitCacheMode
ctypedef cudaJit_Fallback _JitFallback
ctypedef cudaCGScope _CGScope
ctypedef cudaGraphConditionalHandleFlags _GraphConditionalHandleFlags
ctypedef cudaGraphConditionalNodeType _GraphConditionalNodeType
ctypedef cudaGraphNodeType _GraphNodeType
ctypedef cudaGraphChildGraphNodeOwnership _GraphChildGraphNodeOwnership
ctypedef cudaGraphDependencyType _GraphDependencyType
ctypedef cudaGraphExecUpdateResult _GraphExecUpdateResult
ctypedef cudaGraphInstantiateResult _GraphInstantiateResult
ctypedef cudaGraphKernelNodeField _GraphKernelNodeField
ctypedef cudaGetDriverEntryPointFlags _GetDriverEntryPointFlags
ctypedef cudaDriverEntryPointQueryResult _DriverEntryPointQueryResult
ctypedef cudaGraphDebugDotFlags _GraphDebugDotFlags
ctypedef cudaGraphInstantiateFlags _GraphInstantiateFlags
ctypedef cudaLaunchMemSyncDomain _LaunchMemSyncDomain
ctypedef cudaLaunchAttributeID _LaunchAttributeID
ctypedef cudaDeviceNumaConfig _DeviceNumaConfig
ctypedef cudaAsyncNotificationType _AsyncNotificationType
ctypedef cudaRoundMode _RoundMode
ctypedef cudaSurfaceBoundaryMode _SurfaceBoundaryMode
ctypedef cudaSurfaceFormatMode _SurfaceFormatMode
ctypedef cudaTextureAddressMode _TextureAddressMode
ctypedef cudaTextureFilterMode _TextureFilterMode
ctypedef cudaTextureReadMode _TextureReadMode
ctypedef cudaDataType_t _DataType
ctypedef cudaEglFrameType _EglFrameType
ctypedef cudaEglResourceLocationFlags _EglResourceLocationFlags
ctypedef cudaEglColorFormat _EglColorFormat
ctypedef cudaGLDeviceList _GLDeviceList
ctypedef cudaGLMapFlags _GLMapFlags
ctypedef cudaAtomicOperation _AtomicOperation
ctypedef cudaAtomicOperationCapability _AtomicOperationCapability
ctypedef cudaLogLevel _LogLevel
ctypedef cudaEmulationStrategy_t _EmulationStrategy
ctypedef cudaEmulationMantissaControl_t _EmulationMantissaControl
ctypedef cudaEmulationSpecialValuesSupport_t _EmulationSpecialValuesSupport
ctypedef cudaDevSmResourceGroup_flags _DevSmResourceGroupFlags
ctypedef cudaDevSmResourceSplitByCount_flags _DevSmResourceSplitByCountFlags
ctypedef cudaDevResourceType _DevResourceType
ctypedef cudaDevWorkqueueConfigScope _DevWorkqueueConfigScope
ctypedef cudaHostTaskSyncMode _HostTaskSyncMode
ctypedef cudaKernelFunctionType _KernelFunctionType
ctypedef cudaLaunchAttributePortableClusterMode _LaunchAttributePortableClusterMode
ctypedef cudaSharedMemoryMode _SharedMemoryMode
ctypedef cudaGraphRecaptureStatus _GraphRecaptureStatus
ctypedef cudaFabricOpStatusSource _FabricOpStatusSource
ctypedef cudaFabricOpStatusInfo _FabricOpStatusInfo


###############################################################################
# Functions
###############################################################################

cpdef memcpy_batch_async(object dsts, object srcs, object sizes, object attrs, object attrs_idxs, intptr_t stream)
cpdef unsigned int logs_dump_to_file(iterator, bytes path_to_file, unsigned int flags) except? 0
cpdef object graph_exec_update(intptr_t h_graph_exec, intptr_t h_graph)
cpdef object make_pitched_ptr(intptr_t d, size_t p, size_t xsz, size_t ysz)
cpdef object make_pos(size_t x, size_t y, size_t z)
cpdef object make_extent(size_t w, size_t h, size_t d)
cpdef object create_channel_desc(int x, int y, int z, int w, int f)
cpdef int get_local_runtime_version() except? -1
cpdef int thread_exchange_stream_capture_mode(int mode) except? -1
cpdef object mem_pool_get_attribute(intptr_t mem_pool, int attr)
cpdef mem_pool_set_attribute(intptr_t mem_pool, int attr, value)
cpdef unsigned long long device_get_graph_mem_attribute(int device, int attr) except? 0
cpdef device_set_graph_mem_attribute(int device, int attr, unsigned long long value)
cpdef object mem_range_get_attribute(size_t data_size, int attribute, intptr_t dev_ptr, size_t count)
cpdef list mem_range_get_attributes(data_sizes, attributes, intptr_t dev_ptr, size_t count)
cpdef object mem_pool_export_to_shareable_handle(intptr_t mem_pool, int handle_type, unsigned int flags)
cpdef intptr_t graph_mem_free_node_get_params(intptr_t node) except? 0
cpdef intptr_t device_get_nv_sci_sync_attributes(intptr_t nv_sci_sync_attr_list, int device, int flags)
cpdef object device_get_host_atomic_capabilities(object operations, int device)
cpdef object device_get_p2p_atomic_capabilities(object operations, int src_device, int dst_device)
cpdef object gl_get_devices(int device_list, unsigned int max_devices=*)

cpdef device_reset()
cpdef device_synchronize()
cpdef device_set_limit(int limit, size_t value)
cpdef size_t device_get_limit(int limit) except? 0
cpdef size_t device_get_texture_1d_linear_max_width(fmt_desc, int device) except? 0
cpdef int device_get_cache_config() except? -1
cpdef tuple device_get_stream_priority_range()
cpdef device_set_cache_config(int cache_config)
cpdef int device_get_by_pci_bus_id(pci_bus_id) except? -1
cpdef bytes device_get_pci_bus_id(int len, int device)
cpdef object ipc_get_event_handle(intptr_t event)
cpdef intptr_t ipc_open_event_handle(handle) except? 0
cpdef object ipc_get_mem_handle(intptr_t dev_ptr)
cpdef intptr_t ipc_open_mem_handle(handle, unsigned int flags) except? 0
cpdef ipc_close_mem_handle(intptr_t dev_ptr)
cpdef device_flush_gpu_direct_rdma_writes(int target, int scope)
cpdef intptr_t device_register_async_notification(int device, intptr_t callback_func, intptr_t user_data) except? 0
cpdef device_unregister_async_notification(int device, intptr_t callback)
cpdef int device_get_shared_mem_config() except? -1
cpdef device_set_shared_mem_config(int config)
cpdef int get_last_error() except? -1
cpdef int peek_at_last_error() except? -1
cpdef str get_error_name(int error)
cpdef str get_error_string(int error)
cpdef int get_device_count() except? -1
cpdef int device_get_attribute(int attr, int device) except? -1
cpdef intptr_t device_get_default_mem_pool(int device) except? 0
cpdef device_set_mem_pool(int device, intptr_t mem_pool)
cpdef intptr_t device_get_mem_pool(int device) except? 0
cpdef int device_get_p2p_attribute(int attr, int src_device, int dst_device) except? -1
cpdef int choose_device(prop) except? -1
cpdef init_device(int device, unsigned int device_flags, unsigned int flags)
cpdef set_device(int device)
cpdef int get_device() except? -1
cpdef set_device_flags(unsigned int flags)
cpdef unsigned int get_device_flags() except? 0
cpdef intptr_t stream_create() except? 0
cpdef intptr_t stream_create_with_flags(unsigned int flags) except? 0
cpdef intptr_t stream_create_with_priority(unsigned int flags, int priority) except? 0
cpdef int stream_get_priority(intptr_t h_stream) except? -1
cpdef unsigned int stream_get_flags(intptr_t h_stream) except? 0
cpdef unsigned long long stream_get_id(intptr_t h_stream) except? 0
cpdef int stream_get_device(intptr_t h_stream) except? -1
cpdef ctx_reset_persisting_l2cache()
cpdef stream_copy_attributes(intptr_t dst, intptr_t src)
cpdef object stream_get_attribute(intptr_t h_stream, cudaLaunchAttributeID attr)
cpdef stream_set_attribute(intptr_t h_stream, cudaLaunchAttributeID attr, value)
cpdef stream_destroy(intptr_t stream)
cpdef stream_wait_event(intptr_t stream, intptr_t event, unsigned int flags)
cpdef stream_add_callback(intptr_t stream, intptr_t callback, intptr_t user_data, unsigned int flags)
cpdef stream_synchronize(intptr_t stream)
cpdef stream_query(intptr_t stream)
cpdef stream_query_no_raise(intptr_t stream)
cpdef stream_attach_mem_async(intptr_t stream, intptr_t dev_ptr, size_t length, unsigned int flags)
cpdef stream_begin_capture(intptr_t stream, int mode)
cpdef stream_begin_capture_to_graph(intptr_t stream, intptr_t graph, dependencies, dependency_data, int mode)
cpdef intptr_t stream_end_capture(intptr_t stream) except? 0
cpdef int stream_is_capturing(intptr_t stream) except? -1
cpdef stream_update_capture_dependencies(intptr_t stream, dependencies, dependency_data, unsigned int flags)
cpdef intptr_t event_create() except? 0
cpdef intptr_t event_create_with_flags(unsigned int flags) except? 0
cpdef event_record(intptr_t event, intptr_t stream)
cpdef event_record_with_flags(intptr_t event, intptr_t stream, unsigned int flags)
cpdef event_query(intptr_t event)
cpdef event_query_no_raise(intptr_t event)
cpdef event_synchronize(intptr_t event)
cpdef event_destroy(intptr_t event)
cpdef float event_elapsed_time(intptr_t start, intptr_t end) except? -1.0
cpdef intptr_t import_external_memory(mem_handle_desc) except? 0
cpdef intptr_t external_memory_get_mapped_buffer(intptr_t ext_mem, buffer_desc) except? 0
cpdef intptr_t external_memory_get_mapped_mipmapped_array(intptr_t ext_mem, mipmap_desc) except? 0
cpdef destroy_external_memory(intptr_t ext_mem)
cpdef intptr_t import_external_semaphore(sem_handle_desc) except? 0
cpdef destroy_external_semaphore(intptr_t ext_sem)
cpdef func_set_cache_config(intptr_t func, int cache_config)
cpdef object func_get_attributes(intptr_t func)
cpdef func_set_attribute(intptr_t func, int attr, int value)
cpdef bytes func_get_name(intptr_t func)
cpdef tuple func_get_param_info(intptr_t func, size_t param_index)
cpdef launch_host_func(intptr_t stream, intptr_t fn, intptr_t user_data)
cpdef func_set_shared_mem_config(intptr_t func, int config)
cpdef int occupancy_max_active_blocks_per_multiprocessor(intptr_t func, int block_size, size_t dynamic_s_mem_size) except? -1
cpdef size_t occupancy_available_dynamic_smem_per_block(intptr_t func, int num_blocks, int block_size) except? 0
cpdef int occupancy_max_active_blocks_per_multiprocessor_with_flags(intptr_t func, int block_size, size_t dynamic_s_mem_size, unsigned int flags) except? -1
cpdef intptr_t malloc_managed(size_t size, unsigned int flags) except? 0
cpdef intptr_t malloc(size_t size) except? 0
cpdef intptr_t malloc_host(size_t size) except? 0
cpdef tuple malloc_pitch(size_t width, size_t height)
cpdef intptr_t malloc_array(desc, size_t width, size_t height, unsigned int flags) except? 0
cpdef free(intptr_t dev_ptr)
cpdef free_host(ptr)
cpdef free_array(intptr_t array)
cpdef free_mipmapped_array(intptr_t mipmapped_array)
cpdef intptr_t host_alloc(size_t size, unsigned int flags) except? 0
cpdef host_register(ptr, size_t size, unsigned int flags)
cpdef host_unregister(ptr)
cpdef intptr_t host_get_device_pointer(p_host, unsigned int flags) except? 0
cpdef unsigned int host_get_flags(p_host) except? 0
cpdef object malloc_3d(extent)
cpdef intptr_t malloc_3d_array(desc, extent, unsigned int flags) except? 0
cpdef intptr_t malloc_mipmapped_array(desc, extent, unsigned int num_levels, unsigned int flags) except? 0
cpdef intptr_t get_mipmapped_array_level(intptr_t mipmapped_array, unsigned int level) except? 0
cpdef memcpy_3d(p)
cpdef memcpy_3d_peer(p)
cpdef memcpy_3d_async(p, intptr_t stream)
cpdef memcpy_3d_peer_async(p, intptr_t stream)
cpdef tuple mem_get_info()
cpdef tuple array_get_info(intptr_t array)
cpdef intptr_t array_get_plane(intptr_t h_array, unsigned int plane_idx) except? 0
cpdef object array_get_memory_requirements(intptr_t array, int device)
cpdef object mipmapped_array_get_memory_requirements(intptr_t mipmap, int device)
cpdef object array_get_sparse_properties(intptr_t array)
cpdef object mipmapped_array_get_sparse_properties(intptr_t mipmap)
cpdef memcpy(dst, src, size_t count, int kind)
cpdef memcpy_peer(intptr_t dst, int dst_device, intptr_t src, int src_device, size_t count)
cpdef memcpy_2d(dst, size_t dpitch, src, size_t spitch, size_t width, size_t height, int kind)
cpdef memcpy_2d_to_array(intptr_t dst, size_t w_offset, size_t h_offset, src, size_t spitch, size_t width, size_t height, int kind)
cpdef memcpy_2d_from_array(dst, size_t dpitch, intptr_t src, size_t w_offset, size_t h_offset, size_t width, size_t height, int kind)
cpdef memcpy_2d_array_to_array(intptr_t dst, size_t w_offset_dst, size_t h_offset_dst, intptr_t src, size_t w_offset_src, size_t h_offset_src, size_t width, size_t height, int kind)
cpdef memcpy_async(dst, src, size_t count, int kind, intptr_t stream)
cpdef memcpy_peer_async(intptr_t dst, int dst_device, intptr_t src, int src_device, size_t count, intptr_t stream)
cpdef memcpy_3d_batch_async(op_list, unsigned long long flags, intptr_t stream)
cpdef memcpy_2d_async(dst, size_t dpitch, src, size_t spitch, size_t width, size_t height, int kind, intptr_t stream)
cpdef memcpy_2d_to_array_async(intptr_t dst, size_t w_offset, size_t h_offset, src, size_t spitch, size_t width, size_t height, int kind, intptr_t stream)
cpdef memcpy_2d_from_array_async(dst, size_t dpitch, intptr_t src, size_t w_offset, size_t h_offset, size_t width, size_t height, int kind, intptr_t stream)
cpdef memset(intptr_t dev_ptr, int value, size_t count)
cpdef memset_2d(intptr_t dev_ptr, size_t pitch, int value, size_t width, size_t height)
cpdef memset_3d(pitched_dev_ptr, int value, extent)
cpdef memset_async(intptr_t dev_ptr, int value, size_t count, intptr_t stream)
cpdef memset_2d_async(intptr_t dev_ptr, size_t pitch, int value, size_t width, size_t height, intptr_t stream)
cpdef memset_3d_async(pitched_dev_ptr, int value, extent, intptr_t stream)
cpdef mem_prefetch_async(intptr_t dev_ptr, size_t count, location, unsigned int flags, intptr_t stream)
cpdef mem_advise(intptr_t dev_ptr, size_t count, int advice, location)
cpdef memcpy_to_array(intptr_t dst, size_t w_offset, size_t h_offset, src, size_t count, int kind)
cpdef memcpy_from_array(dst, intptr_t src, size_t w_offset, size_t h_offset, size_t count, int kind)
cpdef memcpy_array_to_array(intptr_t dst, size_t w_offset_dst, size_t h_offset_dst, intptr_t src, size_t w_offset_src, size_t h_offset_src, size_t count, int kind)
cpdef memcpy_to_array_async(intptr_t dst, size_t w_offset, size_t h_offset, src, size_t count, int kind, intptr_t stream)
cpdef memcpy_from_array_async(dst, intptr_t src, size_t w_offset, size_t h_offset, size_t count, int kind, intptr_t stream)
cpdef intptr_t malloc_async(size_t size, intptr_t h_stream) except? 0
cpdef free_async(intptr_t dev_ptr, intptr_t h_stream)
cpdef mem_pool_trim_to(intptr_t mem_pool, size_t min_bytes_to_keep)
cpdef mem_pool_set_access(intptr_t mem_pool, desc_list)
cpdef int mem_pool_get_access(intptr_t mem_pool, location) except? 0
cpdef intptr_t mem_pool_create(pool_props) except? 0
cpdef mem_pool_destroy(intptr_t mem_pool)
cpdef intptr_t malloc_from_pool_async(size_t size, intptr_t mem_pool, intptr_t stream) except? 0
cpdef intptr_t mem_pool_import_from_shareable_handle(intptr_t shareable_handle, int handle_type, unsigned int flags) except? 0
cpdef object mem_pool_export_pointer(intptr_t ptr)
cpdef intptr_t mem_pool_import_pointer(intptr_t mem_pool, export_data) except? 0
cpdef object pointer_get_attributes(ptr)
cpdef int device_can_access_peer(int device, int peer_device) except? -1
cpdef device_enable_peer_access(int peer_device, unsigned int flags)
cpdef device_disable_peer_access(int peer_device)
cpdef graphics_unregister_resource(intptr_t resource)
cpdef graphics_resource_set_map_flags(intptr_t resource, unsigned int flags)
cpdef graphics_map_resources(resources, intptr_t stream)
cpdef graphics_unmap_resources(resources, intptr_t stream)
cpdef tuple graphics_resource_get_mapped_pointer(intptr_t resource)
cpdef intptr_t graphics_sub_resource_get_mapped_array(intptr_t resource, unsigned int array_index, unsigned int mip_level) except? 0
cpdef intptr_t graphics_resource_get_mapped_mipmapped_array(intptr_t resource) except? 0
cpdef object get_channel_desc(intptr_t array)
cpdef unsigned long long create_texture_object(p_res_desc, p_tex_desc, p_res_view_desc) except? 0
cpdef destroy_texture_object(unsigned long long tex_object)
cpdef object get_texture_object_resource_desc(unsigned long long tex_object)
cpdef object get_texture_object_texture_desc(unsigned long long tex_object)
cpdef object get_texture_object_resource_view_desc(unsigned long long tex_object)
cpdef unsigned long long create_surface_object(p_res_desc) except? 0
cpdef destroy_surface_object(unsigned long long surf_object)
cpdef object get_surface_object_resource_desc(unsigned long long surf_object)
cpdef int driver_get_version() except? -1
cpdef int runtime_get_version() except? -1
cpdef intptr_t graph_create(unsigned int flags) except? 0
cpdef intptr_t graph_add_kernel_node(intptr_t graph, p_dependencies, p_node_params) except? 0
cpdef object graph_kernel_node_get_params(intptr_t node)
cpdef graph_kernel_node_set_params(intptr_t node, p_node_params)
cpdef graph_kernel_node_copy_attributes(intptr_t h_dst, intptr_t h_src)
cpdef object graph_kernel_node_get_attribute(intptr_t h_node, cudaLaunchAttributeID attr)
cpdef graph_kernel_node_set_attribute(intptr_t h_node, cudaLaunchAttributeID attr, value)
cpdef intptr_t graph_add_memcpy_node(intptr_t graph, p_dependencies, p_copy_params) except? 0
cpdef intptr_t graph_add_memcpy_node_1d(intptr_t graph, p_dependencies, dst, src, size_t count, int kind) except? 0
cpdef object graph_memcpy_node_get_params(intptr_t node)
cpdef graph_memcpy_node_set_params(intptr_t node, p_node_params)
cpdef graph_memcpy_node_set_params_1d(intptr_t node, dst, src, size_t count, int kind)
cpdef intptr_t graph_add_memset_node(intptr_t graph, p_dependencies, p_memset_params) except? 0
cpdef object graph_memset_node_get_params(intptr_t node)
cpdef graph_memset_node_set_params(intptr_t node, p_node_params)
cpdef intptr_t graph_add_host_node(intptr_t graph, p_dependencies, p_node_params) except? 0
cpdef object graph_host_node_get_params(intptr_t node)
cpdef graph_host_node_set_params(intptr_t node, p_node_params)
cpdef intptr_t graph_add_child_graph_node(intptr_t graph, p_dependencies, intptr_t child_graph) except? 0
cpdef intptr_t graph_child_graph_node_get_graph(intptr_t node) except? 0
cpdef intptr_t graph_add_empty_node(intptr_t graph, p_dependencies) except? 0
cpdef intptr_t graph_add_event_record_node(intptr_t graph, p_dependencies, intptr_t event) except? 0
cpdef intptr_t graph_event_record_node_get_event(intptr_t node) except? 0
cpdef graph_event_record_node_set_event(intptr_t node, intptr_t event)
cpdef intptr_t graph_add_event_wait_node(intptr_t graph, p_dependencies, intptr_t event) except? 0
cpdef intptr_t graph_event_wait_node_get_event(intptr_t node) except? 0
cpdef graph_event_wait_node_set_event(intptr_t node, intptr_t event)
cpdef intptr_t graph_add_external_semaphores_signal_node(intptr_t graph, p_dependencies, node_params) except? 0
cpdef object graph_external_semaphores_signal_node_get_params(intptr_t h_node)
cpdef graph_external_semaphores_signal_node_set_params(intptr_t h_node, node_params)
cpdef intptr_t graph_add_external_semaphores_wait_node(intptr_t graph, p_dependencies, node_params) except? 0
cpdef object graph_external_semaphores_wait_node_get_params(intptr_t h_node)
cpdef graph_external_semaphores_wait_node_set_params(intptr_t h_node, node_params)
cpdef intptr_t graph_add_mem_alloc_node(intptr_t graph, p_dependencies, node_params) except? 0
cpdef object graph_mem_alloc_node_get_params(intptr_t node)
cpdef intptr_t graph_add_mem_free_node(intptr_t graph, p_dependencies, intptr_t dptr) except? 0
cpdef device_graph_mem_trim(int device)
cpdef intptr_t graph_clone(intptr_t original_graph) except? 0
cpdef intptr_t graph_node_find_in_clone(intptr_t original_node, intptr_t cloned_graph) except? 0
cpdef int graph_node_get_type(intptr_t node) except? -1
cpdef object graph_get_nodes(intptr_t graph)
cpdef object graph_get_root_nodes(intptr_t graph)
cpdef tuple graph_get_edges(intptr_t graph)
cpdef tuple graph_node_get_dependencies(intptr_t node)
cpdef tuple graph_node_get_dependent_nodes(intptr_t node)
cpdef graph_add_dependencies(intptr_t graph, from_, to, edge_data)
cpdef graph_remove_dependencies(intptr_t graph, from_, to, edge_data)
cpdef graph_destroy_node(intptr_t node)
cpdef intptr_t graph_instantiate(intptr_t graph, unsigned long long flags) except? 0
cpdef intptr_t graph_instantiate_with_flags(intptr_t graph, unsigned long long flags) except? 0
cpdef intptr_t graph_instantiate_with_params(intptr_t graph, instantiate_params) except? 0
cpdef unsigned long long graph_exec_get_flags(intptr_t graph_exec) except? 0
cpdef graph_exec_kernel_node_set_params(intptr_t h_graph_exec, intptr_t node, p_node_params)
cpdef graph_exec_memcpy_node_set_params(intptr_t h_graph_exec, intptr_t node, p_node_params)
cpdef graph_exec_memcpy_node_set_params_1d(intptr_t h_graph_exec, intptr_t node, dst, src, size_t count, int kind)
cpdef graph_exec_memset_node_set_params(intptr_t h_graph_exec, intptr_t node, p_node_params)
cpdef graph_exec_host_node_set_params(intptr_t h_graph_exec, intptr_t node, p_node_params)
cpdef graph_exec_child_graph_node_set_params(intptr_t h_graph_exec, intptr_t node, intptr_t child_graph)
cpdef graph_exec_event_record_node_set_event(intptr_t h_graph_exec, intptr_t h_node, intptr_t event)
cpdef graph_exec_event_wait_node_set_event(intptr_t h_graph_exec, intptr_t h_node, intptr_t event)
cpdef graph_exec_external_semaphores_signal_node_set_params(intptr_t h_graph_exec, intptr_t h_node, node_params)
cpdef graph_exec_external_semaphores_wait_node_set_params(intptr_t h_graph_exec, intptr_t h_node, node_params)
cpdef graph_node_set_enabled(intptr_t h_graph_exec, intptr_t h_node, unsigned int is_enabled)
cpdef unsigned int graph_node_get_enabled(intptr_t h_graph_exec, intptr_t h_node) except? 0
cpdef graph_upload(intptr_t graph_exec, intptr_t stream)
cpdef graph_launch(intptr_t graph_exec, intptr_t stream)
cpdef graph_exec_destroy(intptr_t graph_exec)
cpdef graph_destroy(intptr_t graph)
cpdef graph_debug_dot_print(intptr_t graph, path, unsigned int flags)
cpdef intptr_t user_object_create(ptr, intptr_t destroy, unsigned int initial_refcount, unsigned int flags) except? 0
cpdef user_object_retain(intptr_t object, unsigned int count)
cpdef user_object_release(intptr_t object, unsigned int count)
cpdef graph_retain_user_object(intptr_t graph, intptr_t object, unsigned int count, unsigned int flags)
cpdef graph_release_user_object(intptr_t graph, intptr_t object, unsigned int count)
cpdef intptr_t graph_add_node(intptr_t graph, p_dependencies, dependency_data, node_params) except? 0
cpdef graph_node_set_params(intptr_t node, node_params)
cpdef graph_exec_node_set_params(intptr_t graph_exec, intptr_t node, node_params)
cpdef unsigned long long graph_conditional_handle_create(intptr_t graph, unsigned int default_launch_value, unsigned int flags) except? 0
cpdef tuple get_driver_entry_point(symbol, unsigned long long flags)
cpdef tuple get_driver_entry_point_by_version(symbol, unsigned int cuda_version, unsigned long long flags)
cpdef intptr_t library_load_data(code, intptr_t jit_options, intptr_t jit_options_values, unsigned int num_jit_options, intptr_t library_options, intptr_t library_option_values, unsigned int num_library_options) except? 0
cpdef intptr_t library_load_from_file(file_name, intptr_t jit_options, intptr_t jit_options_values, unsigned int num_jit_options, intptr_t library_options, intptr_t library_option_values, unsigned int num_library_options) except? 0
cpdef library_unload(intptr_t library)
cpdef intptr_t library_get_kernel(intptr_t library, name) except? 0
cpdef tuple library_get_global(intptr_t library, name)
cpdef tuple library_get_managed(intptr_t library, name)
cpdef intptr_t library_get_unified_function(intptr_t library, symbol) except? 0
cpdef unsigned int library_get_kernel_count(intptr_t lib) except? 0
cpdef object library_enumerate_kernels(intptr_t lib)
cpdef kernel_set_attribute_for_device(intptr_t kernel, int attr, int value, int device)
cpdef intptr_t get_export_table(p_export_table_id) except? 0
cpdef intptr_t get_kernel(intptr_t entry_func_addr) except? 0
cpdef intptr_t graphics_egl_register_image(intptr_t image, unsigned int flags) except? 0
cpdef intptr_t egl_stream_consumer_connect(intptr_t egl_stream) except? 0
cpdef intptr_t egl_stream_consumer_connect_with_flags(intptr_t egl_stream, unsigned int flags) except? 0
cpdef egl_stream_consumer_disconnect(intptr_t conn)
cpdef intptr_t egl_stream_consumer_acquire_frame(intptr_t conn, intptr_t p_stream, unsigned int timeout) except? 0
cpdef egl_stream_consumer_release_frame(intptr_t conn, intptr_t p_cuda_resource, intptr_t p_stream)
cpdef intptr_t egl_stream_producer_connect(intptr_t egl_stream, unsigned int width, unsigned int height) except? 0
cpdef egl_stream_producer_disconnect(intptr_t conn)
cpdef egl_stream_producer_present_frame(intptr_t conn, eglframe, intptr_t p_stream)
cpdef object egl_stream_producer_return_frame(intptr_t conn, intptr_t p_stream)
cpdef object graphics_resource_get_mapped_egl_frame(intptr_t resource, unsigned int index, unsigned int mip_level)
cpdef intptr_t event_create_from_egl_sync(intptr_t egl_sync, unsigned int flags) except? 0
cpdef profiler_start()
cpdef profiler_stop()
cpdef intptr_t graphics_gl_register_image(GLuint image, GLenum target, unsigned int flags) except? 0
cpdef intptr_t graphics_gl_register_buffer(GLuint buffer, unsigned int flags) except? 0
cpdef int vdpau_get_device(VdpDevice vdp_device, intptr_t vdp_get_proc_address) except? -1
cpdef vdpau_set_vdpau_device(int device, VdpDevice vdp_device, intptr_t vdp_get_proc_address)
cpdef intptr_t graphics_vdpau_register_video_surface(VdpVideoSurface vdp_surface, unsigned int flags) except? 0
cpdef intptr_t graphics_vdpau_register_output_surface(VdpOutputSurface vdp_surface, unsigned int flags) except? 0
cpdef object get_device_properties(int device)
cpdef tuple stream_get_capture_info(intptr_t stream)
cpdef signal_external_semaphores_async(ext_sem_array, params_array, intptr_t stream)
cpdef wait_external_semaphores_async(ext_sem_array, params_array, intptr_t stream)
cpdef mem_prefetch_batch_async(dptrs, sizes, prefetch_locs, prefetch_loc_idxs, unsigned long long flags, intptr_t stream)
cpdef mem_discard_batch_async(dptrs, sizes, unsigned long long flags, intptr_t stream)
cpdef mem_discard_and_prefetch_batch_async(dptrs, sizes, prefetch_locs, prefetch_loc_idxs, unsigned long long flags, intptr_t stream)
cpdef intptr_t mem_get_default_mem_pool(location, int type) except? 0
cpdef intptr_t mem_get_mem_pool(location, int type) except? 0
cpdef mem_set_mem_pool(location, int type, intptr_t mem_pool)
cpdef intptr_t logs_register_callback(intptr_t callback_func, intptr_t user_data) except? 0
cpdef logs_unregister_callback(intptr_t callback)
cpdef unsigned int logs_current(unsigned int flags) except? 0
cpdef logs_dump_to_memory(intptr_t iterator, intptr_t buffer, intptr_t size, unsigned int flags)
cpdef intptr_t graph_node_get_containing_graph(intptr_t h_node) except? 0
cpdef unsigned int graph_node_get_local_id(intptr_t h_node) except? 0
cpdef unsigned long long graph_node_get_tools_id(intptr_t h_node) except? 0
cpdef unsigned int graph_get_id(intptr_t h_graph) except? 0
cpdef unsigned int graph_exec_get_id(intptr_t h_graph_exec) except? 0
cpdef unsigned long long graph_conditional_handle_create_v2(intptr_t graph, intptr_t ctx, unsigned int default_launch_value, unsigned int flags) except? 0
cpdef object device_get_dev_resource(int device, int type)
cpdef tuple dev_sm_resource_split_by_count(input, unsigned int flags, unsigned int min_count)
cpdef tuple dev_sm_resource_split(input, unsigned int flags, group_params)
cpdef intptr_t dev_resource_generate_desc(resources) except? 0
cpdef intptr_t green_ctx_create(intptr_t desc, int device, unsigned int flags) except? 0
cpdef execution_ctx_destroy(intptr_t ctx)
cpdef object execution_ctx_get_dev_resource(intptr_t ctx, int type)
cpdef int execution_ctx_get_device(intptr_t ctx) except? -1
cpdef unsigned long long execution_ctx_get_id(intptr_t ctx) except? 0
cpdef intptr_t execution_ctx_stream_create(intptr_t ctx, unsigned int flags, int priority) except? 0
cpdef execution_ctx_synchronize(intptr_t ctx)
cpdef object stream_get_dev_resource(intptr_t h_stream, int type)
cpdef execution_ctx_record_event(intptr_t ctx, intptr_t event)
cpdef execution_ctx_wait_event(intptr_t ctx, intptr_t event)
cpdef intptr_t device_get_execution_ctx(int device) except? 0
cpdef size_t func_get_param_count(intptr_t func) except? 0
cpdef launch_host_func_v2(intptr_t stream, intptr_t fn, intptr_t user_data, unsigned int sync_mode)
cpdef memcpy_with_attributes_async(dst, src, size_t size, attr, intptr_t stream)
cpdef memcpy_3d_with_attributes_async(op, unsigned long long flags, intptr_t stream)
cpdef object graph_node_get_params(intptr_t node)
cpdef stream_begin_recapture_to_graph(intptr_t stream, int mode, intptr_t graph, callback_data)
cpdef object mem_get_location_info(intptr_t dev_ptr, size_t size, size_t summary_granularity, size_t sampling_granularity)
