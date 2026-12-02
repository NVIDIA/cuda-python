.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.bindings._v2.runtime

----------
runtime_v2
----------

.. seealso::

   See the :doc:`migration guide <v2_migration>` for the differences between this module and the legacy :doc:`runtime <runtime>` module.

Data types used by CUDA Runtime
-------------------------------

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   ChannelFormatDesc
   ArraySparseProperties
   ArrayMemoryRequirements
   PitchedPtr
   Extent
   Pos
   MemCpy3dParms
   MemCpyNodeParams
   MemCpy3dPeerParms
   MemsetParams
   MemsetParamsV2
   AccessPolicyWindow
   HostNodeParams
   HostNodeParamsV2
   ResourceDesc
   ResourceViewDesc
   PointerAttributes
   FuncAttributes
   MemLocation
   MemAccessDesc
   MemPoolProps
   MemPoolPtrExportData
   MemAllocNodeParams
   MemAllocNodeParamsV2
   MemFreeNodeParams
   MemCpyAttributes
   Offset3d
   MemCpy3dOperand
   MemCpy3dBatchOp
   MemCpyBatchNodeParams
   Uuid
   DeviceProp
   IpcEventHandle
   IpcMemHandle
   MemFabricHandle
   ExternalMemoryHandleDesc
   ExternalMemoryBufferDesc
   ExternalMemoryMipmappedArrayDesc
   ExternalSemaphoreHandleDesc
   ExternalSemaphoreSignalParams
   ExternalSemaphoreWaitParams
   DevSmResource
   DevWorkqueueConfigResource
   DevWorkqueueResource
   DevSmResourceGroupParams
   DevResource
   LibraryHostUniversalFunctionAndDataTable
   KernelNodeParams
   KernelNodeParamsV2
   ExternalSemaphoreSignalNodeParams
   ExternalSemaphoreSignalNodeParamsV2
   ExternalSemaphoreWaitNodeParams
   ExternalSemaphoreWaitNodeParamsV2
   ConditionalNodeParams
   ChildGraphNodeParams
   EventRecordNodeParams
   EventWaitNodeParams
   GraphNodeParams
   GraphEdgeData
   GraphInstantiateParams
   GraphExecUpdateResultInfo
   GraphKernelNodeUpdate
   LaunchMemSyncDomainMap
   LaunchAttributeValue
   LaunchAttribute
   AsyncNotificationInfo
   TextureDesc
   EglPlaneDesc
   EglFrame
   Error
   ChannelFormatKind
   MemoryType
   MemCpyKind
   AccessProperty
   StreamCaptureStatus
   GraphRecaptureStatus
   StreamCaptureMode
   SynchronizationPolicy
   ClusterSchedulingPolicy
   StreamUpdateCaptureDependenciesFlags
   UserObjectFlags
   UserObjectRetainFlags
   HostTaskSyncMode
   GraphicsRegisterFlags
   GraphicsMapFlags
   GraphicsCubeFace
   ResourceType
   ResourceViewFormat
   SharedMemoryMode
   FuncAttribute
   FuncCache
   SharedMemConfig
   SharedCarveout
   ComputeMode
   Limit
   MemoryAdvise
   MemRangeAttribute
   FlushGPUDirectRDMAWritesOptions
   GPUDirectRDMAWritesOrdering
   FlushGPUDirectRDMAWritesScope
   FlushGPUDirectRDMAWritesTarget
   DeviceAttr
   MemPoolAttr
   MemLocationType
   MemAccessFlags
   MemAllocationType
   MemAllocationHandleType
   GraphMemAttributeType
   MemCpyFlags
   MemCpySrcAccessOrder
   MemCpy3dOperandType
   DeviceP2PAttr
   AtomicOperation
   AtomicOperationCapability
   ExternalMemoryHandleType
   ExternalSemaphoreHandleType
   DevSmResourceGroupFlags
   DevSmResourceSplitByCountFlags
   DevResourceType
   DevWorkqueueConfigScope
   JitOption
   LibraryOption
   JitCacheMode
   JitFallback
   CGScope
   KernelFunctionType
   GraphConditionalHandleFlags
   GraphConditionalNodeType
   GraphNodeType
   GraphChildGraphNodeOwnership
   GraphDependencyType
   GraphExecUpdateResult
   GraphInstantiateResult
   GraphKernelNodeField
   GetDriverEntryPointFlags
   DriverEntryPointQueryResult
   GraphDebugDotFlags
   GraphInstantiateFlags
   LaunchMemSyncDomain
   LaunchAttributePortableClusterMode
   LaunchAttributeID
   DeviceNumaConfig
   AsyncNotificationType
   LogLevel
   FabricOpStatusSource
   FabricOpStatusInfo
   SurfaceBoundaryMode
   SurfaceFormatMode
   TextureAddressMode
   TextureFilterMode
   TextureReadMode
   EglFrameType
   EglResourceLocationFlags
   EglColorFormat
   ArrayFlags
   ArraySparsePropertiesFlags
   DataType
   DeviceFlags
   Dim3
   EmulationMantissaControl
   EmulationSpecialValuesSupport
   EmulationStrategy
   EventFlags
   EventRecordFlags
   EventWaitFlags
   ExternalMemoryFlags
   ExternalSemaphoreSignalFlags
   ExternalSemaphoreWaitFlags
   GLDeviceList
   GLMapFlags
   GraphKernelNodePort
   GraphRecaptureCallbackData
   HostAllocFlags
   HostRegisterFlags
   InitDeviceFlags
   IpcMemFlags
   KernelNodeAttrID
   KernelNodeAttrValue
   MemAttachFlags
   MemPoolCreateUsage
   NvSciSyncAttr
   OccupancyFlags
   PeerAccessFlags
   RoundMode
   SpecialDevice
   SpecialStream
   StreamAttrID
   StreamAttrValue
   StreamFlags
   SurfaceType
   TextureType

Device Management
-----------------

This section describes the device management functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   device_reset
   device_synchronize
   device_set_limit
   device_get_limit
   device_get_texture_1d_linear_max_width
   device_get_cache_config
   device_get_stream_priority_range
   device_set_cache_config
   device_get_by_pci_bus_id
   device_get_pci_bus_id
   ipc_get_event_handle
   ipc_open_event_handle
   ipc_get_mem_handle
   ipc_open_mem_handle
   ipc_close_mem_handle
   device_flush_gpu_direct_rdma_writes
   device_register_async_notification
   device_unregister_async_notification
   get_device_count
   get_device_properties
   device_get_attribute
   device_get_host_atomic_capabilities
   device_get_default_mem_pool
   device_set_mem_pool
   device_get_mem_pool
   device_get_nv_sci_sync_attributes
   device_get_p2p_attribute
   device_get_p2p_atomic_capabilities
   choose_device
   init_device
   set_device
   get_device
   set_device_flags
   get_device_flags

Error Handling
--------------

This section describes the error handling functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   AddressOfConstantError
   AlreadyAcquiredError
   AlreadyMappedError
   ApiFailureBaseError
   ArrayIsMappedError
   AssertError
   CallRequiresNewerDriverError
   CapturedEventError
   CdpNotSupportedError
   CdpVersionMismatchError
   CompatNotSupportedOnDeviceError
   ContainedError
   ContextIsDestroyedError
   CooperativeLaunchTooLargeError
   CudaError
   DeviceAlreadyInUseError
   DeviceNotLicensedError
   DeviceUninitializedError
   DevicesUnavailableError
   DuplicateSurfaceNameError
   DuplicateTextureNameError
   DuplicateVariableNameError
   EccUncorrectableError
   ExternalDeviceError
   FabricNotReadyError
   CudaFileNotFoundError
   FunctionNotLoadedError
   GraphExecUpdateFailureError
   GraphRecaptureFailureError
   HardwareStackError
   HostMemoryAlreadyRegisteredError
   HostMemoryNotRegisteredError
   IllegalAddressError
   IllegalInstructionError
   IllegalStateError
   IncompatibleDriverContextError
   InitializationError
   InsufficientDriverError
   InsufficientLoaderVersionError
   InvalidAddressSpaceError
   InvalidChannelDescriptorError
   InvalidClusterSizeError
   InvalidConfigurationError
   InvalidDeviceError
   InvalidDeviceFunctionError
   InvalidDevicePointerError
   InvalidFilterSettingError
   InvalidGraphicsContextError
   InvalidHostPointerError
   InvalidKernelImageError
   InvalidMemcpyDirectionError
   InvalidNormSettingError
   InvalidPcError
   InvalidPitchValueError
   InvalidPtxError
   InvalidResourceConfigurationError
   InvalidResourceHandleError
   InvalidResourceTypeError
   InvalidSourceError
   InvalidSurfaceError
   InvalidSymbolError
   InvalidTextureBindingError
   InvalidTextureError
   InvalidValueError
   JitCompilationDisabledError
   JitCompilerNotFoundError
   LaunchFailureError
   LaunchFileScopedSurfError
   LaunchFileScopedTexError
   LaunchIncompatibleTexturingError
   LaunchMaxDepthExceededError
   LaunchOutOfResourcesError
   LaunchPendingCountExceededError
   LaunchTimeoutError
   LossyQueryError
   MapBufferObjectFailedError
   MemoryAllocationError
   MemoryValueTooLargeError
   MisalignedAddressError
   MissingConfigurationError
   MixedDeviceExecutionError
   MpsClientTerminatedError
   MpsConnectionFailedError
   MpsMaxClientsReachedError
   MpsMaxConnectionsReachedError
   MpsRpcFailureError
   MpsServerNotReadyError
   NoDeviceError
   NoKernelImageForDeviceError
   NotMappedAsArrayError
   NotMappedAsPointerError
   NotMappedError
   NotPermittedError
   NotReadyError
   NotSupportedError
   NotYetImplementedError
   NvlinkUncorrectableError
   OperatingSystemError
   PeerAccessAlreadyEnabledError
   PeerAccessNotEnabledError
   PeerAccessUnsupportedError
   PriorLaunchFailureError
   ProfilerAlreadyStartedError
   ProfilerAlreadyStoppedError
   ProfilerDisabledError
   ProfilerNotInitializedError
   SetOnActiveProcessError
   SharedObjectInitFailedError
   SharedObjectSymbolNotFoundError
   SoftwareValidityNotEstablishedError
   StartupFailureError
   StreamCaptureImplicitError
   StreamCaptureInvalidatedError
   StreamCaptureIsolationError
   StreamCaptureMergeError
   StreamCaptureUnjoinedError
   StreamCaptureUnmatchedError
   StreamCaptureUnsupportedError
   StreamCaptureWrongThreadError
   StreamDetachedError
   StubLibraryError
   SymbolNotFoundError
   SyncDepthExceededError
   SynchronizationError
   SystemDriverMismatchError
   SystemNotReadyError
   TensorMemoryLeakError
   TextureFetchFailedError
   TextureNotBoundError
   CudaTimeoutError
   TooManyPeersError
   UnknownError
   UnmapBufferObjectFailedError
   UnsupportedDevSideSyncError
   UnsupportedExecAffinityError
   UnsupportedLimitError
   UnsupportedPtxVersionError
   VersionTranslationError
   CudartUnloadingError

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   get_last_error
   peek_at_last_error
   get_error_name
   get_error_string

Stream Management
-----------------

This section describes the stream management functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   stream_create
   stream_create_with_flags
   stream_create_with_priority
   stream_get_priority
   stream_get_flags
   stream_get_id
   stream_get_device
   ctx_reset_persisting_l2cache
   stream_copy_attributes
   stream_get_attribute
   stream_set_attribute
   stream_destroy
   stream_wait_event
   stream_add_callback
   stream_synchronize
   stream_query
   stream_query_no_raise
   stream_attach_mem_async
   stream_begin_capture
   stream_begin_recapture_to_graph
   stream_begin_capture_to_graph
   thread_exchange_stream_capture_mode
   stream_end_capture
   stream_is_capturing
   stream_get_capture_info
   stream_update_capture_dependencies

Event Management
----------------

This section describes the event management functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   event_create
   event_create_with_flags
   event_record
   event_record_with_flags
   event_query
   event_query_no_raise
   event_synchronize
   event_destroy
   event_elapsed_time

External Resource Interoperability
----------------------------------

This section describes the external resource interoperability functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   import_external_memory
   external_memory_get_mapped_buffer
   external_memory_get_mapped_mipmapped_array
   destroy_external_memory
   import_external_semaphore
   signal_external_semaphores_async
   wait_external_semaphores_async
   destroy_external_semaphore

Execution Control
-----------------

This section describes the execution control functions of the CUDA runtime application programming interface.

Some functions have overloaded C++ API template versions documented separately in the C++ API Routines module.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   func_set_cache_config
   func_get_attributes
   func_set_attribute
   func_get_param_count
   launch_host_func
   launch_host_func_v2
   func_get_name
   func_get_param_info

Occupancy
---------

This section describes the occupancy calculation functions of the CUDA runtime application programming interface.

Besides the occupancy calculator functions (cudaOccupancyMaxActiveBlocksPerMultiprocessor and cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags), there are also C++ only occupancy-based launch configuration functions documented in C++ API Routines module.

See cudaOccupancyMaxPotentialBlockSize (C++ API), cudaOccupancyMaxPotentialBlockSize (C++ API), cudaOccupancyMaxPotentialBlockSizeVariableSMem (C++ API), cudaOccupancyMaxPotentialBlockSizeVariableSMem (C++ API) cudaOccupancyAvailableDynamicSMemPerBlock (C++ API),

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   occupancy_max_active_blocks_per_multiprocessor
   occupancy_available_dynamic_smem_per_block
   occupancy_max_active_blocks_per_multiprocessor_with_flags

Memory Management
-----------------

This section describes the memory management functions of the CUDA runtime application programming interface.

Some functions have overloaded C++ API template versions documented separately in the C++ API Routines module.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   malloc_managed
   malloc
   malloc_host
   malloc_pitch
   malloc_array
   free
   free_host
   free_array
   free_mipmapped_array
   host_alloc
   host_register
   host_unregister
   host_get_device_pointer
   host_get_flags
   malloc_3d
   malloc_3d_array
   malloc_mipmapped_array
   get_mipmapped_array_level
   memcpy_3d
   memcpy_3d_peer
   memcpy_3d_async
   memcpy_3d_peer_async
   mem_get_info
   array_get_info
   array_get_plane
   array_get_memory_requirements
   mipmapped_array_get_memory_requirements
   array_get_sparse_properties
   mipmapped_array_get_sparse_properties
   memcpy
   memcpy_peer
   memcpy_2d
   memcpy_2d_to_array
   memcpy_2d_from_array
   memcpy_2d_array_to_array
   memcpy_async
   memcpy_peer_async
   memcpy_batch_async
   memcpy_3d_batch_async
   memcpy_with_attributes_async
   memcpy_3d_with_attributes_async
   memcpy_2d_async
   memcpy_2d_to_array_async
   memcpy_2d_from_array_async
   memset
   memset_2d
   memset_3d
   memset_async
   memset_2d_async
   memset_3d_async
   mem_prefetch_async
   mem_prefetch_batch_async
   mem_discard_batch_async
   mem_discard_and_prefetch_batch_async
   mem_get_location_info
   mem_advise
   mem_range_get_attribute
   mem_range_get_attributes
   make_pitched_ptr
   make_pos
   make_extent

Stream Ordered Memory Allocator
-------------------------------

**overview**

The asynchronous allocator allows the user to allocate and free in stream order. All asynchronous accesses of the allocation must happen between the stream executions of the allocation and the free. If the memory is accessed outside of the promised stream order, a use before allocation / use after free error will cause undefined behavior.

The allocator is free to reallocate the memory as long as it can guarantee that compliant memory accesses will not overlap temporally. The allocator may refer to internal stream ordering as well as inter-stream dependencies (such as CUDA events and null stream dependencies) when establishing the temporal guarantee. The allocator may also insert inter-stream dependencies to establish the temporal guarantee.

**Supported Platforms**

Whether or not a device supports the integrated stream ordered memory allocator may be queried by calling cudaDeviceGetAttribute() with the device attribute cudaDevAttrMemoryPoolsSupported.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   malloc_async
   free_async
   mem_pool_trim_to
   mem_pool_set_attribute
   mem_pool_get_attribute
   mem_pool_set_access
   mem_pool_get_access
   mem_pool_create
   mem_pool_destroy
   mem_get_default_mem_pool
   mem_get_mem_pool
   mem_set_mem_pool
   malloc_from_pool_async
   mem_pool_export_to_shareable_handle
   mem_pool_import_from_shareable_handle
   mem_pool_export_pointer
   mem_pool_import_pointer

Unified Addressing
------------------

This section describes the unified addressing functions of the CUDA runtime application programming interface.

**Overview**

CUDA devices can share a unified address space with the host.

 For these devices there is no distinction between a device pointer and a host pointer -- the same pointer value may be used to access memory from the host program and from a kernel running on the device (with exceptions enumerated below).

**Supported Platforms**

Whether or not a device supports unified addressing may be queried by calling cudaGetDeviceProperties() with the device property cudaDeviceProp::unifiedAddressing.

Unified addressing is automatically enabled in 64-bit processes .

**Looking Up Information from Pointer Values**

It is possible to look up information about the memory which backs a pointer value. For instance, one may want to know if a pointer points to host or device memory. As another example, in the case of device memory, one may want to know on which CUDA device the memory resides. These properties may be queried using the function cudaPointerGetAttributes()

Since pointers are unique, it is not necessary to specify information about the pointers specified to cudaMemcpy() and other copy functions.

 The copy direction cudaMemcpyDefault may be used to specify that the CUDA runtime should infer the location of the pointer from its value.

**Automatic Mapping of Host Allocated Host Memory**

All host memory allocated through all devices using cudaMallocHost() and cudaHostAlloc() is always directly accessible from all devices that support unified addressing. This is the case regardless of whether or not the flags cudaHostAllocPortable and cudaHostAllocMapped are specified.

The pointer value through which allocated host memory may be accessed in kernels on all devices that support unified addressing is the same as the pointer value through which that memory is accessed on the host. It is not necessary to call cudaHostGetDevicePointer() to get the device pointer for these allocations.

Note that this is not the case for memory allocated using the flag cudaHostAllocWriteCombined, as discussed below.

**Direct Access of Peer Memory**

Upon enabling direct access from a device that supports unified addressing to another peer device that supports unified addressing using cudaDeviceEnablePeerAccess() all memory allocated in the peer device using cudaMalloc() and cudaMallocPitch() will immediately be accessible by the current device. The device pointer value through which any peer's memory may be accessed in the current device is the same pointer value through which that memory may be accessed from the peer device.

**Exceptions, Disjoint Addressing**

Not all memory may be accessed on devices through the same pointer value through which they are accessed on the host. These exceptions are host memory registered using cudaHostRegister() and host memory allocated using the flag cudaHostAllocWriteCombined. For these exceptions, there exists a distinct host and device address for the memory. The device address is guaranteed to not overlap any valid host pointer range and is guaranteed to have the same value across all devices that support unified addressing.

This device address may be queried using cudaHostGetDevicePointer() when a device using unified addressing is current. Either the host or the unified device pointer value may be used to refer to this memory in cudaMemcpy() and similar functions using the cudaMemcpyDefault memory direction.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   pointer_get_attributes

Peer Device Memory Access
-------------------------

This section describes the peer device memory access functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   device_can_access_peer
   device_enable_peer_access
   device_disable_peer_access

OpenGL Interoperability
-----------------------

This section describes the OpenGL interoperability functions of the CUDA runtime application programming interface. Note that mapping of OpenGL resources is performed with the graphics API agnostic, resource mapping interface described in Graphics Interopability.

    .. autoattribute:: cuda.bindings.runtime.cudaGLDeviceList.cudaGLDeviceListAll

        The CUDA devices for all GPUs used by the current OpenGL context

    .. autoattribute:: cuda.bindings.runtime.cudaGLDeviceList.cudaGLDeviceListCurrentFrame

        The CUDA devices for the GPUs used by the current OpenGL context in its currently rendering frame

    .. autoattribute:: cuda.bindings.runtime.cudaGLDeviceList.cudaGLDeviceListNextFrame

        The CUDA devices for the GPUs to be used by the current OpenGL context in the next frame

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   gl_get_devices
   graphics_gl_register_image
   graphics_gl_register_buffer

VDPAU Interoperability
----------------------

This section describes the VDPAU interoperability functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   vdpau_get_device
   vdpau_set_vdpau_device
   graphics_vdpau_register_video_surface
   graphics_vdpau_register_output_surface

EGL Interoperability
--------------------

This section describes the EGL interoperability functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   graphics_egl_register_image
   egl_stream_consumer_connect
   egl_stream_consumer_connect_with_flags
   egl_stream_consumer_disconnect
   egl_stream_consumer_acquire_frame
   egl_stream_consumer_release_frame
   egl_stream_producer_connect
   egl_stream_producer_disconnect
   egl_stream_producer_present_frame
   egl_stream_producer_return_frame
   graphics_resource_get_mapped_egl_frame
   event_create_from_egl_sync

Graphics Interoperability
-------------------------

This section describes the graphics interoperability functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   graphics_unregister_resource
   graphics_resource_set_map_flags
   graphics_map_resources
   graphics_unmap_resources
   graphics_resource_get_mapped_pointer
   graphics_sub_resource_get_mapped_array
   graphics_resource_get_mapped_mipmapped_array

Texture Object Management
-------------------------

This section describes the low level texture object management functions of the CUDA runtime application programming interface. The texture object API is only supported on devices of compute capability 3.0 or higher.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   get_channel_desc
   create_channel_desc
   create_texture_object
   destroy_texture_object
   get_texture_object_resource_desc
   get_texture_object_texture_desc
   get_texture_object_resource_view_desc

Surface Object Management
-------------------------

This section describes the low level texture object management functions of the CUDA runtime application programming interface. The surface object API is only supported on devices of compute capability 3.0 or higher.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   create_surface_object
   destroy_surface_object
   get_surface_object_resource_desc

Version Management
------------------

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   driver_get_version
   runtime_get_version
   get_local_runtime_version

Error Log Management Functions
------------------------------

This section describes the error log management functions of the CUDA runtime application programming interface. The Error Log Management interface will operate on both the CUDA Driver and CUDA Runtime.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   logs_register_callback
   logs_unregister_callback
   logs_current
   logs_dump_to_file
   logs_dump_to_memory

Graph Management
----------------

This section describes the graph management functions of CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   graph_create
   graph_add_kernel_node
   graph_kernel_node_get_params
   graph_kernel_node_set_params
   graph_kernel_node_copy_attributes
   graph_kernel_node_get_attribute
   graph_kernel_node_set_attribute
   graph_add_memcpy_node
   graph_add_memcpy_node_1d
   graph_memcpy_node_get_params
   graph_memcpy_node_set_params
   graph_memcpy_node_set_params_1d
   graph_add_memset_node
   graph_memset_node_get_params
   graph_memset_node_set_params
   graph_add_host_node
   graph_host_node_get_params
   graph_host_node_set_params
   graph_add_child_graph_node
   graph_child_graph_node_get_graph
   graph_add_empty_node
   graph_add_event_record_node
   graph_event_record_node_get_event
   graph_event_record_node_set_event
   graph_add_event_wait_node
   graph_event_wait_node_get_event
   graph_event_wait_node_set_event
   graph_add_external_semaphores_signal_node
   graph_external_semaphores_signal_node_get_params
   graph_external_semaphores_signal_node_set_params
   graph_add_external_semaphores_wait_node
   graph_external_semaphores_wait_node_get_params
   graph_external_semaphores_wait_node_set_params
   graph_add_mem_alloc_node
   graph_mem_alloc_node_get_params
   graph_add_mem_free_node
   graph_mem_free_node_get_params
   device_graph_mem_trim
   device_get_graph_mem_attribute
   device_set_graph_mem_attribute
   graph_clone
   graph_node_find_in_clone
   graph_node_get_type
   graph_node_get_containing_graph
   graph_node_get_local_id
   graph_node_get_tools_id
   graph_get_id
   graph_exec_get_id
   graph_get_nodes
   graph_get_root_nodes
   graph_get_edges
   graph_node_get_dependencies
   graph_node_get_dependent_nodes
   graph_add_dependencies
   graph_remove_dependencies
   graph_destroy_node
   graph_instantiate
   graph_instantiate_with_flags
   graph_instantiate_with_params
   graph_exec_get_flags
   graph_exec_kernel_node_set_params
   graph_exec_memcpy_node_set_params
   graph_exec_memcpy_node_set_params_1d
   graph_exec_memset_node_set_params
   graph_exec_host_node_set_params
   graph_exec_child_graph_node_set_params
   graph_exec_event_record_node_set_event
   graph_exec_event_wait_node_set_event
   graph_exec_external_semaphores_signal_node_set_params
   graph_exec_external_semaphores_wait_node_set_params
   graph_node_set_enabled
   graph_node_get_enabled
   graph_exec_update
   graph_upload
   graph_launch
   graph_exec_destroy
   graph_destroy
   graph_debug_dot_print
   user_object_create
   user_object_retain
   user_object_release
   graph_retain_user_object
   graph_release_user_object
   graph_add_node
   graph_node_set_params
   graph_node_get_params
   graph_exec_node_set_params
   graph_conditional_handle_create
   graph_conditional_handle_create_v2

Driver Entry Point Access
-------------------------

This section describes the driver entry point access functions of CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   get_driver_entry_point
   get_driver_entry_point_by_version
   get_export_table

Library Management
------------------

This section describes the library management functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   library_load_data
   library_load_from_file
   library_unload
   library_get_kernel
   library_get_global
   library_get_managed
   library_get_unified_function
   library_get_kernel_count
   library_enumerate_kernels
   kernel_set_attribute_for_device

Execution Context Management
----------------------------

This section describes the execution context management functions of the CUDA runtime application programming interface.

**Overview**

A CUDA execution context cudaExecutionContext_t serves as an abstraction for the contexts exposed by the CUDA Runtime, specifically green contexts and the primary context, and provides a unified programming model and API interface for contexts in the Runtime.

There are two primary ways today to obtain an execution context:

- cudaDeviceGetExecutionCtx: Returns the execution context that corresponds to the primary context of the specified device.

- cudaGreenCtxCreate: Creates a green context with the specified resources and returns an execution context.

Once you have an execution context at hand, you can perform context-level operations via the CUDA Runtime APIs. This includes:

- Submitting work via streams created with cudaExecutionCtxStreamCreate.

- Querying context via cudaExecutionCtxGetDevResource, cudaExecutionCtxGetDevice, etc.

- Synchronizing and tracking context-level operations via cudaExecutionCtxSynchronize, cudaExecutionCtxRecordEvent, cudaExecutionCtxWaitEvent.

- Performing context-level graph node operations via cudaGraphAddNode by specifying the context in ``nodeParams``. Note that individual node creation APIs, such as cudaGraphAddKernelNode, do not support specifying an execution context.

Note: The above APIs take in an explicit cudaExecutionContext_t handle and ignores the context that is current to the calling thread. This enables explicit context-based programming without relying on thread-local state. If no context is specified, the APIs return cudaErrorInvalidValue.

Note: Developers should treat cudaExecutionContext_t as an opaque handle and avoid assumptions about its underlying representation. The CUDA Runtime does not provide a way to convert this handle into driver-level contexts, such as ::CUcontext or ::CUgreenCtx.

**Lifetime of CUDA Resources**

The lifetime of CUDA resources (memory, streams, events, modules, etc) is not tied to the lifetime of the execution context. Their lifetime is tied to the device against which they were created. As such, usage of cudaDeviceReset() should be avoided to persist the lifetime of these resources.

**APIs Operating on Current Context**

The CUDA runtime does not provide a way to set an execution context as current. Since, the majority of the runtime APIs operate on the current context, we document below how the developer can work with these APIs.

**APIs Operating on Device Resources**

To work with these APIs (for example, cudaMalloc, cudaEventCreate, etc), developers are expected to call cudaSetDevice() prior to invoking them. Doing so does not impact functional correctness as these APIs operate on resources that are device-wide. If users have a context handle at hand, they can get the device handle from the context handle using cudaExecutionCtxGetDevice().

**APIs Operating on Context Resources**

These APIs (for example, cudaLaunchKernel, cudaMemcpyAsync, cudaMemsetAsync, etc) take in a stream and resources are inferred from the context bound to the stream at creation. See cudaExecutionCtxStreamCreate for more details. Developers are expected to use the stream-based APIs for context awareness and always pass an explicit stream handle to ensure context-awareness, and avoid reliance on the default NULL stream, which implicitly binds to the current context.

**Green Contexts**

Green contexts are a lightweight alternative to traditional contexts, that can be used to select a subset of device resources. This allows the developer to, for example, select SMs from distinct spatial partitions of the GPU and target them via CUDA stream operations, kernel launches, etc.

Here are the broad initial steps to follow to get started:

- (1) Start with an initial set of resources. For SM resources, they can be fetched via cudaDeviceGetDevResource. In case of workqueues, a new configuration can be used or an existing one queried via the cudaDeviceGetDevResource API.

- (2) Modify these resources by either partitioning them (in case of SMs) or changing the configuration (in case of workqueues). To partition SMs, we recommend cudaDevSmResourceSplit. Changing the workqueue configuration can be done directly in place.

- (3) Finalize the specification of resources by creating a descriptor via cudaDevResourceGenerateDesc.

- (4) Create a green context via cudaGreenCtxCreate. This provisions the resource, such as workqueues (until this step it was only a configuration specification).

- (5) Create a stream via cudaExecutionCtxStreamCreate, and use it throughout your application.

SMs

There are two possible partition operations - with cudaDevSmResourceSplitByCount the partitions created have to follow default SM count granularity requirements, so it will often be rounded up and aligned to a default value. On the other hand, cudaDevSmResourceSplit is explicit and allows for creation of non-equal groups. It will not round up automatically - instead it is the developer’s responsibility to query and set the correct values. These requirements can be queried with cudaDeviceGetDevResource to determine the alignment granularity (sm.smCoscheduledAlignment). A general guideline on the default values for each compute architecture:

- On Compute Architecture 7.X, 8.X, and all Tegra SoC:

  - The smCount must be a multiple of 2.

  - The alignment (and default value of coscheduledSmCount) is 2.

- On Compute Architecture 9.0+:

  - The smCount must be a multiple of 8, or coscheduledSmCount if provided.

  - The alignment (and default value of coscheduledSmCount) is 8. While the maximum value for coscheduled SM count is 32 on all Compute Architecture 9.0+, it's recommended to follow cluster size requirements. The portable cluster size and the max cluster size should be used in order to benefit from this co-scheduling.

Workqueues

For ``cudaDevResourceTypeWorkqueueConfig``, the resource specifies the expected maximum number of concurrent stream-ordered workloads via the ``wqConcurrencyLimit`` field. The ``sharingScope`` field determines how workqueue resources are shared:

- ``cudaDevWorkqueueConfigScopeDeviceCtx:`` Use all shared workqueue resources across all contexts (default driver behavior).

- ``cudaDevWorkqueueConfigScopeGreenCtxBalanced:`` When possible, use non-overlapping workqueue resources with other balanced green contexts.

The maximum concurrency limit depends on ::CUDA_DEVICE_MAX_CONNECTIONS and can be queried from the device via cudaDeviceGetDevResource. Configurations may exceed this concurrency limit, but the driver will not guarantee that work submission remains non-overlapping.

For ``cudaDevResourceTypeWorkqueue``, the resource represents a pre-existing workqueue that can be retrieved from existing execution contexts. This allows reusing workqueue resources across different execution contexts.

On Concurrency

Even if the green contexts have disjoint SM partitions, it is not guaranteed that the kernels launched in them will run concurrently or have forward progress guarantees. This is due to other resources that could cause a dependency. Using a combination of disjoint SMs and ``cudaDevWorkqueueConfigScopeGreenCtxBalanced`` workqueue configurations can provide the best chance of avoiding interference. More resources will be added in the future to provide stronger guarantees.

Additionally, there are two known scenarios, where its possible for the workload to run on more SMs than was provisioned (but never less).

- On Volta+ MPS: When ``CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`` is used, the set of SMs that are used for running kernels can be scaled up to the value of SMs used for the MPS client.

- On Compute Architecture 9.x: When a module with dynamic parallelism (CDP) is loaded, all future kernels running under green contexts may use and share an additional set of 2 SMs.

Memory Copy Operations

Green context restrictions apply to memory copy operations only when the copy is performed using a green context. For cross-device copies, green context restrictions may not be applied.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   device_get_dev_resource
   dev_sm_resource_split_by_count
   dev_sm_resource_split
   dev_resource_generate_desc
   green_ctx_create
   execution_ctx_destroy
   execution_ctx_get_dev_resource
   execution_ctx_get_device
   execution_ctx_get_id
   execution_ctx_stream_create
   execution_ctx_synchronize
   stream_get_dev_resource
   execution_ctx_record_event
   execution_ctx_wait_event
   device_get_execution_ctx

Interactions with the CUDA Driver API
-------------------------------------

This section describes the interactions between the CUDA Driver API and the CUDA Runtime API

**Execution Contexts**

The CUDA Runtime provides cudaExecutionContext_t as an abstraction over driver-level contexts—specifically, green contexts and the primary context.

There are two primary ways to obtain an execution context:

- cudaDeviceGetExecutionCtx: Returns the execution context that corresponds to the primary context of the specified device.

- cudaGreenCtxCreate: Creates a green context with the specified resources and returns an execution context.

Note: Developers should treat cudaExecutionContext_t as an opaque handle and avoid assumptions about its underlying representation. The CUDA Runtime does not provide a way to convert this handle into a ::CUcontext or ::CUgreenCtx.

**Primary Context (aka Device Execution Context)**

The primary context is the default execution context associated with a device in the Runtime. It can be obtained via a call to cudaDeviceGetExecutionCtx(). There is a one-to-one mapping between CUDA devices in the runtime and their primary contexts within a process.

From the CUDA Runtime’s perspective, a device and its primary context are functionally synonymous.

Unless explicitly overridden, either by making a different context current via the Driver API (e.g., ::cuCtxSetCurrent()) or by using an explicit execution context handle, the Runtime will implicitly initialize and use the primary context for API calls as needed.

**Initialization and Tear-Down**

Unless an explicit execution context is specified (see “Execution Context Management” for APIs), CUDA Runtime API calls operate on the CUDA Driver ::CUcontext which is current to the calling host thread. If no ::CUcontext is current to the calling thread when a CUDA Runtime API call which requires an active context is made, then the primary context (device execution context) for a device will be selected, made current to the calling thread, and initialized. The context will be initialized using the parameters specified by the CUDA Runtime API functions cudaSetDeviceFlags(), ::cudaD3D9SetDirect3DDevice(), ::cudaD3D10SetDirect3DDevice(), ::cudaD3D11SetDirect3DDevice(), cudaGLSetGLDevice(), and cudaVDPAUSetVDPAUDevice(). Note that these functions will fail with cudaErrorSetOnActiveProcess if they are called when the primary context for the specified device has already been initialized, except for cudaSetDeviceFlags() which will simply overwrite the previous settings.

The function cudaInitDevice() ensures that the primary context is initialized for the requested device but does not make it current to the calling thread.

The function cudaSetDevice() initializes the primary context for the specified device and makes it current to the calling thread by calling ::cuCtxSetCurrent().

Primary contexts will remain active until they are explicitly deinitialized using cudaDeviceReset(). The function cudaDeviceReset() will deinitialize the primary context for the calling thread's current device immediately. The context will remain current to all of the threads that it was current to. The next CUDA Runtime API call on any thread which requires an active context will trigger the reinitialization of that device's primary context.

Note that primary contexts are shared resources. It is recommended that the primary context not be reset except just before exit or to recover from an unspecified launch failure.

**CUcontext Interoperability**

Note that the use of multiple ::CUcontext s per device within a single process will substantially degrade performance and is strongly discouraged. Instead, it is highly recommended to either use execution contexts cudaExecutionContext_t or the implicit one-to-one device-to-primary context mapping for the process provided by the CUDA Runtime API.

If a non-primary ::CUcontext created by the CUDA Driver API is current to a thread then the CUDA Runtime API calls to that thread will operate on that ::CUcontext, with some exceptions listed below. Interoperability between data types is discussed in the following sections.

The function cudaDeviceEnablePeerAccess() and the rest of the peer access API may not be called when a non-primary CUcontext is current. To use the peer access APIs with a context created using the CUDA Driver API, it is necessary that the CUDA Driver API be used to access these features.

All CUDA Runtime API state (e.g, global variables' addresses and values) travels with its underlying ::CUcontext. In particular, if a ::CUcontext is moved from one thread to another then all CUDA Runtime API state will move to that thread as well.

Please note that attaching to legacy CUcontext (those with a version of 3010 as returned by ::cuCtxGetApiVersion()) is not possible. The CUDA Runtime will return cudaErrorIncompatibleDriverContext in such cases.

**Interactions between CUstream and cudaStream_t**

The types ::CUstream and cudaStream_t are identical and may be used interchangeably.

**Interactions between CUevent and cudaEvent_t**

The types ::CUevent and cudaEvent_t are identical and may be used interchangeably.

**Interactions between CUarray and cudaArray_t**

The types ::CUarray and struct ::cudaArray \* represent the same data type and may be used interchangeably by casting the two types between each other.

In order to use a ::CUarray in a CUDA Runtime API function which takes a struct ::cudaArray \*, it is necessary to explicitly cast the ::CUarray to a struct ::cudaArray \*.

In order to use a struct ::cudaArray \* in a CUDA Driver API function which takes a ::CUarray, it is necessary to explicitly cast the struct ::cudaArray \* to a ::CUarray .

**Interactions between CUgraphicsResource and cudaGraphicsResource_t**

The types ::CUgraphicsResource and cudaGraphicsResource_t represent the same data type and may be used interchangeably by casting the two types between each other.

In order to use a ::CUgraphicsResource in a CUDA Runtime API function which takes a cudaGraphicsResource_t, it is necessary to explicitly cast the ::CUgraphicsResource to a cudaGraphicsResource_t.

In order to use a cudaGraphicsResource_t in a CUDA Driver API function which takes a ::CUgraphicsResource, it is necessary to explicitly cast the cudaGraphicsResource_t to a ::CUgraphicsResource.

**Interactions between CUtexObject and cudaTextureObject_t**

The types ::CUtexObject and cudaTextureObject_t represent the same data type and may be used interchangeably by casting the two types between each other.

In order to use a ::CUtexObject in a CUDA Runtime API function which takes a cudaTextureObject_t, it is necessary to explicitly cast the ::CUtexObject to a cudaTextureObject_t.

In order to use a cudaTextureObject_t in a CUDA Driver API function which takes a ::CUtexObject, it is necessary to explicitly cast the cudaTextureObject_t to a ::CUtexObject.

**Interactions between CUsurfObject and cudaSurfaceObject_t**

The types ::CUsurfObject and cudaSurfaceObject_t represent the same data type and may be used interchangeably by casting the two types between each other.

In order to use a ::CUsurfObject in a CUDA Runtime API function which takes a cudaSurfaceObject_t, it is necessary to explicitly cast the ::CUsurfObject to a cudaSurfaceObject_t.

In order to use a cudaSurfaceObject_t in a CUDA Driver API function which takes a ::CUsurfObject, it is necessary to explicitly cast the cudaSurfaceObject_t to a ::CUsurfObject.

**Interactions between CUfunction and cudaFunction_t**

The types ::CUfunction and cudaFunction_t represent the same data type and may be used interchangeably by casting the two types between each other.

In order to use a cudaFunction_t in a CUDA Driver API function which takes a ::CUfunction, it is necessary to explicitly cast the cudaFunction_t to a ::CUfunction.

**Interactions between CUkernel and cudaKernel_t**

The types ::CUkernel and cudaKernel_t represent the same data type and may be used interchangeably by casting the two types between each other.

In order to use a cudaKernel_t in a CUDA Driver API function which takes a ::CUkernel, it is necessary to explicitly cast the cudaKernel_t to a ::CUkernel.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   get_kernel

Profiler Control
----------------

This section describes the profiler control functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   profiler_start
   profiler_stop

Deprecated Device Management
----------------------------

This section describes the deprecated device management functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   device_get_shared_mem_config
   device_set_shared_mem_config

Deprecated Execution Control
----------------------------

This section describes the deprecated execution control functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   func_set_shared_mem_config

Deprecated Memory Management
----------------------------

This section describes the deprecated memory management functions of the CUDA runtime application programming interface.

.. autosummary::
   :toctree: generated/runtime_v2/
   :nosignatures:

   memcpy_to_array
   memcpy_to_array_async
   memcpy_from_array
   memcpy_from_array_async
   memcpy_array_to_array
