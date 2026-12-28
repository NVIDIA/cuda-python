.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _v2-migration:

------------------------------------
Migrating to the ``_v2`` Bindings
------------------------------------

The ``cuda.bindings._v2`` package provides new bindings for the CUDA driver API
(:doc:`driver_v2 <driver_v2>`), the CUDA runtime API (:doc:`runtime_v2 <runtime_v2>`) and NVRTC
(:doc:`nvrtc_v2 <nvrtc_v2>`). They cover the same C APIs as the existing :doc:`driver <driver>`,
:doc:`runtime <runtime>` and :doc:`nvrtc <nvrtc>` modules but follow a more Pythonic design. This guide lists what changed so that
existing code can be ported.

Overview of changes
===================

Errors are raised as exceptions
-------------------------------

Legacy functions return a tuple that starts with a result code, such as
``(CUresult.CUDA_SUCCESS, value)`` or ``(cudaError_t.cudaSuccess, value)``. The new functions never return a result code.
A failing call raises an exception instead. The exceptions derive from ``DriverError`` for the
driver, ``CudaError`` for the runtime and ``NvrtcError`` for NVRTC, and there is one subclass per error code, for
example ``InvalidDeviceError``. The numeric status is available as ``e.status``
(a plain ``int``). The few functions that report an expected condition through their return
value are listed under *Status codes* in the *Driver* and *Runtime* sections.

Return values
-------------

A function with no outputs returns ``None``, a function with one output returns that
value directly, and a function with several outputs returns a ``tuple``. The order of
the outputs is the same as in the legacy API. Functions whose signature or return value changes beyond this are
noted in the tables below.

Naming
------

- Functions use ``snake_case`` with the ``cu``/``cuda``/``nvrtc`` prefix removed
  (``cuStreamCreate`` and ``cudaStreamCreate`` become ``stream_create``). Driver functions keep the version suffix of
  the C symbol (``mem_alloc_v2``), whereas the legacy module drops it.
- Parameters and struct members use ``snake_case``. A parameter that is a Python keyword gets a
  trailing underscore (``from_``). Python builtin names such as ``type`` and ``object`` are kept as they are.
  A struct member whose name would shadow an attribute of the class (``ptr``) or of the NumPy array that backs
  struct arrays (``data``, ``flags``, ``size``, ``device``) also gets a trailing underscore (``flags_``, ``data_``).
- Enumeration classes and structs use ``CamelCase`` with the ``CU``/``cuda``/``nvrtc`` prefix removed.
  Structs keep their C version suffix (``MemLocation_v1``) and there is a single class per
  versioned C type instead of several aliases.
- Enumeration members lose their common C prefix (``CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK``
  becomes ``DeviceAttribute.MAX_THREADS_PER_BLOCK``), and the old full names are not kept as aliases.
  Enumerations with a single member keep the part of the C name that identifies the member, because there is no
  second member to share a prefix with. For example ``CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS`` becomes
  ``IpcMemFlags.IPC_MEM_LAZY_ENABLE_PEER_ACCESS`` and ``CU_USER_OBJECT_NO_DESTRUCTOR_SYNC`` becomes
  ``UserObjectFlags.USER_OBJECT_NO_DESTRUCTOR_SYNC``. The *Prefix removed* columns below list what was removed in each case.

Handles are plain integers
--------------------------

Handle types such as ``CUcontext``, ``CUstream``, ``CUevent``, ``CUmodule``, ``CUdeviceptr``,
``cudaStream_t``, ``cudaEvent_t``, ``cudaGraph_t``, ``cudaMemPool_t`` and
``nvrtcProgram`` are no longer classes. Functions return them as ``int`` and accept only ``int``.
Legacy functions accepted ``None`` for a null handle. The new functions raise ``TypeError`` for ``None``;
pass ``0`` instead (for example ``stream_synchronize(0)`` for the default stream).
Use ``int(handle)`` to convert a legacy handle object.

Enumerations
------------

Enumeration classes are ``int`` subclasses. Functions accept either the enumeration members or plain integers.
Their members expose a description of the value automatically, so the individual members
are no longer documented one by one.

Structs
-------

Struct classes are generated extension types that wrap a C struct. They expose their address through the ``.ptr``
property (replacing ``getPtr()``), and can be created from existing memory with the
``from_ptr()``, ``from_data()`` (which takes a NumPy array of the matching ``*_dtype``) and ``from_buffer()`` class methods. Where a function takes a struct, the argument
is either a raw address (an ``int``) or the struct object itself. Wrapper objects of the legacy classes cannot be
passed in their place.

Arrays and buffers
------------------

Legacy functions took a Python list for an array and, for many of them, a separate parameter that gave the number of
elements, or the size of a buffer in bytes. The new functions take only the array or buffer and use its length as the
count, so those count and size parameters are removed. They are not listed one by one in the tables below, except for
the functions that keep an explicit count (``fabric_cpy_batch_async``, see *Arrays* under *Driver*). If several
arguments describe the same elements (for example ``from_``, ``to`` and ``edge_data`` of
``graph_add_dependencies``), their lengths must be equal, otherwise a ``ValueError`` is raised. What an argument
accepts depends on its element type:

- An array of handles, pointers, sizes or other scalars (``dependencies``, ``from_``, ``to``, ``dptrs``, ``sizes``,
  ``options``, ``option_values`` and so on) is a Python sequence, such as a ``list`` or a ``tuple``, of ``int`` (or of
  the matching enumeration for option names). A raw address raises ``TypeError``, because the length would be unknown.
  Where an array is optional, ``None`` means no elements.
- An array of structs (``edge_data``, ``dependency_data``, ``desc``, ``op_list``, ``prefetch_locs`` and so on) is an
  instance of the struct class, or ``None`` for NULL. A struct instance wraps an array: ``MemAccessDesc_v1(3)`` holds
  three elements, a default-constructed instance holds one, and ``len()`` gives the element count. A list of struct
  objects is not accepted. To wrap existing memory, use ``from_data()`` or ``from_ptr()``.
- A buffer whose size is derived from it (``param_setv``'s ``ptr`` and so on) is any object that supports the buffer
  protocol, such as ``bytes`` or a NumPy array, or ``None`` for NULL. A raw address raises ``TypeError``.

An array that a function returns (the node handles of ``graph_get_nodes`` and ``graph_get_root_nodes``, or ``from_``
and ``to`` of ``graph_get_edges``) is a Cython memoryview over a buffer that the caller owns, where the legacy
functions returned a ``list``. It supports ``len()``, indexing, slicing and iteration, but it is not a ``list``, so
``append()`` and the other list methods are not available. Call ``list()`` on it where a list is needed. Where a
function returns values of different types (``mem_range_get_attributes`` and ``pointer_get_attributes``), the result is
still a ``list``.

Strings and constants
---------------------

- ``get_error_string`` and ``get_error_name`` return ``str``, where the legacy functions returned ``bytes``.
- The ``#define`` constants that the legacy modules exposed as module attributes (``CU_MEMHOSTALLOC_PORTABLE`` and
  so on, or ``cudaHostAllocPortable`` in the runtime module) are now members of enumerations grouped by purpose, for example ``MemHostAllocFlags.PORTABLE``. Only a
  few ungrouped constants remain at module level, keeping their C names. In the driver module these are ``CUDA_VERSION``, ``CU_IPC_HANDLE_SIZE``,
  ``CU_TENSOR_MAP_NUM_QWORDS``, ``CU_LAUNCH_KERNEL_REQUIRED_BLOCK_DIM``, ``CUDA_EGL_INFINITE_TIMEOUT``, ``MAX_PLANES`` and, from CUDA 13.5, ``CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY``.
  The runtime module keeps ``CUDART_VERSION``, ``CUDA_EGL_MAX_PLANES``, ``CUDA_IPC_HANDLE_SIZE`` and, from CUDA 13.5, ``DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY`` (legacy ``cudaDevSmResourceGroupLocalityDomainIdAny``).

Driver
======

The ``cuda.bindings._v2.driver`` module replaces ``cuda.bindings.driver``. The deprecated driver APIs (texture references, surface references, ``cuLaunch*`` and ``cuParam*`` functions, ``cuCtxAttach``, and so on) are also available and follow the same rules. They are listed in the *Deprecated functions* table below.

Arrays
------

See *Arrays and buffers* above. The JIT and library option arrays (``options`` and ``option_values`` of
``module_load_data_ex``, ``link_create_v2``, ``link_add_data_v2`` and ``link_add_file_v2``, and ``jit_options``,
``jit_options_values``, ``library_options`` and ``library_option_values`` of ``library_load_data`` and
``library_load_from_file``) are sequences of the same length, so the legacy ``numOptions``, ``numJitOptions`` and
``numLibraryOptions`` parameters are removed.

The driver writes the outputs of the JIT options (for example, the sizes of the log buffers) into the option values.
The wrapper passes it a converted copy, so the sequence that is passed in is not modified, and the values after the
call are returned: ``module_load_data_ex``, ``library_load_data`` and ``library_load_from_file`` return
``(handle, option_values)``, and ``link_add_data_v2`` and ``link_add_file_v2`` return ``option_values``. These are lists
of integers, or ``None`` if no option values were passed. ``link_create_v2`` keeps its copy of the option values for
the life of the link state, and returns the state.

``fabric_cpy_batch_async`` is an exception to the rule that counts are removed. Its ``op_list`` is the integer address
of an array of ``CUDA_FABRIC_COPY_BATCH_OP`` structs, which cannot be wrapped as an array because of a nested union, so
the call is ``fabric_cpy_batch_async(num_ops, op_list, flags, h_stream)``, and the caller owns the memory and keeps the
count consistent with it.

Status codes
------------

Errors raise, with the following exceptions to the rule:

- ``stream_query`` and ``event_query`` raise ``NotReadyError`` while work is pending. ``stream_query_no_raise`` and
  ``event_query_no_raise`` return the status code as an ``int`` instead, which suits polling loops. These are the only
  functions with a ``_no_raise`` variant.
- ``graph_exec_update_v2`` does not raise when the update fails because the graph violates the constraints of graph
  update (``Result.ERROR_GRAPH_EXEC_UPDATE_FAILURE``). The returned ``GraphExecUpdateResultInfo_v1`` says why. Legacy
  returned the error code together with the info, so code that compared the code must now check ``result`` of the
  returned info instead.
- ``get_error_string`` and ``get_error_name`` raise ``InvalidValueError`` for an unknown error code. Legacy returned
  ``CUDA_ERROR_INVALID_VALUE`` together with ``None``. The runtime functions of the same name return the string
  ``"unrecognized error code"``.

Functions
---------

Where the C symbol has a version suffix (``cuCtxCreate_v2``), the legacy module generally exposes only the unsuffixed name, while the new module keeps the suffix, so one legacy function can map to several new ones. A few legacy functions (``cuCtxGetDevice_v2`` and similar) already carry the suffix. They have their own rows and map to the new function of the same name. Parameters that only give the number of elements of an array, or the size of a buffer, are removed (see *Arrays and buffers* above). Only changes to parameters and return values beyond the general rules above are noted. Renamed parameters are not listed.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Legacy
     - New
     - Notes
   * - ``cuArray3DCreate``
     - ``array_3d_create_v2``
     -
   * - ``cuArray3DGetDescriptor``
     - ``array_3d_get_descriptor_v2``
     -
   * - ``cuArrayCreate``
     - ``array_create_v2``
     -
   * - ``cuArrayDestroy``
     - ``array_destroy``
     -
   * - ``cuArrayGetDescriptor``
     - ``array_get_descriptor_v2``
     -
   * - ``cuArrayGetMemoryRequirements``
     - ``array_get_memory_requirements``
     -
   * - ``cuArrayGetPlane``
     - ``array_get_plane``
     -
   * - ``cuArrayGetSparseProperties``
     - ``array_get_sparse_properties``
     -
   * - ``cuCheckpointOperationComplete``
     - ``checkpoint_operation_complete``
     -
   * - ``cuCheckpointProcessCheckpoint``
     - ``checkpoint_process_checkpoint``
     -
   * - ``cuCheckpointProcessGetRestoreThreadId``
     - ``checkpoint_process_get_restore_thread_id``
     -
   * - ``cuCheckpointProcessGetState``
     - ``checkpoint_process_get_state``
     -
   * - ``cuCheckpointProcessLock``
     - ``checkpoint_process_lock``
     -
   * - ``cuCheckpointProcessRestore``
     - ``checkpoint_process_restore``
     -
   * - ``cuCheckpointProcessUnlock``
     - ``checkpoint_process_unlock``
     -
   * - ``cuCoredumpDeregisterCompleteCallback``
     - ``coredump_deregister_complete_callback``
     -
   * - ``cuCoredumpDeregisterStartCallback``
     - ``coredump_deregister_start_callback``
     -
   * - ``cuCoredumpGetAttribute``
     - ``coredump_get_attribute``
     - Returns only the value (``bytes``, ``bool`` or ``int``, depending on the attribute). The legacy function also returned ``size``.
   * - ``cuCoredumpGetAttributeGlobal``
     - ``coredump_get_attribute_global``
     - Returns only the value (``bytes``, ``bool`` or ``int``, depending on the attribute). The legacy function also returned ``size``.
   * - ``cuCoredumpRegisterCompleteCallback``
     - ``coredump_register_complete_callback``
     -
   * - ``cuCoredumpRegisterStartCallback``
     - ``coredump_register_start_callback``
     -
   * - ``cuCoredumpSetAttribute``
     - ``coredump_set_attribute``
     - Returns ``None``. The legacy function also returned ``size``.
   * - ``cuCoredumpSetAttributeGlobal``
     - ``coredump_set_attribute_global``
     - Returns ``None``. The legacy function also returned ``size``.
   * - ``cuCtxCreate``
     - ``ctx_create_v4``
     -
   * - ``cuCtxDestroy``
     - ``ctx_destroy_v2``
     -
   * - ``cuCtxDisablePeerAccess``
     - ``ctx_disable_peer_access``
     -
   * - ``cuCtxEnablePeerAccess``
     - ``ctx_enable_peer_access``
     -
   * - ``cuCtxFromGreenCtx``
     - ``ctx_from_green_ctx``
     -
   * - ``cuCtxGetApiVersion``
     - ``ctx_get_api_version``
     -
   * - ``cuCtxGetCacheConfig``
     - ``ctx_get_cache_config``
     -
   * - ``cuCtxGetCurrent``
     - ``ctx_get_current``
     -
   * - ``cuCtxGetDevResource``
     - ``ctx_get_dev_resource``
     -
   * - ``cuCtxGetDevice``
     - ``ctx_get_device``
     -
   * - ``cuCtxGetDevice``
     - ``ctx_get_device_v2``
     - Parameters added: ``ctx``.
   * - ``cuCtxGetDevice_v2``
     - ``ctx_get_device_v2``
     -
   * - ``cuCtxGetExecAffinity``
     - ``ctx_get_exec_affinity``
     -
   * - ``cuCtxGetFlags``
     - ``ctx_get_flags``
     -
   * - ``cuCtxGetId``
     - ``ctx_get_id``
     -
   * - ``cuCtxGetLimit``
     - ``ctx_get_limit``
     -
   * - ``cuCtxGetStreamPriorityRange``
     - ``ctx_get_stream_priority_range``
     -
   * - ``cuCtxPopCurrent``
     - ``ctx_pop_current_v2``
     -
   * - ``cuCtxPushCurrent``
     - ``ctx_push_current_v2``
     -
   * - ``cuCtxRecordEvent``
     - ``ctx_record_event``
     -
   * - ``cuCtxResetPersistingL2Cache``
     - ``ctx_reset_persisting_l2cache``
     -
   * - ``cuCtxSetCacheConfig``
     - ``ctx_set_cache_config``
     -
   * - ``cuCtxSetCurrent``
     - ``ctx_set_current``
     -
   * - ``cuCtxSetFlags``
     - ``ctx_set_flags``
     -
   * - ``cuCtxSetLimit``
     - ``ctx_set_limit``
     -
   * - ``cuCtxSynchronize``
     - ``ctx_synchronize``
     -
   * - ``cuCtxSynchronize``
     - ``ctx_synchronize_v2``
     - Parameters added: ``ctx``.
   * - ``cuCtxSynchronize_v2``
     - ``ctx_synchronize_v2``
     -
   * - ``cuCtxWaitEvent``
     - ``ctx_wait_event``
     -
   * - ``cuDestroyExternalMemory``
     - ``destroy_external_memory``
     -
   * - ``cuDestroyExternalSemaphore``
     - ``destroy_external_semaphore``
     -
   * - ``cuDevResourceGenerateDesc``
     - ``dev_resource_generate_desc``
     -
   * - ``cuDevSmResourceSplit``
     - ``dev_sm_resource_split``
     - Parameters removed: ``nbGroups``. ``groupParams`` takes a writable ``DevSmResourceGroupParams`` or ``None``; a read-only one raises ``ValueError``, since CUDA writes the discovered ``smCount`` into it. Returns ``(resources, remainder)``. The group count is no longer returned.
   * - ``cuDevSmResourceSplitByCount``
     - ``dev_sm_resource_split_by_count``
     - Parameters removed: ``nbGroups``. Returns ``(resources, remainder)``. The group count is no longer returned.
   * - ``cuDeviceCanAccessPeer``
     - ``device_can_access_peer``
     -
   * - ``cuDeviceGet``
     - ``device_get``
     -
   * - ``cuDeviceGetAttribute``
     - ``device_get_attribute``
     -
   * - ``cuDeviceGetByPCIBusId``
     - ``device_get_by_pci_bus_id``
     -
   * - ``cuDeviceGetCliqueCount``
     - ``device_get_clique_count``
     -
   * - ``cuDeviceGetCliqueInfo``
     - ``device_get_clique_info``
     - Parameters removed: ``count``. Returns the array of ``CliqueInfo`` directly. The count is no longer returned.
   * - ``cuDeviceGetCount``
     - ``device_get_count``
     -
   * - ``cuDeviceGetDefaultMemPool``
     - ``device_get_default_mem_pool``
     -
   * - ``cuDeviceGetDevResource``
     - ``device_get_dev_resource``
     -
   * - ``cuDeviceGetExecAffinitySupport``
     - ``device_get_exec_affinity_support``
     -
   * - ``cuDeviceGetFabricClusterUuid``
     - ``device_get_fabric_cluster_uuid``
     -
   * - ``cuDeviceGetGraphMemAttribute``
     - ``device_get_graph_mem_attribute``
     -
   * - ``cuDeviceGetHostAtomicCapabilities``
     - ``device_get_host_atomic_capabilities``
     - Parameters removed: ``count``.
   * - ``cuDeviceGetLuid``
     - ``device_get_luid``
     -
   * - ``cuDeviceGetMemPool``
     - ``device_get_mem_pool``
     -
   * - ``cuDeviceGetName``
     - ``device_get_name``
     -
   * - ``cuDeviceGetNvSciSyncAttributes``
     - ``device_get_nv_sci_sync_attributes``
     - Returns the populated ``nv_sci_sync_attr_list`` handle.
   * - ``cuDeviceGetP2PAtomicCapabilities``
     - ``device_get_p2p_atomic_capabilities``
     -
   * - ``cuDeviceGetP2PAttribute``
     - ``device_get_p2p_attribute``
     -
   * - ``cuDeviceGetPCIBusId``
     - ``device_get_pci_bus_id``
     -
   * - ``cuDeviceGetTexture1DLinearMaxWidth``
     - ``device_get_texture_1d_linear_max_width``
     -
   * - ``cuDeviceGetUuid``
     - ``device_get_uuid_v2``
     -
   * - ``cuDeviceGraphMemTrim``
     - ``device_graph_mem_trim``
     -
   * - ``cuDevicePrimaryCtxGetState``
     - ``device_primary_ctx_get_state``
     -
   * - ``cuDevicePrimaryCtxRelease``
     - ``device_primary_ctx_release_v2``
     -
   * - ``cuDevicePrimaryCtxReset``
     - ``device_primary_ctx_reset_v2``
     -
   * - ``cuDevicePrimaryCtxRetain``
     - ``device_primary_ctx_retain``
     -
   * - ``cuDevicePrimaryCtxSetFlags``
     - ``device_primary_ctx_set_flags_v2``
     -
   * - ``cuDeviceRegisterAsyncNotification``
     - ``device_register_async_notification``
     -
   * - ``cuDeviceSetGraphMemAttribute``
     - ``device_set_graph_mem_attribute``
     - ``value`` is a plain ``int`` (in bytes), not a pointer to the value (legacy took a pointer to the value, as ``Any``).
   * - ``cuDeviceSetMemPool``
     - ``device_set_mem_pool``
     -
   * - ``cuDeviceTotalMem``
     - ``device_total_mem_v2``
     -
   * - ``cuDeviceUnregisterAsyncNotification``
     - ``device_unregister_async_notification``
     -
   * - ``cuDriverGetVersion``
     - ``driver_get_version``
     -
   * - ``cuEGLStreamConsumerAcquireFrame``
     - ``egl_stream_consumer_acquire_frame``
     - Parameters removed: ``pCudaResource``. Returns the CUDA resource handle.
   * - ``cuEGLStreamConsumerConnect``
     - ``egl_stream_consumer_connect``
     -
   * - ``cuEGLStreamConsumerConnectWithFlags``
     - ``egl_stream_consumer_connect_with_flags``
     -
   * - ``cuEGLStreamConsumerDisconnect``
     - ``egl_stream_consumer_disconnect``
     -
   * - ``cuEGLStreamConsumerReleaseFrame``
     - ``egl_stream_consumer_release_frame``
     -
   * - ``cuEGLStreamProducerConnect``
     - ``egl_stream_producer_connect``
     -
   * - ``cuEGLStreamProducerDisconnect``
     - ``egl_stream_producer_disconnect``
     -
   * - ``cuEGLStreamProducerPresentFrame``
     - ``egl_stream_producer_present_frame``
     -
   * - ``cuEGLStreamProducerReturnFrame``
     - ``egl_stream_producer_return_frame``
     -
   * - ``cuEventCreate``
     - ``event_create``
     -
   * - ``cuEventCreateFromEGLSync``
     - ``event_create_from_egl_sync``
     -
   * - ``cuEventDestroy``
     - ``event_destroy_v2``
     -
   * - ``cuEventElapsedTime``
     - ``event_elapsed_time_v2``
     -
   * - ``cuEventQuery``
     - ``event_query``
     - Raises ``NotReadyError`` while the event has not completed. Returns ``None`` when it has.
   * - ``cuEventQuery``
     - ``event_query_no_raise``
     - Returns the status code as an ``int`` (``0`` when the event has completed, ``Result.ERROR_NOT_READY`` while it is pending) instead of raising.
   * - ``cuEventRecord``
     - ``event_record``
     -
   * - ``cuEventRecordWithFlags``
     - ``event_record_with_flags``
     -
   * - ``cuEventSynchronize``
     - ``event_synchronize``
     -
   * - ``cuExternalMemoryGetMappedBuffer``
     - ``external_memory_get_mapped_buffer``
     -
   * - ``cuExternalMemoryGetMappedMipmappedArray``
     - ``external_memory_get_mapped_mipmapped_array``
     -
   * - ``cuFabricCpyBatchAsync``
     - ``fabric_cpy_batch_async``
     - Keeps ``num_ops``, and ``op_list`` is an ``int`` address. See *Arrays*.
   * - ``CUfabricCpyOperandType``
     - ``FabricCpyOperandType``
     - ``CU_FABRIC_COPY_OPERAND_TYPE_``
   * - ``cuFlushGPUDirectRDMAWrites``
     - ``flush_gpu_direct_rdma_writes``
     -
   * - ``cuFuncGetAttribute``
     - ``func_get_attribute``
     -
   * - ``cuFuncGetModule``
     - ``func_get_module``
     -
   * - ``cuFuncGetName``
     - ``func_get_name``
     -
   * - ``cuFuncGetParamCount``
     - ``func_get_param_count``
     -
   * - ``cuFuncGetParamInfo``
     - ``func_get_param_info``
     -
   * - ``cuFuncIsLoaded``
     - ``func_is_loaded``
     -
   * - ``cuFuncLoad``
     - ``func_load``
     -
   * - ``cuFuncSetAttribute``
     - ``func_set_attribute``
     -
   * - ``cuFuncSetCacheConfig``
     - ``func_set_cache_config``
     -
   * - ``cuGLGetDevices``
     - ``gl_get_devices_v2``
     - Parameters removed: ``cudaDeviceCount``, which is replaced by the new parameter ``max_devices`` (default 64), the maximum number of ordinals returned: if more devices match, the result is truncated to the first ``max_devices``. Returns a NumPy ``int32`` array of device ordinals. The device count is no longer returned.
   * - ``cuGetErrorName``
     - ``get_error_name``
     -
   * - ``cuGetErrorString``
     - ``get_error_string``
     -
   * - ``cuGetExportTable``
     - ``get_export_table``
     -
   * - ``cuGetProcAddress``
     - ``get_proc_address_v2``
     -
   * - ``cuGraphAddBatchMemOpNode``
     - ``graph_add_batch_mem_op_node``
     -
   * - ``cuGraphAddChildGraphNode``
     - ``graph_add_child_graph_node``
     -
   * - ``cuGraphAddDependencies``
     - ``graph_add_dependencies_v2``
     -
   * - ``cuGraphAddEmptyNode``
     - ``graph_add_empty_node``
     -
   * - ``cuGraphAddEventRecordNode``
     - ``graph_add_event_record_node``
     -
   * - ``cuGraphAddEventWaitNode``
     - ``graph_add_event_wait_node``
     -
   * - ``cuGraphAddExternalSemaphoresSignalNode``
     - ``graph_add_external_semaphores_signal_node``
     -
   * - ``cuGraphAddExternalSemaphoresWaitNode``
     - ``graph_add_external_semaphores_wait_node``
     -
   * - ``cuGraphAddHostNode``
     - ``graph_add_host_node``
     -
   * - ``cuGraphAddKernelNode``
     - ``graph_add_kernel_node_v2``
     -
   * - ``cuGraphAddMemAllocNode``
     - ``graph_add_mem_alloc_node``
     -
   * - ``cuGraphAddMemFreeNode``
     - ``graph_add_mem_free_node``
     -
   * - ``cuGraphAddMemcpyNode``
     - ``graph_add_memcpy_node``
     -
   * - ``cuGraphAddMemsetNode``
     - ``graph_add_memset_node``
     -
   * - ``cuGraphAddNode``
     - ``graph_add_node_v2``
     -
   * - ``cuGraphAddNode``
     - ``graph_add_node_v3``
     -
   * - ``cuGraphAddNode_v3``
     - ``graph_add_node_v3``
     -
   * - ``cuGraphBatchMemOpNodeGetParams``
     - ``graph_batch_mem_op_node_get_params``
     -
   * - ``cuGraphBatchMemOpNodeSetParams``
     - ``graph_batch_mem_op_node_set_params``
     -
   * - ``cuGraphChildGraphNodeGetGraph``
     - ``graph_child_graph_node_get_graph``
     -
   * - ``cuGraphClone``
     - ``graph_clone``
     -
   * - ``cuGraphConditionalHandleCreate``
     - ``graph_conditional_handle_create``
     -
   * - ``cuGraphCreate``
     - ``graph_create``
     -
   * - ``cuGraphDebugDotPrint``
     - ``graph_debug_dot_print``
     -
   * - ``cuGraphDestroy``
     - ``graph_destroy``
     -
   * - ``cuGraphDestroyNode``
     - ``graph_destroy_node``
     -
   * - ``cuGraphEventRecordNodeGetEvent``
     - ``graph_event_record_node_get_event``
     -
   * - ``cuGraphEventRecordNodeSetEvent``
     - ``graph_event_record_node_set_event``
     -
   * - ``cuGraphEventWaitNodeGetEvent``
     - ``graph_event_wait_node_get_event``
     -
   * - ``cuGraphEventWaitNodeSetEvent``
     - ``graph_event_wait_node_set_event``
     -
   * - ``cuGraphExecBatchMemOpNodeSetParams``
     - ``graph_exec_batch_mem_op_node_set_params``
     -
   * - ``cuGraphExecChildGraphNodeSetParams``
     - ``graph_exec_child_graph_node_set_params``
     -
   * - ``cuGraphExecDestroy``
     - ``graph_exec_destroy``
     -
   * - ``cuGraphExecEventRecordNodeSetEvent``
     - ``graph_exec_event_record_node_set_event``
     -
   * - ``cuGraphExecEventWaitNodeSetEvent``
     - ``graph_exec_event_wait_node_set_event``
     -
   * - ``cuGraphExecExternalSemaphoresSignalNodeSetParams``
     - ``graph_exec_external_semaphores_signal_node_set_params``
     -
   * - ``cuGraphExecExternalSemaphoresWaitNodeSetParams``
     - ``graph_exec_external_semaphores_wait_node_set_params``
     -
   * - ``cuGraphExecGetFlags``
     - ``graph_exec_get_flags``
     -
   * - ``cuGraphExecGetId``
     - ``graph_exec_get_id``
     -
   * - ``cuGraphExecHostNodeSetParams``
     - ``graph_exec_host_node_set_params``
     -
   * - ``cuGraphExecKernelNodeSetParams``
     - ``graph_exec_kernel_node_set_params_v2``
     -
   * - ``cuGraphExecMemcpyNodeSetParams``
     - ``graph_exec_memcpy_node_set_params``
     -
   * - ``cuGraphExecMemsetNodeSetParams``
     - ``graph_exec_memset_node_set_params``
     -
   * - ``cuGraphExecNodeSetParams``
     - ``graph_exec_node_set_params``
     -
   * - ``cuGraphExecUpdate``
     - ``graph_exec_update_v2``
     - Returns a ``GraphExecUpdateResultInfo_v1``. A failed update that is caused by the graph violating the constraints of graph update (``Result.ERROR_GRAPH_EXEC_UPDATE_FAILURE``) does not raise, because the returned ``result``, ``error_node`` and ``error_from_node`` say why it failed. Any other error raises. The legacy function returned the error code together with the info.
   * - ``cuGraphExternalSemaphoresSignalNodeGetParams``
     - ``graph_external_semaphores_signal_node_get_params``
     -
   * - ``cuGraphExternalSemaphoresSignalNodeSetParams``
     - ``graph_external_semaphores_signal_node_set_params``
     -
   * - ``cuGraphExternalSemaphoresWaitNodeGetParams``
     - ``graph_external_semaphores_wait_node_get_params``
     -
   * - ``cuGraphExternalSemaphoresWaitNodeSetParams``
     - ``graph_external_semaphores_wait_node_set_params``
     -
   * - ``cuGraphGetEdges``
     - ``graph_get_edges``
     - Parameters removed: ``numEdges``. Returns ``(from_, to, edge_data)``. The edge count is no longer returned.
   * - ``cuGraphGetEdges``
     - ``graph_get_edges_v2``
     - Parameters removed: ``numEdges``. Returns ``(from_, to, edge_data)``. The edge count is no longer returned.
   * - ``cuGraphGetId``
     - ``graph_get_id``
     -
   * - ``cuGraphGetNodes``
     - ``graph_get_nodes``
     - Parameters removed: ``numNodes``. Returns an array of node handles. The count is no longer returned.
   * - ``cuGraphGetRootNodes``
     - ``graph_get_root_nodes``
     - Parameters removed: ``numRootNodes``. Returns an array of node handles. The count is no longer returned.
   * - ``cuGraphHostNodeGetParams``
     - ``graph_host_node_get_params``
     -
   * - ``cuGraphHostNodeSetParams``
     - ``graph_host_node_set_params``
     -
   * - ``cuGraphInstantiate``
     - ``graph_instantiate``
     -
   * - ``cuGraphInstantiateWithParams``
     - ``graph_instantiate_with_params``
     -
   * - ``cuGraphKernelNodeCopyAttributes``
     - ``graph_kernel_node_copy_attributes``
     -
   * - ``cuGraphKernelNodeGetAttribute``
     - ``graph_kernel_node_get_attribute``
     -
   * - ``cuGraphKernelNodeGetParams``
     - ``graph_kernel_node_get_params_v2``
     -
   * - ``cuGraphKernelNodeSetAttribute``
     - ``graph_kernel_node_set_attribute``
     -
   * - ``cuGraphKernelNodeSetParams``
     - ``graph_kernel_node_set_params_v2``
     -
   * - ``cuGraphLaunch``
     - ``graph_launch``
     -
   * - ``cuGraphMemAllocNodeGetParams``
     - ``graph_mem_alloc_node_get_params``
     -
   * - ``cuGraphMemFreeNodeGetParams``
     - ``graph_mem_free_node_get_params``
     -
   * - ``cuGraphMemcpyNodeGetParams``
     - ``graph_memcpy_node_get_params``
     -
   * - ``cuGraphMemcpyNodeSetParams``
     - ``graph_memcpy_node_set_params``
     -
   * - ``cuGraphMemsetNodeGetParams``
     - ``graph_memset_node_get_params``
     -
   * - ``cuGraphMemsetNodeSetParams``
     - ``graph_memset_node_set_params``
     -
   * - ``cuGraphNodeFindInClone``
     - ``graph_node_find_in_clone``
     -
   * - ``cuGraphNodeGetContainingGraph``
     - ``graph_node_get_containing_graph``
     -
   * - ``cuGraphNodeGetDependencies``
     - ``graph_node_get_dependencies``
     - Parameters removed: ``numDependencies``. Returns ``(dependencies, edge_data)``. The count is no longer returned.
   * - ``cuGraphNodeGetDependencies``
     - ``graph_node_get_dependencies_v2``
     - Parameters removed: ``numDependencies``. Returns ``(dependencies, edge_data)``. The count is no longer returned.
   * - ``cuGraphNodeGetDependentNodes``
     - ``graph_node_get_dependent_nodes``
     - Parameters removed: ``numDependentNodes``. Returns ``(dependent_nodes, edge_data)``. The count is no longer returned.
   * - ``cuGraphNodeGetDependentNodes``
     - ``graph_node_get_dependent_nodes_v2``
     - Parameters removed: ``numDependentNodes``. Returns ``(dependent_nodes, edge_data)``. The count is no longer returned.
   * - ``cuGraphNodeGetEnabled``
     - ``graph_node_get_enabled``
     -
   * - ``cuGraphNodeGetLocalId``
     - ``graph_node_get_local_id``
     -
   * - ``cuGraphNodeGetParams``
     - ``graph_node_get_params``
     -
   * - ``cuGraphNodeGetToolsId``
     - ``graph_node_get_tools_id``
     -
   * - ``cuGraphNodeGetType``
     - ``graph_node_get_type``
     -
   * - ``cuGraphNodeSetEnabled``
     - ``graph_node_set_enabled``
     -
   * - ``cuGraphNodeSetParams``
     - ``graph_node_set_params``
     -
   * - ``cuGraphNodeSetParams``
     - ``graph_node_set_params_v2``
     -
   * - ``cuGraphNodeSetParams_v2``
     - ``graph_node_set_params_v2``
     -
   * - ``cuGraphReleaseUserObject``
     - ``graph_release_user_object``
     -
   * - ``cuGraphRemoveDependencies``
     - ``graph_remove_dependencies_v2``
     -
   * - ``cuGraphRetainUserObject``
     - ``graph_retain_user_object``
     -
   * - ``cuGraphUpload``
     - ``graph_upload``
     -
   * - ``cuGraphicsEGLRegisterImage``
     - ``graphics_egl_register_image``
     -
   * - ``cuGraphicsGLRegisterBuffer``
     - ``graphics_gl_register_buffer``
     -
   * - ``cuGraphicsGLRegisterImage``
     - ``graphics_gl_register_image``
     -
   * - ``cuGraphicsMapResources``
     - ``graphics_map_resources``
     -
   * - ``cuGraphicsResourceGetMappedEglFrame``
     - ``graphics_resource_get_mapped_egl_frame``
     - Output ``eglFrame`` is now an input: the caller supplies the address of a buffer to fill.
   * - ``cuGraphicsResourceGetMappedMipmappedArray``
     - ``graphics_resource_get_mapped_mipmapped_array``
     -
   * - ``cuGraphicsResourceGetMappedPointer``
     - ``graphics_resource_get_mapped_pointer_v2``
     -
   * - ``cuGraphicsResourceSetMapFlags``
     - ``graphics_resource_set_map_flags_v2``
     -
   * - ``cuGraphicsSubResourceGetMappedArray``
     - ``graphics_sub_resource_get_mapped_array``
     -
   * - ``cuGraphicsUnmapResources``
     - ``graphics_unmap_resources``
     -
   * - ``cuGraphicsUnregisterResource``
     - ``graphics_unregister_resource``
     -
   * - ``cuGraphicsVDPAURegisterOutputSurface``
     - ``graphics_vdpau_register_output_surface``
     -
   * - ``cuGraphicsVDPAURegisterVideoSurface``
     - ``graphics_vdpau_register_video_surface``
     -
   * - ``cuGreenCtxCreate``
     - ``green_ctx_create``
     -
   * - ``cuGreenCtxDestroy``
     - ``green_ctx_destroy``
     -
   * - ``cuGreenCtxGetDevResource``
     - ``green_ctx_get_dev_resource``
     -
   * - ``cuGreenCtxGetId``
     - ``green_ctx_get_id``
     -
   * - ``cuGreenCtxRecordEvent``
     - ``green_ctx_record_event``
     -
   * - ``cuGreenCtxStreamCreate``
     - ``green_ctx_stream_create``
     -
   * - ``cuGreenCtxWaitEvent``
     - ``green_ctx_wait_event``
     -
   * - ``cuImportExternalMemory``
     - ``import_external_memory``
     -
   * - ``cuImportExternalSemaphore``
     - ``import_external_semaphore``
     -
   * - ``cuInit``
     - ``init``
     -
   * - ``cuIpcCloseMemHandle``
     - ``ipc_close_mem_handle``
     -
   * - ``cuIpcGetEventHandle``
     - ``ipc_get_event_handle``
     -
   * - ``cuIpcGetMemHandle``
     - ``ipc_get_mem_handle``
     -
   * - ``cuIpcOpenEventHandle``
     - ``ipc_open_event_handle``
     -
   * - ``cuIpcOpenMemHandle``
     - ``ipc_open_mem_handle_v2``
     -
   * - ``cuKernelGetAttribute``
     - ``kernel_get_attribute``
     -
   * - ``cuKernelGetFunction``
     - ``kernel_get_function``
     -
   * - ``cuKernelGetLibrary``
     - ``kernel_get_library``
     -
   * - ``cuKernelGetName``
     - ``kernel_get_name``
     -
   * - ``cuKernelGetParamCount``
     - ``kernel_get_param_count``
     -
   * - ``cuKernelGetParamInfo``
     - ``kernel_get_param_info``
     -
   * - ``cuKernelSetAttribute``
     - ``kernel_set_attribute``
     -
   * - ``cuKernelSetCacheConfig``
     - ``kernel_set_cache_config``
     -
   * - ``cuLaunchCooperativeKernel``
     - ``launch_cooperative_kernel``
     -
   * - ``cuLaunchHostFunc``
     - ``launch_host_func``
     -
   * - ``cuLaunchHostFunc``
     - ``launch_host_func_v2``
     - Parameters added: ``sync_mode``.
   * - ``cuLaunchHostFunc_v2``
     - ``launch_host_func_v2``
     -
   * - ``cuLaunchKernel``
     - ``launch_kernel``
     -
   * - ``cuLaunchKernelEx``
     - ``launch_kernel_ex``
     -
   * - ``cuLibraryEnumerateKernels``
     - ``library_enumerate_kernels``
     - Parameters removed: ``numKernels``. Returns an array of kernel handles.
   * - ``cuLibraryGetGlobal``
     - ``library_get_global``
     -
   * - ``cuLibraryGetKernel``
     - ``library_get_kernel``
     -
   * - ``cuLibraryGetKernelCount``
     - ``library_get_kernel_count``
     -
   * - ``cuLibraryGetManaged``
     - ``library_get_managed``
     -
   * - ``cuLibraryGetModule``
     - ``library_get_module``
     -
   * - ``cuLibraryGetUnifiedFunction``
     - ``library_get_unified_function``
     -
   * - ``cuLibraryLoadData``
     - ``library_load_data``
     - Returns ``(library, jit_options_values)``: the values of ``jit_options_values`` after the call, where the driver writes the outputs of the JIT options. See *Arrays*.
   * - ``cuLibraryLoadFromFile``
     - ``library_load_from_file``
     - Returns ``(library, jit_options_values)``: the values of ``jit_options_values`` after the call, where the driver writes the outputs of the JIT options. See *Arrays*.
   * - ``cuLibraryUnload``
     - ``library_unload``
     -
   * - ``cuLinkAddData``
     - ``link_add_data_v2``
     - Returns the values of ``option_values`` after the call (``None`` if it was ``None``), where the driver writes the outputs of the options. See *Arrays*.
   * - ``cuLinkAddFile``
     - ``link_add_file_v2``
     - Returns the values of ``option_values`` after the call (``None`` if it was ``None``), where the driver writes the outputs of the options. See *Arrays*.
   * - ``cuLinkComplete``
     - ``link_complete``
     - Returns the linked image as ``bytes``. ``sizeOut`` is no longer returned.
   * - ``cuLinkCreate``
     - ``link_create_v2``
     -
   * - ``cuLinkDestroy``
     - ``link_destroy``
     -
   * - ``cuLogicalEndpointAddDevice``
     - ``logical_endpoint_add_device``
     -
   * - ``cuLogicalEndpointBindAddr``
     - ``logical_endpoint_bind_addr``
     -
   * - ``cuLogicalEndpointBindMem``
     - ``logical_endpoint_bind_mem``
     -
   * - ``cuLogicalEndpointCreate``
     - ``logical_endpoint_create``
     -
   * - ``cuLogicalEndpointDestroy``
     - ``logical_endpoint_destroy``
     -
   * - ``cuLogicalEndpointExport``
     - ``logical_endpoint_export``
     -
   * - ``cuLogicalEndpointGetLimits``
     - ``logical_endpoint_get_limits``
     -
   * - ``cuLogicalEndpointIdRelease``
     - ``logical_endpoint_id_release``
     -
   * - ``cuLogicalEndpointIdReserve``
     - ``logical_endpoint_id_reserve``
     -
   * - ``cuLogicalEndpointImport``
     - ``logical_endpoint_import``
     -
   * - ``cuLogicalEndpointQuery``
     - ``logical_endpoint_query``
     -
   * - ``cuLogicalEndpointUnbind``
     - ``logical_endpoint_unbind``
     -
   * - ``cuLogsCurrent``
     - ``logs_current``
     -
   * - ``cuLogsDumpToFile``
     - ``logs_dump_to_file``
     -
   * - ``cuLogsDumpToMemory``
     - ``logs_dump_to_memory``
     -
   * - ``cuLogsRegisterCallback``
     - ``logs_register_callback``
     -
   * - ``cuLogsUnregisterCallback``
     - ``logs_unregister_callback``
     -
   * - ``cuMemAddressFree``
     - ``mem_address_free``
     -
   * - ``cuMemAddressReserve``
     - ``mem_address_reserve``
     -
   * - ``cuMemAdvise``
     - ``mem_advise_v2``
     -
   * - ``cuMemAlloc``
     - ``mem_alloc_v2``
     -
   * - ``cuMemAllocAsync``
     - ``mem_alloc_async``
     -
   * - ``cuMemAllocFromPoolAsync``
     - ``mem_alloc_from_pool_async``
     -
   * - ``cuMemAllocHost``
     - ``mem_alloc_host_v2``
     -
   * - ``cuMemAllocManaged``
     - ``mem_alloc_managed``
     -
   * - ``cuMemAllocPitch``
     - ``mem_alloc_pitch_v2``
     -
   * - ``cuMemBatchDecompressAsync``
     - ``mem_batch_decompress_async``
     -
   * - ``cuMemCreate``
     - ``mem_create``
     -
   * - ``cuMemDiscardAndPrefetchBatchAsync``
     - ``mem_discard_and_prefetch_batch_async``
     -
   * - ``cuMemDiscardBatchAsync``
     - ``mem_discard_batch_async``
     -
   * - ``cuMemExportToShareableHandle``
     - ``mem_export_to_shareable_handle``
     -
   * - ``cuMemFree``
     - ``mem_free_v2``
     -
   * - ``cuMemFreeAsync``
     - ``mem_free_async``
     -
   * - ``cuMemFreeHost``
     - ``mem_free_host``
     -
   * - ``cuMemGetAccess``
     - ``mem_get_access``
     -
   * - ``cuMemGetAddressRange``
     - ``mem_get_address_range_v2``
     -
   * - ``cuMemGetAllocationGranularity``
     - ``mem_get_allocation_granularity``
     -
   * - ``cuMemGetAllocationPropertiesFromHandle``
     - ``mem_get_allocation_properties_from_handle``
     -
   * - ``cuMemGetDefaultMemPool``
     - ``mem_get_default_mem_pool``
     -
   * - ``cuMemGetHandleForAddressRange``
     - ``mem_get_handle_for_address_range``
     -
   * - ``cuMemGetInfo``
     - ``mem_get_info_v2``
     -
   * - ``cuMemGetLocationInfo``
     - ``mem_get_location_info``
     - Parameters removed: ``location_out``. Returns the array of ``MemLocation_v1`` entries.
   * - ``cuMemGetMemPool``
     - ``mem_get_mem_pool``
     -
   * - ``cuMemHostAlloc``
     - ``mem_host_alloc``
     -
   * - ``cuMemHostGetDevicePointer``
     - ``mem_host_get_device_pointer_v2``
     -
   * - ``cuMemHostGetFlags``
     - ``mem_host_get_flags``
     -
   * - ``cuMemHostRegister``
     - ``mem_host_register_v2``
     -
   * - ``cuMemHostUnregister``
     - ``mem_host_unregister``
     -
   * - ``cuMemImportFromShareableHandle``
     - ``mem_import_from_shareable_handle``
     -
   * - ``cuMemMap``
     - ``mem_map``
     -
   * - ``cuMemMapArrayAsync``
     - ``mem_map_array_async``
     -
   * - ``cuMemPoolCreate``
     - ``mem_pool_create``
     -
   * - ``cuMemPoolDestroy``
     - ``mem_pool_destroy``
     -
   * - ``cuMemPoolExportPointer``
     - ``mem_pool_export_pointer``
     -
   * - ``cuMemPoolExportToShareableHandle``
     - ``mem_pool_export_to_shareable_handle``
     -
   * - ``cuMemPoolGetAccess``
     - ``mem_pool_get_access``
     -
   * - ``cuMemPoolGetAttribute``
     - ``mem_pool_get_attribute``
     -
   * - ``cuMemPoolImportFromShareableHandle``
     - ``mem_pool_import_from_shareable_handle``
     -
   * - ``cuMemPoolImportPointer``
     - ``mem_pool_import_pointer``
     -
   * - ``cuMemPoolSetAccess``
     - ``mem_pool_set_access``
     -
   * - ``cuMemPoolSetAttribute``
     - ``mem_pool_set_attribute``
     - ``value`` is a plain ``int``, which is converted to the type of the attribute (legacy took a pointer to the value, as ``Any``), as in the runtime module.
   * - ``cuMemPoolTrimTo``
     - ``mem_pool_trim_to``
     -
   * - ``cuMemPrefetchAsync``
     - ``mem_prefetch_async_v2``
     -
   * - ``cuMemPrefetchBatchAsync``
     - ``mem_prefetch_batch_async``
     -
   * - ``cuMemRangeGetAttribute``
     - ``mem_range_get_attribute``
     -
   * - ``cuMemRangeGetAttributes``
     - ``mem_range_get_attributes``
     - Parameters removed: ``numAttributes``.
   * - ``cuMemRelease``
     - ``mem_release``
     -
   * - ``cuMemRetainAllocationHandle``
     - ``mem_retain_allocation_handle``
     -
   * - ``cuMemSetAccess``
     - ``mem_set_access``
     -
   * - ``cuMemSetMemPool``
     - ``mem_set_mem_pool``
     -
   * - ``cuMemUnmap``
     - ``mem_unmap``
     -
   * - ``cuMemcpy``
     - ``memcpy``
     -
   * - ``cuMemcpy2D``
     - ``memcpy_2d_v2``
     -
   * - ``cuMemcpy2DAsync``
     - ``memcpy_2d_async_v2``
     -
   * - ``cuMemcpy2DUnaligned``
     - ``memcpy_2d_unaligned_v2``
     -
   * - ``cuMemcpy3D``
     - ``memcpy_3d_v2``
     -
   * - ``cuMemcpy3DAsync``
     - ``memcpy_3d_async_v2``
     -
   * - ``cuMemcpy3DBatchAsync``
     - ``memcpy_3d_batch_async_v2``
     -
   * - ``cuMemcpy3DPeer``
     - ``memcpy_3d_peer``
     -
   * - ``cuMemcpy3DPeerAsync``
     - ``memcpy_3d_peer_async``
     -
   * - ``cuMemcpy3DWithAttributesAsync``
     - ``memcpy_3d_with_attributes_async``
     -
   * - ``cuMemcpyAsync``
     - ``memcpy_async``
     -
   * - ``cuMemcpyAtoA``
     - ``memcpy_atoa_v2``
     -
   * - ``cuMemcpyAtoD``
     - ``memcpy_atod_v2``
     -
   * - ``cuMemcpyAtoH``
     - ``memcpy_atoh_v2``
     -
   * - ``cuMemcpyAtoHAsync``
     - ``memcpy_atoh_async_v2``
     -
   * - ``cuMemcpyBatchAsync``
     - ``memcpy_batch_async``
     - Parameters removed: ``count``, ``numAttrs``.
   * - ``cuMemcpyBatchAsync``
     - ``memcpy_batch_async_v2``
     -
   * - ``cuMemcpyDtoA``
     - ``memcpy_dtoa_v2``
     -
   * - ``cuMemcpyDtoD``
     - ``memcpy_dtod_v2``
     -
   * - ``cuMemcpyDtoDAsync``
     - ``memcpy_dtod_async_v2``
     -
   * - ``cuMemcpyDtoH``
     - ``memcpy_dtoh_v2``
     -
   * - ``cuMemcpyDtoHAsync``
     - ``memcpy_dtoh_async_v2``
     -
   * - ``cuMemcpyHtoA``
     - ``memcpy_htoa_v2``
     -
   * - ``cuMemcpyHtoAAsync``
     - ``memcpy_htoa_async_v2``
     -
   * - ``cuMemcpyHtoD``
     - ``memcpy_htod_v2``
     -
   * - ``cuMemcpyHtoDAsync``
     - ``memcpy_htod_async_v2``
     -
   * - ``cuMemcpyPeer``
     - ``memcpy_peer``
     -
   * - ``cuMemcpyPeerAsync``
     - ``memcpy_peer_async``
     -
   * - ``cuMemcpyWithAttributesAsync``
     - ``memcpy_with_attributes_async``
     -
   * - ``cuMemsetD16``
     - ``memset_d16_v2``
     -
   * - ``cuMemsetD16Async``
     - ``memset_d16_async``
     -
   * - ``cuMemsetD2D16``
     - ``memset_d2d16_v2``
     -
   * - ``cuMemsetD2D16Async``
     - ``memset_d2d16_async``
     -
   * - ``cuMemsetD2D32``
     - ``memset_d2d32_v2``
     -
   * - ``cuMemsetD2D32Async``
     - ``memset_d2d32_async``
     -
   * - ``cuMemsetD2D8``
     - ``memset_d2d8_v2``
     -
   * - ``cuMemsetD2D8Async``
     - ``memset_d2d8_async``
     -
   * - ``cuMemsetD32``
     - ``memset_d32_v2``
     -
   * - ``cuMemsetD32Async``
     - ``memset_d32_async``
     -
   * - ``cuMemsetD8``
     - ``memset_d8_v2``
     -
   * - ``cuMemsetD8Async``
     - ``memset_d8_async``
     -
   * - ``cuMipmappedArrayCreate``
     - ``mipmapped_array_create``
     -
   * - ``cuMipmappedArrayDestroy``
     - ``mipmapped_array_destroy``
     -
   * - ``cuMipmappedArrayGetLevel``
     - ``mipmapped_array_get_level``
     -
   * - ``cuMipmappedArrayGetMemoryRequirements``
     - ``mipmapped_array_get_memory_requirements``
     -
   * - ``cuMipmappedArrayGetSparseProperties``
     - ``mipmapped_array_get_sparse_properties``
     -
   * - ``cuModuleEnumerateFunctions``
     - ``module_enumerate_functions``
     - Parameters removed: ``numFunctions``. Returns an array of function handles.
   * - ``cuModuleGetFunction``
     - ``module_get_function``
     -
   * - ``cuModuleGetFunctionCount``
     - ``module_get_function_count``
     -
   * - ``cuModuleGetGlobal``
     - ``module_get_global_v2``
     -
   * - ``cuModuleGetLoadingMode``
     - ``module_get_loading_mode``
     -
   * - ``cuModuleLoad``
     - ``module_load``
     -
   * - ``cuModuleLoadData``
     - ``module_load_data``
     -
   * - ``cuModuleLoadDataEx``
     - ``module_load_data_ex``
     - Returns ``(module, option_values)``: the values of ``option_values`` after the call, where the driver writes the outputs of the options. See *Arrays*.
   * - ``cuModuleLoadFatBinary``
     - ``module_load_fat_binary``
     -
   * - ``cuModuleUnload``
     - ``module_unload``
     -
   * - ``cuMulticastAddDevice``
     - ``multicast_add_device``
     -
   * - ``cuMulticastBindAddr``
     - ``multicast_bind_addr``
     -
   * - ``cuMulticastBindAddr``
     - ``multicast_bind_addr_v2``
     - Parameters added: ``dev``.
   * - ``cuMulticastBindAddr_v2``
     - ``multicast_bind_addr_v2``
     -
   * - ``cuMulticastBindMem``
     - ``multicast_bind_mem``
     -
   * - ``cuMulticastBindMem``
     - ``multicast_bind_mem_v2``
     - Parameters added: ``dev``.
   * - ``cuMulticastBindMem_v2``
     - ``multicast_bind_mem_v2``
     -
   * - ``cuMulticastCreate``
     - ``multicast_create``
     -
   * - ``cuMulticastGetGranularity``
     - ``multicast_get_granularity``
     -
   * - ``cuMulticastUnbind``
     - ``multicast_unbind``
     -
   * - ``cuOccupancyAvailableDynamicSMemPerBlock``
     - ``occupancy_available_dynamic_smem_per_block``
     -
   * - ``cuOccupancyMaxActiveBlocksPerMultiprocessor``
     - ``occupancy_max_active_blocks_per_multiprocessor``
     -
   * - ``cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags``
     - ``occupancy_max_active_blocks_per_multiprocessor_with_flags``
     -
   * - ``cuOccupancyMaxActiveClusters``
     - ``occupancy_max_active_clusters``
     -
   * - ``cuOccupancyMaxPotentialBlockSize``
     - ``occupancy_max_potential_block_size``
     -
   * - ``cuOccupancyMaxPotentialBlockSizeWithFlags``
     - ``occupancy_max_potential_block_size_with_flags``
     -
   * - ``cuOccupancyMaxPotentialClusterSize``
     - ``occupancy_max_potential_cluster_size``
     -
   * - ``cuPointerGetAttribute``
     - ``pointer_get_attribute``
     -
   * - ``cuPointerGetAttributes``
     - ``pointer_get_attributes``
     - Parameters removed: ``numAttributes``.
   * - ``cuPointerSetAttribute``
     - ``pointer_set_attribute``
     -
   * - ``cuProfilerStart``
     - ``profiler_start``
     -
   * - ``cuProfilerStop``
     - ``profiler_stop``
     -
   * - ``cuSignalExternalSemaphoresAsync``
     - ``signal_external_semaphores_async``
     -
   * - ``cuStreamAddCallback``
     - ``stream_add_callback``
     -
   * - ``cuStreamAttachMemAsync``
     - ``stream_attach_mem_async``
     -
   * - ``cuStreamBatchMemOp``
     - ``stream_batch_mem_op_v2``
     -
   * - ``cuStreamBeginCapture``
     - ``stream_begin_capture_v2``
     -
   * - ``cuStreamBeginCaptureToCig``
     - ``stream_begin_capture_to_cig``
     -
   * - ``cuStreamBeginCaptureToGraph``
     - ``stream_begin_capture_to_graph``
     -
   * - ``cuStreamBeginRecaptureToGraph``
     - ``stream_begin_recapture_to_graph``
     -
   * - ``cuStreamCopyAttributes``
     - ``stream_copy_attributes``
     -
   * - ``cuStreamCreate``
     - ``stream_create``
     -
   * - ``cuStreamCreateWithPriority``
     - ``stream_create_with_priority``
     -
   * - ``cuStreamDestroy``
     - ``stream_destroy_v2``
     -
   * - ``cuStreamEndCapture``
     - ``stream_end_capture``
     -
   * - ``cuStreamEndCaptureToCig``
     - ``stream_end_capture_to_cig``
     -
   * - ``cuStreamGetAttribute``
     - ``stream_get_attribute``
     -
   * - ``cuStreamGetCaptureInfo``
     - ``stream_get_capture_info_v2``
     - Returns a 4-tuple. The dependency count is no longer returned and edge data is not included.
   * - ``cuStreamGetCaptureInfo``
     - ``stream_get_capture_info_v3``
     - Returns a 5-tuple. The dependency count is no longer returned.
   * - ``cuStreamGetCtx``
     - ``stream_get_ctx``
     -
   * - ``cuStreamGetCtx``
     - ``stream_get_ctx_v2``
     - Returns a 2-tuple ``(ctx, green_ctx)``. The legacy function returned only the context.
   * - ``cuStreamGetCtx_v2``
     - ``stream_get_ctx_v2``
     -
   * - ``cuStreamGetDevResource``
     - ``stream_get_dev_resource``
     -
   * - ``cuStreamGetDevice``
     - ``stream_get_device``
     -
   * - ``cuStreamGetFlags``
     - ``stream_get_flags``
     -
   * - ``cuStreamGetGreenCtx``
     - ``stream_get_green_ctx``
     -
   * - ``cuStreamGetId``
     - ``stream_get_id``
     -
   * - ``cuStreamGetPriority``
     - ``stream_get_priority``
     -
   * - ``cuStreamIsCapturing``
     - ``stream_is_capturing``
     -
   * - ``cuStreamQuery``
     - ``stream_query``
     - Raises ``NotReadyError`` while the stream has pending work. Returns ``None`` when it is idle.
   * - ``cuStreamQuery``
     - ``stream_query_no_raise``
     - Returns the status code as an ``int`` (``0`` when the stream is idle, ``Result.ERROR_NOT_READY`` while work is pending) instead of raising.
   * - ``cuStreamSetAttribute``
     - ``stream_set_attribute``
     -
   * - ``cuStreamSynchronize``
     - ``stream_synchronize``
     -
   * - ``cuStreamUpdateCaptureDependencies``
     - ``stream_update_capture_dependencies_v2``
     -
   * - ``cuStreamWaitEvent``
     - ``stream_wait_event``
     -
   * - ``cuStreamWaitValue32``
     - ``stream_wait_value32_v2``
     -
   * - ``cuStreamWaitValue64``
     - ``stream_wait_value64_v2``
     -
   * - ``cuStreamWriteValue32``
     - ``stream_write_value32_v2``
     -
   * - ``cuStreamWriteValue64``
     - ``stream_write_value64_v2``
     -
   * - ``cuSurfObjectCreate``
     - ``surf_object_create``
     -
   * - ``cuSurfObjectDestroy``
     - ``surf_object_destroy``
     -
   * - ``cuSurfObjectGetResourceDesc``
     - ``surf_object_get_resource_desc``
     -
   * - ``CUtensorMapAllocClass``
     - ``TensorMapAllocClass``
     - ``CU_TENSOR_MAP_ALLOC_CLASS_``
   * - ``cuTensorMapEncodeIm2col``
     - ``tensor_map_encode_im2col``
     -
   * - ``cuTensorMapEncodeIm2colWide``
     - ``tensor_map_encode_im2col_wide``
     -
   * - ``cuTensorMapEncodeTiled``
     - ``tensor_map_encode_tiled``
     -
   * - ``cuTensorMapReplaceAddress``
     - ``tensor_map_replace_address``
     -
   * - ``cuTensorMapSetAllocationClass``
     - ``tensor_map_set_allocation_class``
     -
   * - ``cuTexObjectCreate``
     - ``tex_object_create``
     -
   * - ``cuTexObjectDestroy``
     - ``tex_object_destroy``
     -
   * - ``cuTexObjectGetResourceDesc``
     - ``tex_object_get_resource_desc``
     -
   * - ``cuTexObjectGetResourceViewDesc``
     - ``tex_object_get_resource_view_desc``
     -
   * - ``cuTexObjectGetTextureDesc``
     - ``tex_object_get_texture_desc``
     -
   * - ``cuThreadExchangeStreamCaptureMode``
     - ``thread_exchange_stream_capture_mode``
     -
   * - ``cuUserObjectCreate``
     - ``user_object_create``
     - ``ptr`` is a buffer (also a read-only one such as ``bytes``), an address or ``None``, as before. CUDA keeps the pointer and passes it to the destroy callback after the call returns, so a buffer must be kept alive until then.
   * - ``cuUserObjectRelease``
     - ``user_object_release``
     -
   * - ``cuUserObjectRetain``
     - ``user_object_retain``
     -
   * - ``cuVDPAUCtxCreate``
     - ``vdpau_ctx_create_v2``
     -
   * - ``cuVDPAUGetDevice``
     - ``vdpau_get_device``
     -
   * - ``cuWaitExternalSemaphoresAsync``
     - ``wait_external_semaphores_async``
     -
   * - ``cuDeviceComputeCapability``
     - ``device_compute_capability``
     -
   * - ``cuDeviceGetProperties``
     - ``device_get_properties``
     -
   * - ``cuLaunchCooperativeKernelMultiDevice``
     - ``launch_cooperative_kernel_multi_device``
     -
   * - *(none)*
     - ``graph_instantiate_with_flags``
     - Legacy exposes this C function as ``cuGraphInstantiate``.
   * - *(none)*
     - ``ctx_create_v3``
     - Legacy does not expose ``cuCtxCreate_v3``. ``cuCtxCreate`` maps to ``ctx_create_v4``.

Deprecated functions
--------------------

These functions are deprecated in the CUDA driver API but are still available in the new module. The general rules above apply. Texture and surface references are handles, so they are ``int`` values like the other handle types.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Legacy
     - New
     - Notes
   * - ``cuCtxAttach``
     - ``ctx_attach``
     -
   * - ``cuCtxDetach``
     - ``ctx_detach``
     -
   * - ``cuCtxGetSharedMemConfig``
     - ``ctx_get_shared_mem_config``
     -
   * - ``cuCtxSetSharedMemConfig``
     - ``ctx_set_shared_mem_config``
     -
   * - ``cuFuncSetBlockShape``
     - ``func_set_block_shape``
     -
   * - ``cuFuncSetSharedMemConfig``
     - ``func_set_shared_mem_config``
     -
   * - ``cuFuncSetSharedSize``
     - ``func_set_shared_size``
     -
   * - ``cuLaunch``
     - ``launch``
     -
   * - ``cuLaunchGrid``
     - ``launch_grid``
     -
   * - ``cuLaunchGridAsync``
     - ``launch_grid_async``
     -
   * - ``cuModuleGetSurfRef``
     - ``module_get_surf_ref``
     -
   * - ``cuModuleGetTexRef``
     - ``module_get_tex_ref``
     -
   * - ``cuParamSetSize``
     - ``param_set_size``
     -
   * - ``cuParamSetTexRef``
     - ``param_set_tex_ref``
     -
   * - ``cuParamSetf``
     - ``param_setf``
     -
   * - ``cuParamSeti``
     - ``param_seti``
     -
   * - ``cuParamSetv``
     - ``param_setv``
     -
   * - ``cuSurfRefGetArray``
     - ``surf_ref_get_array``
     -
   * - ``cuSurfRefSetArray``
     - ``surf_ref_set_array``
     -
   * - ``cuTexRefCreate``
     - ``tex_ref_create``
     -
   * - ``cuTexRefDestroy``
     - ``tex_ref_destroy``
     -
   * - ``cuTexRefGetAddress``
     - ``tex_ref_get_address_v2``
     -
   * - ``cuTexRefGetAddressMode``
     - ``tex_ref_get_address_mode``
     -
   * - ``cuTexRefGetArray``
     - ``tex_ref_get_array``
     -
   * - ``cuTexRefGetBorderColor``
     - ``tex_ref_get_border_color``
     -
   * - ``cuTexRefGetFilterMode``
     - ``tex_ref_get_filter_mode``
     -
   * - ``cuTexRefGetFlags``
     - ``tex_ref_get_flags``
     -
   * - ``cuTexRefGetFormat``
     - ``tex_ref_get_format``
     -
   * - ``cuTexRefGetMaxAnisotropy``
     - ``tex_ref_get_max_anisotropy``
     -
   * - ``cuTexRefGetMipmapFilterMode``
     - ``tex_ref_get_mipmap_filter_mode``
     -
   * - ``cuTexRefGetMipmapLevelBias``
     - ``tex_ref_get_mipmap_level_bias``
     -
   * - ``cuTexRefGetMipmapLevelClamp``
     - ``tex_ref_get_mipmap_level_clamp``
     -
   * - ``cuTexRefGetMipmappedArray``
     - ``tex_ref_get_mipmapped_array``
     -
   * - ``cuTexRefSetAddress``
     - ``tex_ref_set_address_v2``
     -
   * - ``cuTexRefSetAddress2D``
     - ``tex_ref_set_address2d_v3``
     -
   * - ``cuTexRefSetAddressMode``
     - ``tex_ref_set_address_mode``
     -
   * - ``cuTexRefSetArray``
     - ``tex_ref_set_array``
     -
   * - ``cuTexRefSetBorderColor``
     - ``tex_ref_set_border_color``
     -
   * - ``cuTexRefSetFilterMode``
     - ``tex_ref_set_filter_mode``
     -
   * - ``cuTexRefSetFlags``
     - ``tex_ref_set_flags``
     -
   * - ``cuTexRefSetFormat``
     - ``tex_ref_set_format``
     -
   * - ``cuTexRefSetMaxAnisotropy``
     - ``tex_ref_set_max_anisotropy``
     -
   * - ``cuTexRefSetMipmapFilterMode``
     - ``tex_ref_set_mipmap_filter_mode``
     -
   * - ``cuTexRefSetMipmapLevelBias``
     - ``tex_ref_set_mipmap_level_bias``
     -
   * - ``cuTexRefSetMipmapLevelClamp``
     - ``tex_ref_set_mipmap_level_clamp``
     -
   * - ``cuTexRefSetMipmappedArray``
     - ``tex_ref_set_mipmapped_array``
     -

Classes
-------

The legacy module exposes several aliases for the same class (``X``, ``X_st``, ``X_v1``). Only one legacy name per class is shown. Handle types such as ``CUcontext`` and ``CUstream`` have no class in the new module (see above). Each class is followed by its renamed members. Members that are not listed keep their name apart from the general rename to ``snake_case``.

.. rubric:: ``CUaccessPolicyWindow_v1`` -> ``AccessPolicyWindow_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``hitProp``
     - ``hit_prop``
   * - ``hitRatio``
     - ``hit_ratio``
   * - ``missProp``
     - ``miss_prop``

.. rubric:: ``CUarrayMapInfo_v1`` -> ``ArrayMapInfo_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``deviceBitMask``
     - ``device_bit_mask``
   * - ``flags``
     - ``flags_``
   * - ``memHandle``
     - ``mem_handle``
   * - ``memHandleType``
     - ``mem_handle_type``
   * - ``memOperationType``
     - ``mem_operation_type``
   * - ``resourceType``
     - ``resource_type``
   * - ``subresourceType``
     - ``subresource_type``

.. rubric:: ``CUasyncNotificationInfo`` -> ``AsyncNotificationInfo``

.. rubric:: ``CUcheckpointCheckpointArgs`` -> ``CheckpointCheckpointArgs``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``customStorageInfo_out``
     - ``custom_storage_info_out``

.. rubric:: ``CUcheckpointGpuPair`` -> ``CheckpointGpuPair``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``newUuid``
     - ``new_uuid``
   * - ``oldUuid``
     - ``old_uuid``

.. rubric:: ``CUcheckpointLockArgs`` -> ``CheckpointLockArgs``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``timeoutMs``
     - ``timeout_ms``

.. rubric:: ``CUcheckpointRestoreArgs`` -> ``CheckpointRestoreArgs``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``customStorageInfo_out``
     - ``custom_storage_info_out``
   * - ``gpuPairs``
     - ``gpu_pairs``
   * - ``gpuPairsCount``
     - ``gpu_pairs_count``

.. rubric:: ``CUcheckpointUnlockArgs`` -> ``CheckpointUnlockArgs``

.. rubric:: ``CUcliqueInfo`` -> ``CliqueInfo``

.. rubric:: ``CUctxCigParam`` -> ``CtxCigParam``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``sharedData``
     - ``shared_data``
   * - ``sharedDataType``
     - ``shared_data_type``

.. rubric:: ``CUctxCreateParams`` -> ``CtxCreateParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``cigParams``
     - ``cig_params``
   * - ``execAffinityParams``
     - ``exec_affinity_params``
   * - ``numExecAffinityParams``
     - ``num_exec_affinity_params``

.. rubric:: ``CUDA_ARRAY3D_DESCRIPTOR_v2`` -> ``Array3dDescriptor_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``Depth``
     - ``depth``
   * - ``Flags``
     - ``flags_``
   * - ``Format``
     - ``format``
   * - ``Height``
     - ``height``
   * - ``NumChannels``
     - ``num_channels``
   * - ``Width``
     - ``width``

.. rubric:: ``CUDA_ARRAY_DESCRIPTOR_v2`` -> ``ArrayDescriptor_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``Format``
     - ``format``
   * - ``Height``
     - ``height``
   * - ``NumChannels``
     - ``num_channels``
   * - ``Width``
     - ``width``

.. rubric:: ``CUDA_ARRAY_MEMORY_REQUIREMENTS_v1`` -> ``ArrayMemoryRequirements_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``size``
     - ``size_``

.. rubric:: ``CUDA_ARRAY_SPARSE_PROPERTIES_v1`` -> ``ArraySparseProperties_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``miptailFirstLevel``
     - ``miptail_first_level``
   * - ``miptailSize``
     - ``miptail_size``
   * - ``tileExtent``
     - ``tile_extent``

.. rubric:: ``CUDA_BATCH_MEM_OP_NODE_PARAMS_v1`` -> ``BatchMemOpNodeParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``paramArray``
     - ``param_array``

.. rubric:: ``CUDA_BATCH_MEM_OP_NODE_PARAMS_v2`` -> ``BatchMemOpNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``paramArray``
     - ``param_array``

.. rubric:: ``CUDA_CHILD_GRAPH_NODE_PARAMS`` -> ``ChildGraphNodeParams``

.. rubric:: ``CUDA_CONDITIONAL_NODE_PARAMS`` -> ``ConditionalNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``phGraph_out``
     - ``ph_graph_out``
   * - ``size``
     - ``size_``

.. rubric:: ``CUDA_EVENT_RECORD_NODE_PARAMS`` -> ``EventRecordNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``gCtx``
     - ``g_ctx``

.. rubric:: ``CUDA_EVENT_WAIT_NODE_PARAMS`` -> ``EventWaitNodeParams``

.. rubric:: ``CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1`` -> ``ExtSemSignalNodeParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2`` -> ``ExtSemSignalNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``gCtx``
     - ``g_ctx``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1`` -> ``ExtSemWaitNodeParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2`` -> ``ExtSemWaitNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``gCtx``
     - ``g_ctx``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``CUDA_EXTERNAL_MEMORY_BUFFER_DESC_v1`` -> ``ExternalMemoryBufferDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``size``
     - ``size_``

.. rubric:: ``CUDA_EXTERNAL_MEMORY_HANDLE_DESC_v1`` -> ``ExternalMemoryHandleDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``size``
     - ``size_``

.. rubric:: ``CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC_v1`` -> ``ExternalMemoryMipmappedArrayDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``arrayDesc``
     - ``array_desc``
   * - ``numLevels``
     - ``num_levels``

.. rubric:: ``CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_v1`` -> ``ExternalSemaphoreHandleDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_v1`` -> ``ExternalSemaphoreSignalParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_v1`` -> ``ExternalSemaphoreWaitParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1`` -> ``FabricCpyBatchNodeParamsV1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``gCtx``
     - ``g_ctx``
   * - ``numOps``
     - ``num_ops``
   * - ``opList``
     - ``op_list``

.. rubric:: ``CUDA_GRAPH_INSTANTIATE_PARAMS`` -> ``GraphInstantiateParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``hErrNode_out``
     - ``h_err_node_out``
   * - ``hUploadStream``
     - ``h_upload_stream``

.. rubric:: ``CUDA_HOST_NODE_PARAMS_v1`` -> ``HostNodeParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``userData``
     - ``user_data``

.. rubric:: ``CUDA_HOST_NODE_PARAMS_v2`` -> ``HostNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``gCtx``
     - ``g_ctx``
   * - ``syncMode``
     - ``sync_mode``
   * - ``userData``
     - ``user_data``

.. rubric:: ``CUDA_KERNEL_NODE_PARAMS`` -> ``KernelNodeParams_v3``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``blockDimX``
     - ``block_dim_x``
   * - ``blockDimY``
     - ``block_dim_y``
   * - ``blockDimZ``
     - ``block_dim_z``
   * - ``gridDimX``
     - ``grid_dim_x``
   * - ``gridDimY``
     - ``grid_dim_y``
   * - ``gridDimZ``
     - ``grid_dim_z``
   * - ``kernelParams``
     - ``kernel_params``
   * - ``sharedMemBytes``
     - ``shared_mem_bytes``

.. rubric:: ``CUDA_KERNEL_NODE_PARAMS_v2`` -> ``KernelNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``blockDimX``
     - ``block_dim_x``
   * - ``blockDimY``
     - ``block_dim_y``
   * - ``blockDimZ``
     - ``block_dim_z``
   * - ``gridDimX``
     - ``grid_dim_x``
   * - ``gridDimY``
     - ``grid_dim_y``
   * - ``gridDimZ``
     - ``grid_dim_z``
   * - ``kernelParams``
     - ``kernel_params``
   * - ``sharedMemBytes``
     - ``shared_mem_bytes``

.. rubric:: ``CUDA_MEM_ALLOC_NODE_PARAMS_v1`` -> ``MemAllocNodeParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessDescCount``
     - ``access_desc_count``
   * - ``accessDescs``
     - ``access_descs``
   * - ``poolProps``
     - ``pool_props``

.. rubric:: ``CUDA_MEM_ALLOC_NODE_PARAMS_v2`` -> ``MemAllocNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessDescCount``
     - ``access_desc_count``
   * - ``accessDescs``
     - ``access_descs``
   * - ``poolProps``
     - ``pool_props``

.. rubric:: ``CUDA_MEM_FREE_NODE_PARAMS`` -> ``MemFreeNodeParams``

.. rubric:: ``CUDA_MEMCPY2D_v2`` -> ``MemCpy2d_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``Height``
     - ``height``
   * - ``WidthInBytes``
     - ``width_in_bytes``
   * - ``dstArray``
     - ``dst_array``
   * - ``dstDevice``
     - ``dst_device``
   * - ``dstHost``
     - ``dst_host``
   * - ``dstMemoryType``
     - ``dst_memory_type``
   * - ``dstPitch``
     - ``dst_pitch``
   * - ``dstXInBytes``
     - ``dst_x_in_bytes``
   * - ``dstY``
     - ``dst_y``
   * - ``srcArray``
     - ``src_array``
   * - ``srcDevice``
     - ``src_device``
   * - ``srcHost``
     - ``src_host``
   * - ``srcMemoryType``
     - ``src_memory_type``
   * - ``srcPitch``
     - ``src_pitch``
   * - ``srcXInBytes``
     - ``src_x_in_bytes``
   * - ``srcY``
     - ``src_y``

.. rubric:: ``CUDA_MEMCPY3D_BATCH_OP_v1`` -> ``MemCpy3dBatchOp_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``srcAccessOrder``
     - ``src_access_order``

.. rubric:: ``CUDA_MEMCPY3D_PEER_v1`` -> ``MemCpy3dPeer_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``Depth``
     - ``depth``
   * - ``Height``
     - ``height``
   * - ``WidthInBytes``
     - ``width_in_bytes``
   * - ``dstArray``
     - ``dst_array``
   * - ``dstContext``
     - ``dst_context``
   * - ``dstDevice``
     - ``dst_device``
   * - ``dstHeight``
     - ``dst_height``
   * - ``dstHost``
     - ``dst_host``
   * - ``dstLOD``
     - ``dst_lod``
   * - ``dstMemoryType``
     - ``dst_memory_type``
   * - ``dstPitch``
     - ``dst_pitch``
   * - ``dstXInBytes``
     - ``dst_x_in_bytes``
   * - ``dstY``
     - ``dst_y``
   * - ``dstZ``
     - ``dst_z``
   * - ``srcArray``
     - ``src_array``
   * - ``srcContext``
     - ``src_context``
   * - ``srcDevice``
     - ``src_device``
   * - ``srcHeight``
     - ``src_height``
   * - ``srcHost``
     - ``src_host``
   * - ``srcLOD``
     - ``src_lod``
   * - ``srcMemoryType``
     - ``src_memory_type``
   * - ``srcPitch``
     - ``src_pitch``
   * - ``srcXInBytes``
     - ``src_x_in_bytes``
   * - ``srcY``
     - ``src_y``
   * - ``srcZ``
     - ``src_z``

.. rubric:: ``CUDA_MEMCPY3D_v2`` -> ``MemCpy3d_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``Depth``
     - ``depth``
   * - ``Height``
     - ``height``
   * - ``WidthInBytes``
     - ``width_in_bytes``
   * - ``dstArray``
     - ``dst_array``
   * - ``dstDevice``
     - ``dst_device``
   * - ``dstHeight``
     - ``dst_height``
   * - ``dstHost``
     - ``dst_host``
   * - ``dstLOD``
     - ``dst_lod``
   * - ``dstMemoryType``
     - ``dst_memory_type``
   * - ``dstPitch``
     - ``dst_pitch``
   * - ``dstXInBytes``
     - ``dst_x_in_bytes``
   * - ``dstY``
     - ``dst_y``
   * - ``dstZ``
     - ``dst_z``
   * - ``srcArray``
     - ``src_array``
   * - ``srcDevice``
     - ``src_device``
   * - ``srcHeight``
     - ``src_height``
   * - ``srcHost``
     - ``src_host``
   * - ``srcLOD``
     - ``src_lod``
   * - ``srcMemoryType``
     - ``src_memory_type``
   * - ``srcPitch``
     - ``src_pitch``
   * - ``srcXInBytes``
     - ``src_x_in_bytes``
   * - ``srcY``
     - ``src_y``
   * - ``srcZ``
     - ``src_z``

.. rubric:: ``CUDA_MEMCPY_BATCH_NODE_PARAMS_V1`` -> ``MemcpyBatchNodeParamsV1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``attrsIdxs``
     - ``attrs_idxs``
   * - ``gCtx``
     - ``g_ctx``
   * - ``numAttrs``
     - ``num_attrs``

.. rubric:: ``CUDA_MEMCPY_NODE_PARAMS`` -> ``MemCpyNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``copyCtx``
     - ``copy_ctx``
   * - ``copyParams``
     - ``copy_params``
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUDA_MEMSET_NODE_PARAMS_v1`` -> ``MemSetNodeParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``elementSize``
     - ``element_size``

.. rubric:: ``CUDA_MEMSET_NODE_PARAMS_v2`` -> ``MemSetNodeParams_v2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``elementSize``
     - ``element_size``

.. rubric:: ``CUDA_POINTER_ATTRIBUTE_P2P_TOKENS_v1`` -> ``PointerAttributeP2PTokens_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``p2pToken``
     - ``p2p_token``
   * - ``vaSpaceToken``
     - ``va_space_token``

.. rubric:: ``CUDA_RESOURCE_DESC_v1`` -> ``ResourceDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``resType``
     - ``res_type``

.. rubric:: ``CUDA_RESOURCE_VIEW_DESC_v1`` -> ``ResourceViewDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``firstLayer``
     - ``first_layer``
   * - ``firstMipmapLevel``
     - ``first_mipmap_level``
   * - ``lastLayer``
     - ``last_layer``
   * - ``lastMipmapLevel``
     - ``last_mipmap_level``

.. rubric:: ``CUDA_TEXTURE_DESC_v1`` -> ``TextureDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``addressMode``
     - ``address_mode``
   * - ``borderColor``
     - ``border_color``
   * - ``filterMode``
     - ``filter_mode``
   * - ``flags``
     - ``flags_``
   * - ``maxAnisotropy``
     - ``max_anisotropy``
   * - ``maxMipmapLevelClamp``
     - ``max_mipmap_level_clamp``
   * - ``minMipmapLevelClamp``
     - ``min_mipmap_level_clamp``
   * - ``mipmapFilterMode``
     - ``mipmap_filter_mode``
   * - ``mipmapLevelBias``
     - ``mipmap_level_bias``

.. rubric:: ``CUdevResource_v1`` -> ``DevResource_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``nextResource``
     - ``next_resource``
   * - ``wqConfig``
     - ``wq_config``

.. rubric:: ``CUdevSmResource`` -> ``DevSmResource``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``localityDomainId``
     - ``locality_domain_id``
   * - ``minSmPartitionSize``
     - ``min_sm_partition_size``
   * - ``smCoscheduledAlignment``
     - ``sm_coscheduled_alignment``
   * - ``smCount``
     - ``sm_count``

.. rubric:: ``CUdevWorkqueueConfigResource`` -> ``DevWorkqueueConfigResource``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``device``
     - ``device_``
   * - ``sharingScope``
     - ``sharing_scope``
   * - ``wqConcurrencyLimit``
     - ``wq_concurrency_limit``

.. rubric:: ``CUdevWorkqueueResource`` -> ``DevWorkqueueResource``

.. rubric:: ``CUexecAffinityParam_v1`` -> ``ExecAffinityParam_v1``

.. rubric:: ``CUexecAffinitySmCount_v1`` -> ``ExecAffinitySmCount_v1``

.. rubric:: ``CUextent3D_v1`` -> ``Extent3d_v1``

.. rubric:: ``CUgraphEdgeData`` -> ``GraphEdgeData``

.. rubric:: ``CUgraphExecUpdateResultInfo_v1`` -> ``GraphExecUpdateResultInfo_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``errorFromNode``
     - ``error_from_node``
   * - ``errorNode``
     - ``error_node``

.. rubric:: ``CUgraphNodeParams`` -> ``GraphNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``asBytes``
     - ``as_bytes``
   * - ``eventRecord``
     - ``event_record``
   * - ``eventWait``
     - ``event_wait``
   * - ``extSemSignal``
     - ``ext_sem_signal``
   * - ``extSemWait``
     - ``ext_sem_wait``
   * - ``memOp``
     - ``mem_op``

.. rubric:: ``CUipcEventHandle_v1`` -> ``IpcEventHandle_v1``

.. rubric:: ``CUipcMemHandle_v1`` -> ``IpcMemHandle_v1``

.. rubric:: ``CUlaunchAttribute`` -> ``LaunchAttribute``

.. rubric:: ``CUlaunchAttributeValue`` -> ``LaunchAttributeValue``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessPolicyWindow``
     - ``access_policy_window``
   * - ``clusterDim``
     - ``cluster_dim``
   * - ``clusterSchedulingPolicyPreference``
     - ``cluster_scheduling_policy_preference``
   * - ``deviceUpdatableKernelNode``
     - ``device_updatable_kernel_node``
   * - ``launchCompletionEvent``
     - ``launch_completion_event``
   * - ``memSyncDomain``
     - ``mem_sync_domain``
   * - ``memSyncDomainMap``
     - ``mem_sync_domain_map``
   * - ``nvlinkUtilCentricScheduling``
     - ``nvlink_util_centric_scheduling``
   * - ``portableClusterSizeMode``
     - ``portable_cluster_size_mode``
   * - ``preferredClusterDim``
     - ``preferred_cluster_dim``
   * - ``programmaticEvent``
     - ``programmatic_event``
   * - ``programmaticStreamSerializationAllowed``
     - ``programmatic_stream_serialization_allowed``
   * - ``sharedMemCarveout``
     - ``shared_mem_carveout``
   * - ``sharedMemoryMode``
     - ``shared_memory_mode``
   * - ``syncPolicy``
     - ``sync_policy``

.. rubric:: ``CUlaunchConfig`` -> ``LaunchConfig``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``blockDimX``
     - ``block_dim_x``
   * - ``blockDimY``
     - ``block_dim_y``
   * - ``blockDimZ``
     - ``block_dim_z``
   * - ``gridDimX``
     - ``grid_dim_x``
   * - ``gridDimY``
     - ``grid_dim_y``
   * - ``gridDimZ``
     - ``grid_dim_z``
   * - ``hStream``
     - ``h_stream``
   * - ``numAttrs``
     - ``num_attrs``
   * - ``sharedMemBytes``
     - ``shared_mem_bytes``

.. rubric:: ``CUlaunchMemSyncDomainMap`` -> ``LaunchMemSyncDomainMap``

.. rubric:: ``CUlibraryHostUniversalFunctionAndDataTable`` -> ``LibraryHostUniversalFunctionAndDataTable``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dataTable``
     - ``data_table``
   * - ``dataWindowSize``
     - ``data_window_size``
   * - ``functionTable``
     - ``function_table``
   * - ``functionWindowSize``
     - ``function_window_size``

.. rubric:: ``CUlogicalEndpointFabricHandle`` -> ``LogicalEndpointFabricHandle``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``data``
     - ``data_``

.. rubric:: ``CUlogicalEndpointProp`` -> ``LogicalEndpointProp``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``ipcHandleTypes``
     - ``ipc_handle_types``
   * - ``size``
     - ``size_``

.. rubric:: ``CUmemAccessDesc_v1`` -> ``MemAccessDesc_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUmemAllocationProp_v1`` -> ``MemAllocationProp_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``allocFlags``
     - ``alloc_flags``
   * - ``requestedHandleTypes``
     - ``requested_handle_types``
   * - ``win32HandleMetaData``
     - ``win32handle_meta_data``

.. rubric:: ``CUmemcpy3DOperand_v1`` -> ``MemCpy3dOperand_v1``

.. rubric:: ``CUmemcpyAttributes_v1`` -> ``MemCpyAttributes_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dstLocHint``
     - ``dst_loc_hint``
   * - ``flags``
     - ``flags_``
   * - ``srcAccessOrder``
     - ``src_access_order``
   * - ``srcLocHint``
     - ``src_loc_hint``

.. rubric:: ``CUmemDecompressParams`` -> ``MemDecompressParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dstActBytes``
     - ``dst_act_bytes``
   * - ``dstNumBytes``
     - ``dst_num_bytes``
   * - ``srcNumBytes``
     - ``src_num_bytes``

.. rubric:: ``CUmemFabricHandle_v1`` -> ``MemFabricHandle_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``data``
     - ``data_``

.. rubric:: ``CUmemLocation_v1`` -> ``MemLocation_v1``

.. rubric:: ``CUmemPoolProps_v1`` -> ``MemPoolProps_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``allocType``
     - ``alloc_type``
   * - ``gpuDirectRDMACapable``
     - ``gpu_direct_rdma_capable``
   * - ``handleTypes``
     - ``handle_types``
   * - ``maxSize``
     - ``max_size``
   * - ``win32SecurityAttributes``
     - ``win32security_attributes``

.. rubric:: ``CUmemPoolPtrExportData_v1`` -> ``MemPoolPtrExportData_v1``

.. rubric:: ``CUmulticastObjectProp_v1`` -> ``MulticastObjectProp_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``handleTypes``
     - ``handle_types``
   * - ``numDevices``
     - ``num_devices``
   * - ``size``
     - ``size_``

.. rubric:: ``CUoffset3D_v1`` -> ``Offset3d_v1``

.. rubric:: ``CUstreamBatchMemOpParams_v1`` -> ``StreamBatchMemOpParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``atomicReduction``
     - ``atomic_reduction``
   * - ``flushRemoteWrites``
     - ``flush_remote_writes``
   * - ``memoryBarrier``
     - ``memory_barrier``
   * - ``waitValue``
     - ``wait_value``
   * - ``writeValue``
     - ``write_value``

.. rubric:: ``CUstreamCigCaptureParams`` -> ``StreamCigCaptureParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``streamCigParams``
     - ``stream_cig_params``

.. rubric:: ``CUstreamCigParam`` -> ``StreamCigParam``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``streamSharedData``
     - ``stream_shared_data``
   * - ``streamSharedDataType``
     - ``stream_shared_data_type``

.. rubric:: ``CUstreamMemOpAtomicReductionParams_st`` -> ``StreamMemOpAtomicReductionParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dataType``
     - ``data_type``
   * - ``flags``
     - ``flags_``
   * - ``reductionOp``
     - ``reduction_op``

.. rubric:: ``CUstreamMemOpFlushRemoteWritesParams_st`` -> ``StreamMemOpFlushRemoteWritesParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUstreamMemOpMemoryBarrierParams_st`` -> ``StreamMemOpMemoryBarrierParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUstreamMemOpWaitValueParams_st`` -> ``StreamMemOpWaitValueParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUstreamMemOpWriteValueParams_st`` -> ``StreamMemOpWriteValueParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``CUtensorMap`` -> ``TensorMap``

.. rubric:: ``CUuuid`` -> ``Uuid``

.. rubric:: ``CUdevprop_v1`` -> ``DevProp_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``SIMDWidth``
     - ``simd_width``

.. rubric:: ``CUDA_LAUNCH_PARAMS_v1`` -> ``LaunchParams_v1``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``blockDimX``
     - ``block_dim_x``
   * - ``blockDimY``
     - ``block_dim_y``
   * - ``blockDimZ``
     - ``block_dim_z``
   * - ``gridDimX``
     - ``grid_dim_x``
   * - ``gridDimY``
     - ``grid_dim_y``
   * - ``gridDimZ``
     - ``grid_dim_z``
   * - ``hStream``
     - ``h_stream``
   * - ``kernelParams``
     - ``kernel_params``
   * - ``sharedMemBytes``
     - ``shared_mem_bytes``

Enumerations
------------

Enumeration members lose the common C prefix shown in the *Prefix removed* column. For example ``CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK`` becomes ``DeviceAttribute.MAX_THREADS_PER_BLOCK``. The old full C names are not kept as aliases. Members that changed in any other way are listed under the enumeration.

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - Legacy
     - New
     - Prefix removed
   * - ``cl_context_flags``
     - ``ContextFlags``
     - ``NVCL_CTX_SCHED_``
   * - ``CUaccessProperty``
     - ``AccessProperty``
     - ``CU_ACCESS_PROPERTY_``
   * - ``CUaddress_mode``
     - ``AddressMode``
     - ``CU_TR_ADDRESS_MODE_``
   * - ``CUarray_cubemap_face``
     - ``ArrayCubemapFace``
     - ``CU_CUBEMAP_FACE_``
   * - ``CUarray_format``
     - ``ArrayFormat``
     - ``CU_AD_FORMAT_``
   * - ``CUarraySparseSubresourceType``
     - ``ArraySparseSubresourceType``
     - ``CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_``
   * - ``CUasyncNotificationType``
     - ``AsyncNotificationType``
     - ``CU_ASYNC_NOTIFICATION_TYPE_``
   * - ``CUatomicOperation``
     - ``AtomicOperation``
     - ``CU_ATOMIC_OPERATION_``
   * - ``CUatomicOperationCapability``
     - ``AtomicOperationCapability``
     - ``CU_ATOMIC_CAPABILITY_``
   * - ``CUcigDataType``
     - ``CigDataType``
     - ``CIG_DATA_TYPE_``
   * - ``CUcliqueType``
     - ``CliqueType``
     - ``CU_CLIQUE_TYPE_``
   * - ``CUclusterSchedulingPolicy``
     - ``ClusterSchedulingPolicy``
     - ``CU_CLUSTER_SCHEDULING_POLICY_``
   * - ``CUcomputemode``
     - ``ComputeMode``
     - ``CU_COMPUTEMODE_``
   * - ``CUCoredumpGenerationFlags``
     - ``CoredumpGenerationFlags``
     - ``CU_COREDUMP_``
   * - ``CUcoredumpSettings``
     - ``CoredumpSettings``
     - ``CU_COREDUMP_``
   * - ``CUctx_flags``
     - ``CtxFlags``
     - ``CU_CTX_``
   * - ``CUDA_POINTER_ATTRIBUTE_ACCESS_FLAGS``
     - ``PointerAttributeAccessFlags``
     - ``CU_POINTER_ATTRIBUTE_ACCESS_FLAG_``
   * - ``CUdevice_attribute``
     - ``DeviceAttribute``
     - ``CU_DEVICE_ATTRIBUTE_``
   * - ``CUdevice_P2PAttribute``
     - ``DeviceP2PAttribute``
     - ``CU_DEVICE_P2P_ATTRIBUTE_``
   * - ``CUdeviceNumaConfig``
     - ``DeviceNumaConfig``
     - ``CU_DEVICE_NUMA_CONFIG_``
   * - ``CUdevResourceType``
     - ``DevResourceType``
     - ``CU_DEV_RESOURCE_TYPE_``
   * - ``CUdevSmResourceGroup_flags``
     - ``DevSmResourceGroupFlags``
     - ``CU_DEV_SM_RESOURCE_GROUP_``
   * - ``CUdevSmResourceSplitByCount_flags``
     - ``DevSmResourceSplitByCountFlags``
     - ``CU_DEV_SM_RESOURCE_SPLIT_``
   * - ``CUdevWorkqueueConfigScope``
     - ``DevWorkqueueConfigScope``
     - ``CU_WORKQUEUE_SCOPE_``
   * - ``CUdriverProcAddress_flags``
     - ``DriverProcAddressFlags``
     - ``CU_GET_PROC_ADDRESS_``
   * - ``CUdriverProcAddressQueryResult``
     - ``DriverProcAddressQueryResult``
     - ``CU_GET_PROC_ADDRESS_``
   * - ``CUeglColorFormat``
     - ``EglColorFormat``
     - ``CU_EGL_COLOR_FORMAT_``
   * - ``CUeglFrameType``
     - ``EglFrameType``
     - ``CU_EGL_FRAME_TYPE_``
   * - ``CUeglResourceLocationFlags``
     - ``EglResourceLocationFlags``
     - ``CU_EGL_RESOURCE_LOCATION_``
   * - ``CUevent_flags``
     - ``EventFlags``
     - ``CU_EVENT_``
   * - ``CUevent_record_flags``
     - ``EventRecordFlags``
     - ``CU_EVENT_RECORD_``
   * - ``CUevent_sched_flags``
     - ``EventSchedFlags``
     - ``CU_EVENT_SCHED_``
   * - ``CUevent_wait_flags``
     - ``EventWaitFlags``
     - ``CU_EVENT_WAIT_``
   * - ``CUexecAffinityType``
     - ``ExecAffinityType``
     - ``CU_EXEC_AFFINITY_TYPE_``
   * - ``CUexternalMemoryHandleType``
     - ``ExternalMemoryHandleType``
     - ``CU_EXTERNAL_MEMORY_HANDLE_TYPE_``
   * - ``CUexternalSemaphoreHandleType``
     - ``ExternalSemaphoreHandleType``
     - ``CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_``
   * - ``CUfilter_mode``
     - ``FilterMode``
     - ``CU_TR_FILTER_MODE_``
   * - ``CUflushGPUDirectRDMAWritesOptions``
     - ``FlushGPUDirectRDMAWritesOptions``
     - ``CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_``
   * - ``CUflushGPUDirectRDMAWritesScope``
     - ``FlushGPUDirectRDMAWritesScope``
     - ``CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_``
   * - ``CUflushGPUDirectRDMAWritesTarget``
     - ``FlushGPUDirectRDMAWritesTarget``
     - ``CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_``
   * - ``CUfunc_cache``
     - ``FuncCache``
     - ``CU_FUNC_CACHE_PREFER_``
   * - ``CUfunction_attribute``
     - ``FunctionAttribute``
     - ``CU_FUNC_ATTRIBUTE_``
   * - ``CUfunctionLoadingState``
     - ``FunctionLoadingState``
     - ``CU_FUNCTION_LOADING_STATE_``
   * - ``CUGLmap_flags``
     - ``GLMapFlags``
     - ``CU_GL_MAP_RESOURCE_FLAGS_``
   * - ``CUGPUDirectRDMAWritesOrdering``
     - ``GPUDirectRDMAWritesOrdering``
     - ``CU_GPU_DIRECT_RDMA_WRITES_ORDERING_``
   * - ``CUgraphChildGraphNodeOwnership``
     - ``GraphChildGraphNodeOwnership``
     - ``CU_GRAPH_CHILD_GRAPH_OWNERSHIP_``
   * - ``CUgraphConditionalNodeType``
     - ``GraphConditionalNodeType``
     - ``CU_GRAPH_COND_TYPE_``
   * - ``CUgraphDebugDot_flags``
     - ``GraphDebugDotFlags``
     - ``CU_GRAPH_DEBUG_DOT_FLAGS_``
   * - ``CUgraphDependencyType``
     - ``GraphDependencyType``
     - ``CU_GRAPH_DEPENDENCY_TYPE_``
   * - ``CUgraphExecUpdateResult``
     - ``GraphExecUpdateResult``
     - ``CU_GRAPH_EXEC_UPDATE_``
   * - ``CUgraphicsMapResourceFlags``
     - ``GraphicsMapResourceFlags``
     - ``CU_GRAPHICS_MAP_RESOURCE_FLAGS_``
   * - ``CUgraphicsRegisterFlags``
     - ``GraphicsRegisterFlags``
     - ``CU_GRAPHICS_REGISTER_FLAGS_``
   * - ``CUgraphInstantiate_flags``
     - ``GraphInstantiateFlags``
     - ``CUDA_GRAPH_INSTANTIATE_FLAG_``
   * - ``CUgraphInstantiateResult``
     - ``GraphInstantiateResult``
     - ``CUDA_GRAPH_INSTANTIATE_``
   * - ``CUgraphMem_attribute``
     - ``GraphMemAttribute``
     - ``CU_GRAPH_MEM_ATTR_``
   * - ``CUgraphNodeType``
     - ``GraphNodeType``
     - ``CU_GRAPH_NODE_TYPE_``
   * - ``CUgraphRecaptureStatus``
     - ``GraphRecaptureStatus``
     - ``CU_GRAPH_RECAPTURE_``
   * - ``CUgreenCtxCreate_flags``
     - ``GreenCtxCreateFlags``
     - ``CU_GREEN_CTX_``
   * - ``CUhostTaskSyncMode``
     - ``HostTaskSyncMode``
     - ``CU_HOST_TASK_``
   * - ``CUipcMem_flags``
     - ``IpcMemFlags``
     - ``CU_``
   * - ``CUjit_cacheMode``
     - ``JitCacheMode``
     - ``CU_JIT_CACHE_OPTION_``
   * - ``CUjit_fallback``
     - ``JitFallback``
     - ``CU_PREFER_``
   * - ``CUjit_option``
     - ``JitOption``
     - ``CU_JIT_``
   * - ``CUjit_target``
     - ``JitTarget``
     - ``CU_``
   * - ``CUjitInputType``
     - ``JitInputType``
     - ``CU_JIT_``
   * - ``CUlaunchAttributeID``
     - ``LaunchAttributeID``
     - ``CU_LAUNCH_ATTRIBUTE_``
   * - ``CUlaunchAttributePortableClusterMode``
     - ``LaunchAttributePortableClusterMode``
     - ``CU_LAUNCH_PORTABLE_CLUSTER_MODE_``
   * - ``CUlaunchMemSyncDomain``
     - ``LaunchMemSyncDomain``
     - ``CU_LAUNCH_MEM_SYNC_DOMAIN_``
   * - ``CUlibraryOption``
     - ``LibraryOption``
     - ``CU_LIBRARY_``
   * - ``CUlimit``
     - ``Limit``
     - ``CU_LIMIT_``
   * - ``CUlogicalEndpointFlag``
     - ``LogicalEndpointFlag``
     - ``CU_LOGICAL_ENDPOINT_FLAG_``
   * - ``CUlogicalEndpointIpcHandleType``
     - ``LogicalEndpointIpcHandleType``
     - ``CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_``
   * - ``CUlogicalEndpointType``
     - ``LogicalEndpointType``
     - ``CU_LOGICAL_ENDPOINT_TYPE_``
   * - ``CUlogLevel``
     - ``LogLevel``
     - ``CU_LOG_LEVEL_``
   * - ``CUmem_advise``
     - ``MemAdvise``
     - ``CU_MEM_ADVISE_``
   * - ``CUmem_range_attribute``
     - ``MemRangeAttribute``
     - ``CU_MEM_RANGE_ATTRIBUTE_``
   * - ``CUmemAccess_flags``
     - ``MemAccessFlags``
     - ``CU_MEM_ACCESS_FLAGS_PROT_``
   * - ``CUmemAllocationCompType``
     - ``MemAllocationCompType``
     - ``CU_MEM_ALLOCATION_COMP_``
   * - ``CUmemAllocationGranularity_flags``
     - ``MemAllocationGranularityFlags``
     - ``CU_MEM_ALLOC_GRANULARITY_``
   * - ``CUmemAllocationHandleType``
     - ``MemAllocationHandleType``
     - ``CU_MEM_HANDLE_TYPE_``
   * - ``CUmemAllocationType``
     - ``MemAllocationType``
     - ``CU_MEM_ALLOCATION_TYPE_``
   * - ``CUmemAttach_flags``
     - ``MemAttachFlags``
     - ``CU_MEM_ATTACH_``
   * - ``CUmemcpy3DOperandType``
     - ``MemCpy3dOperandType``
     - ``CU_MEMCPY_OPERAND_TYPE_``
   * - ``CUmemcpyFlags``
     - ``MemCpyFlags``
     - ``CU_MEMCPY_FLAG_``
   * - ``CUmemcpySrcAccessOrder``
     - ``MemCpySrcAccessOrder``
     - ``CU_MEMCPY_SRC_ACCESS_ORDER_``
   * - ``CUmemDecompressAlgorithm``
     - ``MemDecompressAlgorithm``
     - ``CU_MEM_DECOMPRESS_``
   * - ``CUmemHandleType``
     - ``MemHandleType``
     - ``CU_MEM_HANDLE_TYPE_``
   * - ``CUmemLocationType``
     - ``MemLocationType``
     - ``CU_MEM_LOCATION_TYPE_``
   * - ``CUmemOperationType``
     - ``MemOperationType``
     - ``CU_MEM_OPERATION_TYPE_``
   * - ``CUmemorytype``
     - ``MemoryType``
     - ``CU_MEMORYTYPE_``
   * - ``CUmemPool_attribute``
     - ``MemPoolAttribute``
     - ``CU_MEMPOOL_ATTR_``
   * - ``CUmemRangeFlags``
     - ``MemRangeFlags``
     - ``CU_``
   * - ``CUmemRangeHandleType``
     - ``MemRangeHandleType``
     - ``CU_MEM_RANGE_HANDLE_TYPE_``
   * - ``CUmoduleLoadingMode``
     - ``ModuleLoadingMode``
     - ``CU_MODULE_``
   * - ``CUmulticastGranularity_flags``
     - ``MulticastGranularityFlags``
     - ``CU_MULTICAST_GRANULARITY_``
   * - ``CUoccupancy_flags``
     - ``OccupancyFlags``
     - ``CU_OCCUPANCY_``
   * - ``CUoutput_mode``
     - ``OutputMode``
     - ``CU_OUT_``
   * - ``CUpointer_attribute``
     - ``PointerAttribute``
     - ``CU_POINTER_ATTRIBUTE_``
   * - ``CUprocessState``
     - ``ProcessState``
     - ``CU_PROCESS_STATE_``
   * - ``CUresourcetype``
     - ``ResourceType``
     - ``CU_RESOURCE_TYPE_``
   * - ``CUresourceViewFormat``
     - ``ResourceViewFormat``
     - ``CU_RES_VIEW_FORMAT_``
   * - ``CUresult``
     - ``Result``
     - ``CUDA_``
   * - ``CUshared_carveout``
     - ``SharedCarveout``
     - ``CU_SHAREDMEM_CARVEOUT_``
   * - ``CUsharedMemoryMode``
     - ``SharedMemoryMode``
     - ``CU_SHARED_MEMORY_MODE_``
   * - ``CUstream_flags``
     - ``StreamFlags``
     - ``CU_STREAM_``
   * - ``CUstreamAtomicReductionDataType``
     - ``StreamAtomicReductionDataType``
     - ``CU_``
   * - ``CUstreamAtomicReductionOpType``
     - ``StreamAtomicReductionOpType``
     - ``CU_STREAM_ATOMIC_REDUCTION_OP_``
   * - ``CUstreamBatchMemOpType``
     - ``StreamBatchMemOpType``
     - ``CU_STREAM_MEM_OP_``
   * - ``CUstreamCaptureMode``
     - ``StreamCaptureMode``
     - ``CU_STREAM_CAPTURE_MODE_``
   * - ``CUstreamCaptureStatus``
     - ``StreamCaptureStatus``
     - ``CU_STREAM_CAPTURE_STATUS_``
   * - ``CUstreamCigDataType``
     - ``StreamCigDataType``
     - ``STREAM_CIG_DATA_TYPE_``
   * - ``CUstreamMemoryBarrier_flags``
     - ``StreamMemoryBarrierFlags``
     - ``CU_STREAM_MEMORY_BARRIER_TYPE_``
   * - ``CUstreamUpdateCaptureDependencies_flags``
     - ``StreamUpdateCaptureDependenciesFlags``
     - ``CU_STREAM_``
   * - ``CUstreamWaitValue_flags``
     - ``StreamWaitValueFlags``
     - ``CU_STREAM_WAIT_VALUE_``
   * - ``CUstreamWriteValue_flags``
     - ``StreamWriteValueFlags``
     - ``CU_STREAM_WRITE_VALUE_``
   * - ``CUsynchronizationPolicy``
     - ``SynchronizationPolicy``
     - ``CU_SYNC_POLICY_``
   * - ``CUtensorMapDataType``
     - ``TensorMapDataType``
     - ``CU_``
   * - ``CUtensorMapFloatOOBfill``
     - ``TensorMapFloatOOBFill``
     - ``CU_TENSOR_MAP_FLOAT_OOB_FILL_``
   * - ``CUtensorMapIm2ColWideMode``
     - ``TensorMapIm2ColWideMode``
     - ``CU_TENSOR_MAP_IM2COL_WIDE_MODE_``
   * - ``CUtensorMapInterleave``
     - ``TensorMapInterleave``
     - ``CU_``
   * - ``CUtensorMapL2promotion``
     - ``TensorMapL2Promotion``
     - ``CU_TENSOR_MAP_L2_PROMOTION_``
   * - ``CUtensorMapSwizzle``
     - ``TensorMapSwizzle``
     - ``CU_``
   * - ``CUuserObject_flags``
     - ``UserObjectFlags``
     - ``CU_``
   * - ``CUuserObjectRetain_flags``
     - ``UserObjectRetainFlags``
     - ``CU_``
   * - ``cl_event_flags``
     - ``NvclEventFlags``
     - ``NVCL_EVENT_SCHED_``
   * - ``CUsharedconfig``
     - ``SharedConfig``
     - ``CU_SHARED_MEM_CONFIG_``
   * - *(module constants ``CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_*``)*
     - ``CooperativeLaunchMultiDeviceFlags``
     - ``CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_``
   * - *(module constants ``CU_LAUNCH_PARAM_*``)*
     - ``LaunchParam``
     - ``CU_LAUNCH_PARAM_``, and the ``_AS_INT`` suffix
   * - *(module constant ``CU_PARAM_TR_DEFAULT``)*
     - ``ParamTexRef``
     - ``CU_PARAM_TR_``
   * - *(module constants ``CU_TRSA_*``)*
     - ``TexRefArrayFlags``
     - ``CU_TRSA_``
   * - *(module constants ``CU_TRSF_*``)*
     - ``TexRefFlags``
     - ``CU_TRSF_``

.. rubric:: ``CUgraphConditionalNodeType`` -> ``GraphConditionalNodeType``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy
     - New
   * - ``CU_GRAPH_COND_TYPE_IF``
     - ``IF_``

Runtime
=======

The ``cuda.bindings._v2.runtime`` module replaces ``cuda.bindings.runtime``. The general rules above apply. The deprecated runtime APIs (``cudaMemcpyToArray`` and so on) are also available and are listed in the *Functions* table below.

Arrays
------

See *Arrays and buffers* above. The option arrays of ``library_load_data`` and ``library_load_from_file``
(``jit_options``, ``jit_options_values``, ``library_options`` and ``library_option_values``) are sequences, so the
legacy ``numJitOptions`` and ``numLibraryOptions`` parameters are removed. The driver writes the outputs of the JIT
options into ``jit_options_values``. The wrapper passes it a converted copy, so the sequence that is passed in is not
modified, and the values after the call are returned: both functions return ``(library, jit_options_values)``, where
``jit_options_values`` is a list of integers, or ``None`` if no values were passed.

Struct members that hold pointers are plain ``int`` addresses of memory that the caller owns: ``KernelNodeParams.kernel_params`` and ``extra``, ``ExternalSemaphoreSignalNodeParams.ext_sem_array`` and ``params_array`` (and the corresponding wait and ``V2`` structs), ``MemAllocNodeParams.access_descs`` and ``HostNodeParams.user_data``. ``ConditionalNodeParams.ph_graph_out`` is the address of a CUDA-owned array that CUDA fills in when the node is added. Legacy accepted Python objects for some of these, such as a list of semaphores or a ``(values, types)`` tuple of kernel arguments. Struct members that are arrays of structs, such as ``EglFrame.plane_desc`` and ``EglFrame.frame.p_pitch``, are views that support ``len()`` and indexing. Assigning to one copies from another such view; a list of structs is not accepted.

Status codes
------------

Three groups of functions report an expected condition through their return value instead of raising:

- ``get_last_error`` and ``peek_at_last_error`` return the earlier error as an ``int`` (``0`` for success).
- ``stream_query`` and ``event_query`` raise ``NotReadyError`` while work is pending. ``stream_query_no_raise`` and ``event_query_no_raise`` return the status code as an ``int`` instead, which suits polling loops. These are the only functions with a ``_no_raise`` variant.
- ``graph_exec_update`` does not raise when the update fails because the graph violates the constraints of graph update. The returned ``GraphExecUpdateResultInfo`` says why.

Functions
---------

Parameters that only give the number of elements of an array are removed (see *Arrays* above). Renamed parameters are not listed. Only changes to parameters and return values beyond the general rules above are noted.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Legacy
     - New
     - Notes
   * - ``cudaArrayGetInfo``
     - ``array_get_info``
     -
   * - ``cudaArrayGetMemoryRequirements``
     - ``array_get_memory_requirements``
     -
   * - ``cudaArrayGetPlane``
     - ``array_get_plane``
     -
   * - ``cudaArrayGetSparseProperties``
     - ``array_get_sparse_properties``
     -
   * - ``cudaChooseDevice``
     - ``choose_device``
     -
   * - ``cudaCreateChannelDesc``
     - ``create_channel_desc``
     -
   * - ``cudaCreateSurfaceObject``
     - ``create_surface_object``
     -
   * - ``cudaCreateTextureObject``
     - ``create_texture_object``
     -
   * - ``cudaCtxResetPersistingL2Cache``
     - ``ctx_reset_persisting_l2cache``
     -
   * - ``cudaDestroyExternalMemory``
     - ``destroy_external_memory``
     -
   * - ``cudaDestroyExternalSemaphore``
     - ``destroy_external_semaphore``
     -
   * - ``cudaDestroySurfaceObject``
     - ``destroy_surface_object``
     -
   * - ``cudaDestroyTextureObject``
     - ``destroy_texture_object``
     -
   * - ``cudaDevResourceGenerateDesc``
     - ``dev_resource_generate_desc``
     - Parameters removed: ``nbResources``.
   * - ``cudaDevSmResourceSplit``
     - ``dev_sm_resource_split``
     - Parameters removed: ``nbGroups``. ``groupParams`` takes a writable ``DevSmResourceGroupParams`` (which can hold several elements) or ``None``; a read-only one raises ``ValueError``, since CUDA writes the discovered ``smCount`` into it. Returns ``(result, remainder)``.
   * - ``cudaDevSmResourceSplitByCount``
     - ``dev_sm_resource_split_by_count``
     - Parameters removed: ``nbGroups``. Returns ``(result, remainder)``. The group count is no longer returned.
   * - ``cudaDeviceCanAccessPeer``
     - ``device_can_access_peer``
     -
   * - ``cudaDeviceDisablePeerAccess``
     - ``device_disable_peer_access``
     -
   * - ``cudaDeviceEnablePeerAccess``
     - ``device_enable_peer_access``
     -
   * - ``cudaDeviceFlushGPUDirectRDMAWrites``
     - ``device_flush_gpu_direct_rdma_writes``
     -
   * - ``cudaDeviceGetAttribute``
     - ``device_get_attribute``
     -
   * - ``cudaDeviceGetByPCIBusId``
     - ``device_get_by_pci_bus_id``
     -
   * - ``cudaDeviceGetCacheConfig``
     - ``device_get_cache_config``
     -
   * - ``cudaDeviceGetDefaultMemPool``
     - ``device_get_default_mem_pool``
     -
   * - ``cudaDeviceGetDevResource``
     - ``device_get_dev_resource``
     -
   * - ``cudaDeviceGetExecutionCtx``
     - ``device_get_execution_ctx``
     -
   * - ``cudaDeviceGetGraphMemAttribute``
     - ``device_get_graph_mem_attribute``
     -
   * - ``cudaDeviceGetHostAtomicCapabilities``
     - ``device_get_host_atomic_capabilities``
     - Parameters removed: ``count``.
   * - ``cudaDeviceGetLimit``
     - ``device_get_limit``
     -
   * - ``cudaDeviceGetMemPool``
     - ``device_get_mem_pool``
     -
   * - ``cudaDeviceGetNvSciSyncAttributes``
     - ``device_get_nv_sci_sync_attributes``
     - Returns the populated ``nv_sci_sync_attr_list`` handle.
   * - ``cudaDeviceGetP2PAtomicCapabilities``
     - ``device_get_p2p_atomic_capabilities``
     - Parameters removed: ``count``.
   * - ``cudaDeviceGetP2PAttribute``
     - ``device_get_p2p_attribute``
     -
   * - ``cudaDeviceGetPCIBusId``
     - ``device_get_pci_bus_id``
     -
   * - ``cudaDeviceGetSharedMemConfig``
     - ``device_get_shared_mem_config``
     -
   * - ``cudaDeviceGetStreamPriorityRange``
     - ``device_get_stream_priority_range``
     -
   * - ``cudaDeviceGetTexture1DLinearMaxWidth``
     - ``device_get_texture_1d_linear_max_width``
     -
   * - ``cudaDeviceGraphMemTrim``
     - ``device_graph_mem_trim``
     -
   * - ``cudaDeviceRegisterAsyncNotification``
     - ``device_register_async_notification``
     -
   * - ``cudaDeviceReset``
     - ``device_reset``
     -
   * - ``cudaDeviceSetCacheConfig``
     - ``device_set_cache_config``
     -
   * - ``cudaDeviceSetGraphMemAttribute``
     - ``device_set_graph_mem_attribute``
     -
   * - ``cudaDeviceSetLimit``
     - ``device_set_limit``
     -
   * - ``cudaDeviceSetMemPool``
     - ``device_set_mem_pool``
     -
   * - ``cudaDeviceSetSharedMemConfig``
     - ``device_set_shared_mem_config``
     -
   * - ``cudaDeviceSynchronize``
     - ``device_synchronize``
     -
   * - ``cudaDeviceUnregisterAsyncNotification``
     - ``device_unregister_async_notification``
     -
   * - ``cudaDriverGetVersion``
     - ``driver_get_version``
     -
   * - ``cudaEGLStreamConsumerAcquireFrame``
     - ``egl_stream_consumer_acquire_frame``
     - Parameters removed: ``pCudaResource``. Returns the CUDA resource handle.
   * - ``cudaEGLStreamConsumerConnect``
     - ``egl_stream_consumer_connect``
     -
   * - ``cudaEGLStreamConsumerConnectWithFlags``
     - ``egl_stream_consumer_connect_with_flags``
     -
   * - ``cudaEGLStreamConsumerDisconnect``
     - ``egl_stream_consumer_disconnect``
     -
   * - ``cudaEGLStreamConsumerReleaseFrame``
     - ``egl_stream_consumer_release_frame``
     -
   * - ``cudaEGLStreamProducerConnect``
     - ``egl_stream_producer_connect``
     -
   * - ``cudaEGLStreamProducerDisconnect``
     - ``egl_stream_producer_disconnect``
     -
   * - ``cudaEGLStreamProducerPresentFrame``
     - ``egl_stream_producer_present_frame``
     -
   * - ``cudaEGLStreamProducerReturnFrame``
     - ``egl_stream_producer_return_frame``
     - Parameters removed: ``eglframe``. Returns the frame as an ``EglFrame``.
   * - ``cudaEventCreate``
     - ``event_create``
     -
   * - ``cudaEventCreateFromEGLSync``
     - ``event_create_from_egl_sync``
     -
   * - ``cudaEventCreateWithFlags``
     - ``event_create_with_flags``
     -
   * - ``cudaEventDestroy``
     - ``event_destroy``
     -
   * - ``cudaEventElapsedTime``
     - ``event_elapsed_time``
     -
   * - ``cudaEventQuery``
     - ``event_query``
     - Raises ``NotReadyError`` while the event has not completed. Returns ``None`` when it has.
   * - ``cudaEventQuery``
     - ``event_query_no_raise``
     - Returns the status code as an ``int`` (``0`` when the event has completed, ``Error.ERROR_NOT_READY`` while it is pending) instead of raising.
   * - ``cudaEventRecord``
     - ``event_record``
     -
   * - ``cudaEventRecordWithFlags``
     - ``event_record_with_flags``
     -
   * - ``cudaEventSynchronize``
     - ``event_synchronize``
     -
   * - ``cudaExecutionCtxDestroy``
     - ``execution_ctx_destroy``
     -
   * - ``cudaExecutionCtxGetDevResource``
     - ``execution_ctx_get_dev_resource``
     -
   * - ``cudaExecutionCtxGetDevice``
     - ``execution_ctx_get_device``
     -
   * - ``cudaExecutionCtxGetId``
     - ``execution_ctx_get_id``
     -
   * - ``cudaExecutionCtxRecordEvent``
     - ``execution_ctx_record_event``
     -
   * - ``cudaExecutionCtxStreamCreate``
     - ``execution_ctx_stream_create``
     -
   * - ``cudaExecutionCtxSynchronize``
     - ``execution_ctx_synchronize``
     -
   * - ``cudaExecutionCtxWaitEvent``
     - ``execution_ctx_wait_event``
     -
   * - ``cudaExternalMemoryGetMappedBuffer``
     - ``external_memory_get_mapped_buffer``
     -
   * - ``cudaExternalMemoryGetMappedMipmappedArray``
     - ``external_memory_get_mapped_mipmapped_array``
     -
   * - ``cudaFree``
     - ``free``
     -
   * - ``cudaFreeArray``
     - ``free_array``
     -
   * - ``cudaFreeAsync``
     - ``free_async``
     -
   * - ``cudaFreeHost``
     - ``free_host``
     -
   * - ``cudaFreeMipmappedArray``
     - ``free_mipmapped_array``
     -
   * - ``cudaFuncGetAttributes``
     - ``func_get_attributes``
     -
   * - ``cudaFuncGetParamCount``
     - ``func_get_param_count``
     -
   * - ``cudaFuncSetAttribute``
     - ``func_set_attribute``
     -
   * - ``cudaFuncSetCacheConfig``
     - ``func_set_cache_config``
     -
   * - ``cudaFuncSetSharedMemConfig``
     - ``func_set_shared_mem_config``
     -
   * - ``cudaGLGetDevices``
     - ``gl_get_devices``
     - Parameters removed: ``cudaDeviceCount``, which is replaced by the new parameter ``max_devices`` (default 64), the maximum number of ordinals returned: if more devices match, the result is truncated to the first ``max_devices``. Returns a NumPy ``int32`` array of device ordinals. The device count is no longer returned.
   * - ``cudaGetChannelDesc``
     - ``get_channel_desc``
     -
   * - ``cudaGetDevice``
     - ``get_device``
     -
   * - ``cudaGetDeviceCount``
     - ``get_device_count``
     -
   * - ``cudaGetDeviceFlags``
     - ``get_device_flags``
     -
   * - ``cudaGetDeviceProperties``
     - ``get_device_properties``
     - Returns a ``DeviceProp``. Its ``name`` is a ``str`` (legacy: ``bytes``).
   * - ``cudaGetDriverEntryPoint``
     - ``get_driver_entry_point``
     -
   * - ``cudaGetDriverEntryPointByVersion``
     - ``get_driver_entry_point_by_version``
     -
   * - ``cudaGetErrorName``
     - ``get_error_name``
     - Takes the error code as an ``int``. Returns ``str`` (legacy returned ``bytes``).
   * - ``cudaGetErrorString``
     - ``get_error_string``
     - Takes the error code as an ``int``. Returns ``str`` (legacy returned ``bytes``).
   * - ``cudaGetExportTable``
     - ``get_export_table``
     -
   * - ``cudaGetKernel``
     - ``get_kernel``
     -
   * - ``cudaGetLastError``
     - ``get_last_error``
     - Returns the error code as an ``int`` (``0`` for success) instead of raising, because the call reports an earlier error and does not fail itself.
   * - ``cudaGetMipmappedArrayLevel``
     - ``get_mipmapped_array_level``
     -
   * - ``cudaGetSurfaceObjectResourceDesc``
     - ``get_surface_object_resource_desc``
     -
   * - ``cudaGetTextureObjectResourceDesc``
     - ``get_texture_object_resource_desc``
     -
   * - ``cudaGetTextureObjectResourceViewDesc``
     - ``get_texture_object_resource_view_desc``
     -
   * - ``cudaGetTextureObjectTextureDesc``
     - ``get_texture_object_texture_desc``
     -
   * - ``cudaGraphAddChildGraphNode``
     - ``graph_add_child_graph_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddDependencies``
     - ``graph_add_dependencies``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddEmptyNode``
     - ``graph_add_empty_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddEventRecordNode``
     - ``graph_add_event_record_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddEventWaitNode``
     - ``graph_add_event_wait_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddExternalSemaphoresSignalNode``
     - ``graph_add_external_semaphores_signal_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddExternalSemaphoresWaitNode``
     - ``graph_add_external_semaphores_wait_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddHostNode``
     - ``graph_add_host_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddKernelNode``
     - ``graph_add_kernel_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddMemAllocNode``
     - ``graph_add_mem_alloc_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddMemFreeNode``
     - ``graph_add_mem_free_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddMemcpyNode``
     - ``graph_add_memcpy_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddMemcpyNode1D``
     - ``graph_add_memcpy_node_1d``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddMemsetNode``
     - ``graph_add_memset_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphAddNode``
     - ``graph_add_node``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphChildGraphNodeGetGraph``
     - ``graph_child_graph_node_get_graph``
     -
   * - ``cudaGraphClone``
     - ``graph_clone``
     -
   * - ``cudaGraphConditionalHandleCreate``
     - ``graph_conditional_handle_create``
     -
   * - ``cudaGraphConditionalHandleCreate_v2``
     - ``graph_conditional_handle_create_v2``
     -
   * - ``cudaGraphCreate``
     - ``graph_create``
     -
   * - ``cudaGraphDebugDotPrint``
     - ``graph_debug_dot_print``
     -
   * - ``cudaGraphDestroy``
     - ``graph_destroy``
     -
   * - ``cudaGraphDestroyNode``
     - ``graph_destroy_node``
     -
   * - ``cudaGraphEventRecordNodeGetEvent``
     - ``graph_event_record_node_get_event``
     -
   * - ``cudaGraphEventRecordNodeSetEvent``
     - ``graph_event_record_node_set_event``
     -
   * - ``cudaGraphEventWaitNodeGetEvent``
     - ``graph_event_wait_node_get_event``
     -
   * - ``cudaGraphEventWaitNodeSetEvent``
     - ``graph_event_wait_node_set_event``
     -
   * - ``cudaGraphExecChildGraphNodeSetParams``
     - ``graph_exec_child_graph_node_set_params``
     -
   * - ``cudaGraphExecDestroy``
     - ``graph_exec_destroy``
     -
   * - ``cudaGraphExecEventRecordNodeSetEvent``
     - ``graph_exec_event_record_node_set_event``
     -
   * - ``cudaGraphExecEventWaitNodeSetEvent``
     - ``graph_exec_event_wait_node_set_event``
     -
   * - ``cudaGraphExecExternalSemaphoresSignalNodeSetParams``
     - ``graph_exec_external_semaphores_signal_node_set_params``
     -
   * - ``cudaGraphExecExternalSemaphoresWaitNodeSetParams``
     - ``graph_exec_external_semaphores_wait_node_set_params``
     -
   * - ``cudaGraphExecGetFlags``
     - ``graph_exec_get_flags``
     -
   * - ``cudaGraphExecGetId``
     - ``graph_exec_get_id``
     -
   * - ``cudaGraphExecHostNodeSetParams``
     - ``graph_exec_host_node_set_params``
     -
   * - ``cudaGraphExecKernelNodeSetParams``
     - ``graph_exec_kernel_node_set_params``
     -
   * - ``cudaGraphExecMemcpyNodeSetParams``
     - ``graph_exec_memcpy_node_set_params``
     -
   * - ``cudaGraphExecMemcpyNodeSetParams1D``
     - ``graph_exec_memcpy_node_set_params_1d``
     -
   * - ``cudaGraphExecMemsetNodeSetParams``
     - ``graph_exec_memset_node_set_params``
     -
   * - ``cudaGraphExecNodeSetParams``
     - ``graph_exec_node_set_params``
     -
   * - ``cudaGraphExecUpdate``
     - ``graph_exec_update``
     - Returns a ``GraphExecUpdateResultInfo``. A failed update that is caused by the graph violating the constraints of graph update (``Error.ERROR_GRAPH_EXEC_UPDATE_FAILURE``) does not raise, because the returned ``result``, ``error_node`` and ``error_from_node`` say why it failed. Any other error raises.
   * - ``cudaGraphExternalSemaphoresSignalNodeGetParams``
     - ``graph_external_semaphores_signal_node_get_params``
     -
   * - ``cudaGraphExternalSemaphoresSignalNodeSetParams``
     - ``graph_external_semaphores_signal_node_set_params``
     -
   * - ``cudaGraphExternalSemaphoresWaitNodeGetParams``
     - ``graph_external_semaphores_wait_node_get_params``
     -
   * - ``cudaGraphExternalSemaphoresWaitNodeSetParams``
     - ``graph_external_semaphores_wait_node_set_params``
     -
   * - ``cudaGraphGetEdges``
     - ``graph_get_edges``
     - Parameters removed: ``numEdges``. Returns ``(from_, to, edge_data)``. The edge count is no longer returned.
   * - ``cudaGraphGetId``
     - ``graph_get_id``
     -
   * - ``cudaGraphGetNodes``
     - ``graph_get_nodes``
     - Parameters removed: ``numNodes``. Returns an array of node handles. The count is no longer returned.
   * - ``cudaGraphGetRootNodes``
     - ``graph_get_root_nodes``
     - Parameters removed: ``pNumRootNodes``. Returns an array of node handles. The count is no longer returned.
   * - ``cudaGraphHostNodeGetParams``
     - ``graph_host_node_get_params``
     -
   * - ``cudaGraphHostNodeSetParams``
     - ``graph_host_node_set_params``
     -
   * - ``cudaGraphInstantiate``
     - ``graph_instantiate``
     -
   * - ``cudaGraphInstantiateWithFlags``
     - ``graph_instantiate_with_flags``
     -
   * - ``cudaGraphInstantiateWithParams``
     - ``graph_instantiate_with_params``
     -
   * - ``cudaGraphKernelNodeCopyAttributes``
     - ``graph_kernel_node_copy_attributes``
     -
   * - ``cudaGraphKernelNodeGetAttribute``
     - ``graph_kernel_node_get_attribute``
     -
   * - ``cudaGraphKernelNodeGetParams``
     - ``graph_kernel_node_get_params``
     -
   * - ``cudaGraphKernelNodeSetAttribute``
     - ``graph_kernel_node_set_attribute``
     -
   * - ``cudaGraphKernelNodeSetParams``
     - ``graph_kernel_node_set_params``
     -
   * - ``cudaGraphLaunch``
     - ``graph_launch``
     -
   * - ``cudaGraphMemAllocNodeGetParams``
     - ``graph_mem_alloc_node_get_params``
     -
   * - ``cudaGraphMemFreeNodeGetParams``
     - ``graph_mem_free_node_get_params``
     -
   * - ``cudaGraphMemcpyNodeGetParams``
     - ``graph_memcpy_node_get_params``
     -
   * - ``cudaGraphMemcpyNodeSetParams``
     - ``graph_memcpy_node_set_params``
     -
   * - ``cudaGraphMemcpyNodeSetParams1D``
     - ``graph_memcpy_node_set_params_1d``
     -
   * - ``cudaGraphMemsetNodeGetParams``
     - ``graph_memset_node_get_params``
     -
   * - ``cudaGraphMemsetNodeSetParams``
     - ``graph_memset_node_set_params``
     -
   * - ``cudaGraphNodeFindInClone``
     - ``graph_node_find_in_clone``
     -
   * - ``cudaGraphNodeGetContainingGraph``
     - ``graph_node_get_containing_graph``
     -
   * - ``cudaGraphNodeGetDependencies``
     - ``graph_node_get_dependencies``
     - Parameters removed: ``pNumDependencies``. Returns ``(dependencies, edge_data)``. The count is no longer returned.
   * - ``cudaGraphNodeGetDependentNodes``
     - ``graph_node_get_dependent_nodes``
     - Parameters removed: ``pNumDependentNodes``. Returns ``(dependents, edge_data)``. The count is no longer returned.
   * - ``cudaGraphNodeGetEnabled``
     - ``graph_node_get_enabled``
     -
   * - ``cudaGraphNodeGetLocalId``
     - ``graph_node_get_local_id``
     -
   * - ``cudaGraphNodeGetParams``
     - ``graph_node_get_params``
     -
   * - ``cudaGraphNodeGetToolsId``
     - ``graph_node_get_tools_id``
     -
   * - ``cudaGraphNodeGetType``
     - ``graph_node_get_type``
     -
   * - ``cudaGraphNodeSetEnabled``
     - ``graph_node_set_enabled``
     -
   * - ``cudaGraphNodeSetParams``
     - ``graph_node_set_params``
     -
   * - ``cudaGraphReleaseUserObject``
     - ``graph_release_user_object``
     -
   * - ``cudaGraphRemoveDependencies``
     - ``graph_remove_dependencies``
     - Parameters removed: ``numDependencies``.
   * - ``cudaGraphRetainUserObject``
     - ``graph_retain_user_object``
     -
   * - ``cudaGraphUpload``
     - ``graph_upload``
     -
   * - ``cudaGraphicsEGLRegisterImage``
     - ``graphics_egl_register_image``
     -
   * - ``cudaGraphicsGLRegisterBuffer``
     - ``graphics_gl_register_buffer``
     -
   * - ``cudaGraphicsGLRegisterImage``
     - ``graphics_gl_register_image``
     -
   * - ``cudaGraphicsMapResources``
     - ``graphics_map_resources``
     - Parameters removed: ``count``.
   * - ``cudaGraphicsResourceGetMappedEglFrame``
     - ``graphics_resource_get_mapped_egl_frame``
     -
   * - ``cudaGraphicsResourceGetMappedMipmappedArray``
     - ``graphics_resource_get_mapped_mipmapped_array``
     -
   * - ``cudaGraphicsResourceGetMappedPointer``
     - ``graphics_resource_get_mapped_pointer``
     -
   * - ``cudaGraphicsResourceSetMapFlags``
     - ``graphics_resource_set_map_flags``
     -
   * - ``cudaGraphicsSubResourceGetMappedArray``
     - ``graphics_sub_resource_get_mapped_array``
     -
   * - ``cudaGraphicsUnmapResources``
     - ``graphics_unmap_resources``
     - Parameters removed: ``count``.
   * - ``cudaGraphicsUnregisterResource``
     - ``graphics_unregister_resource``
     -
   * - ``cudaGraphicsVDPAURegisterOutputSurface``
     - ``graphics_vdpau_register_output_surface``
     -
   * - ``cudaGraphicsVDPAURegisterVideoSurface``
     - ``graphics_vdpau_register_video_surface``
     -
   * - ``cudaGreenCtxCreate``
     - ``green_ctx_create``
     -
   * - ``cudaHostAlloc``
     - ``host_alloc``
     -
   * - ``cudaHostGetDevicePointer``
     - ``host_get_device_pointer``
     -
   * - ``cudaHostGetFlags``
     - ``host_get_flags``
     -
   * - ``cudaHostRegister``
     - ``host_register``
     -
   * - ``cudaHostUnregister``
     - ``host_unregister``
     -
   * - ``cudaImportExternalMemory``
     - ``import_external_memory``
     -
   * - ``cudaImportExternalSemaphore``
     - ``import_external_semaphore``
     -
   * - ``cudaInitDevice``
     - ``init_device``
     -
   * - ``cudaIpcCloseMemHandle``
     - ``ipc_close_mem_handle``
     -
   * - ``cudaIpcGetEventHandle``
     - ``ipc_get_event_handle``
     -
   * - ``cudaIpcGetMemHandle``
     - ``ipc_get_mem_handle``
     -
   * - ``cudaIpcOpenEventHandle``
     - ``ipc_open_event_handle``
     -
   * - ``cudaIpcOpenMemHandle``
     - ``ipc_open_mem_handle``
     -
   * - ``cudaKernelSetAttributeForDevice``
     - ``kernel_set_attribute_for_device``
     -
   * - ``cudaLaunchHostFunc``
     - ``launch_host_func``
     -
   * - ``cudaLaunchHostFunc_v2``
     - ``launch_host_func_v2``
     -
   * - ``cudaLibraryEnumerateKernels``
     - ``library_enumerate_kernels``
     - Parameters removed: ``numKernels``.
   * - ``cudaLibraryGetGlobal``
     - ``library_get_global``
     -
   * - ``cudaLibraryGetKernel``
     - ``library_get_kernel``
     -
   * - ``cudaLibraryGetKernelCount``
     - ``library_get_kernel_count``
     -
   * - ``cudaLibraryGetManaged``
     - ``library_get_managed``
     -
   * - ``cudaLibraryGetUnifiedFunction``
     - ``library_get_unified_function``
     -
   * - ``cudaLibraryLoadData``
     - ``library_load_data``
     - Returns ``(library, jit_options_values)``: the values of ``jit_options_values`` after the call, where the driver writes the outputs of the JIT options. See *Arrays*.
   * - ``cudaLibraryLoadFromFile``
     - ``library_load_from_file``
     - Returns ``(library, jit_options_values)``: the values of ``jit_options_values`` after the call, where the driver writes the outputs of the JIT options. See *Arrays*.
   * - ``cudaLibraryUnload``
     - ``library_unload``
     -
   * - ``cudaLogsCurrent``
     - ``logs_current``
     -
   * - ``cudaLogsDumpToFile``
     - ``logs_dump_to_file``
     -
   * - ``cudaLogsDumpToMemory``
     - ``logs_dump_to_memory``
     -
   * - ``cudaLogsRegisterCallback``
     - ``logs_register_callback``
     -
   * - ``cudaLogsUnregisterCallback``
     - ``logs_unregister_callback``
     -
   * - ``cudaMalloc``
     - ``malloc``
     -
   * - ``cudaMalloc3D``
     - ``malloc_3d``
     -
   * - ``cudaMalloc3DArray``
     - ``malloc_3d_array``
     -
   * - ``cudaMallocArray``
     - ``malloc_array``
     -
   * - ``cudaMallocAsync``
     - ``malloc_async``
     -
   * - ``cudaMallocFromPoolAsync``
     - ``malloc_from_pool_async``
     -
   * - ``cudaMallocHost``
     - ``malloc_host``
     -
   * - ``cudaMallocManaged``
     - ``malloc_managed``
     -
   * - ``cudaMallocMipmappedArray``
     - ``malloc_mipmapped_array``
     -
   * - ``cudaMallocPitch``
     - ``malloc_pitch``
     -
   * - ``cudaMemAdvise``
     - ``mem_advise``
     -
   * - ``cudaMemDiscardAndPrefetchBatchAsync``
     - ``mem_discard_and_prefetch_batch_async``
     - Parameters removed: ``count``, ``numPrefetchLocs``.
   * - ``cudaMemDiscardBatchAsync``
     - ``mem_discard_batch_async``
     - Parameters removed: ``count``.
   * - ``cudaMemGetDefaultMemPool``
     - ``mem_get_default_mem_pool``
     -
   * - ``cudaMemGetInfo``
     - ``mem_get_info``
     -
   * - ``cudaMemGetLocationInfo``
     - ``mem_get_location_info``
     - Parameters removed: ``location_out``. Returns the array of ``MemLocation`` entries.
   * - ``cudaMemGetMemPool``
     - ``mem_get_mem_pool``
     -
   * - ``cudaMemPoolCreate``
     - ``mem_pool_create``
     -
   * - ``cudaMemPoolDestroy``
     - ``mem_pool_destroy``
     -
   * - ``cudaMemPoolExportPointer``
     - ``mem_pool_export_pointer``
     -
   * - ``cudaMemPoolExportToShareableHandle``
     - ``mem_pool_export_to_shareable_handle``
     -
   * - ``cudaMemPoolGetAccess``
     - ``mem_pool_get_access``
     -
   * - ``cudaMemPoolGetAttribute``
     - ``mem_pool_get_attribute``
     - Returns the value as an ``int`` (legacy returned a ``cuuint64_t`` for some attributes).
   * - ``cudaMemPoolImportFromShareableHandle``
     - ``mem_pool_import_from_shareable_handle``
     -
   * - ``cudaMemPoolImportPointer``
     - ``mem_pool_import_pointer``
     -
   * - ``cudaMemPoolSetAccess``
     - ``mem_pool_set_access``
     - Parameters removed: ``count``.
   * - ``cudaMemPoolSetAttribute``
     - ``mem_pool_set_attribute``
     - ``value`` is a plain ``int``, which is converted to the type of the attribute (legacy took a ``cuuint64_t`` or an ``int``, depending on the attribute).
   * - ``cudaMemPoolTrimTo``
     - ``mem_pool_trim_to``
     -
   * - ``cudaMemPrefetchAsync``
     - ``mem_prefetch_async``
     -
   * - ``cudaMemPrefetchBatchAsync``
     - ``mem_prefetch_batch_async``
     - Parameters removed: ``count``, ``numPrefetchLocs``.
   * - ``cudaMemRangeGetAttribute``
     - ``mem_range_get_attribute``
     -
   * - ``cudaMemRangeGetAttributes``
     - ``mem_range_get_attributes``
     - Parameters removed: ``numAttributes``. Returns a list with one value per attribute.
   * - ``cudaMemSetMemPool``
     - ``mem_set_mem_pool``
     -
   * - ``cudaMemcpy``
     - ``memcpy``
     -
   * - ``cudaMemcpy2D``
     - ``memcpy_2d``
     -
   * - ``cudaMemcpy2DArrayToArray``
     - ``memcpy_2d_array_to_array``
     -
   * - ``cudaMemcpy2DAsync``
     - ``memcpy_2d_async``
     -
   * - ``cudaMemcpy2DFromArray``
     - ``memcpy_2d_from_array``
     -
   * - ``cudaMemcpy2DFromArrayAsync``
     - ``memcpy_2d_from_array_async``
     -
   * - ``cudaMemcpy2DToArray``
     - ``memcpy_2d_to_array``
     -
   * - ``cudaMemcpy2DToArrayAsync``
     - ``memcpy_2d_to_array_async``
     -
   * - ``cudaMemcpy3D``
     - ``memcpy_3d``
     -
   * - ``cudaMemcpy3DAsync``
     - ``memcpy_3d_async``
     -
   * - ``cudaMemcpy3DBatchAsync``
     - ``memcpy_3d_batch_async``
     - Parameters removed: ``numOps``.
   * - ``cudaMemcpy3DPeer``
     - ``memcpy_3d_peer``
     -
   * - ``cudaMemcpy3DPeerAsync``
     - ``memcpy_3d_peer_async``
     -
   * - ``cudaMemcpy3DWithAttributesAsync``
     - ``memcpy_3d_with_attributes_async``
     -
   * - ``cudaMemcpyArrayToArray``
     - ``memcpy_array_to_array``
     -
   * - ``cudaMemcpyAsync``
     - ``memcpy_async``
     -
   * - ``cudaMemcpyBatchAsync``
     - ``memcpy_batch_async``
     - Parameters removed: ``count``, ``numAttrs``.
   * - ``cudaMemcpyFromArray``
     - ``memcpy_from_array``
     -
   * - ``cudaMemcpyFromArrayAsync``
     - ``memcpy_from_array_async``
     -
   * - ``cudaMemcpyPeer``
     - ``memcpy_peer``
     -
   * - ``cudaMemcpyPeerAsync``
     - ``memcpy_peer_async``
     -
   * - ``cudaMemcpyToArray``
     - ``memcpy_to_array``
     -
   * - ``cudaMemcpyToArrayAsync``
     - ``memcpy_to_array_async``
     -
   * - ``cudaMemcpyWithAttributesAsync``
     - ``memcpy_with_attributes_async``
     -
   * - ``cudaMemset``
     - ``memset``
     -
   * - ``cudaMemset2D``
     - ``memset_2d``
     -
   * - ``cudaMemset2DAsync``
     - ``memset_2d_async``
     -
   * - ``cudaMemset3D``
     - ``memset_3d``
     -
   * - ``cudaMemset3DAsync``
     - ``memset_3d_async``
     -
   * - ``cudaMemsetAsync``
     - ``memset_async``
     -
   * - ``cudaMipmappedArrayGetMemoryRequirements``
     - ``mipmapped_array_get_memory_requirements``
     -
   * - ``cudaMipmappedArrayGetSparseProperties``
     - ``mipmapped_array_get_sparse_properties``
     -
   * - ``cudaOccupancyAvailableDynamicSMemPerBlock``
     - ``occupancy_available_dynamic_smem_per_block``
     -
   * - ``cudaOccupancyMaxActiveBlocksPerMultiprocessor``
     - ``occupancy_max_active_blocks_per_multiprocessor``
     -
   * - ``cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags``
     - ``occupancy_max_active_blocks_per_multiprocessor_with_flags``
     -
   * - ``cudaPeekAtLastError``
     - ``peek_at_last_error``
     - Returns the error code as an ``int`` (``0`` for success) instead of raising, because the call reports an earlier error and does not fail itself.
   * - ``cudaPointerGetAttributes``
     - ``pointer_get_attributes``
     -
   * - ``cudaProfilerStart``
     - ``profiler_start``
     -
   * - ``cudaProfilerStop``
     - ``profiler_stop``
     -
   * - ``cudaRuntimeGetVersion``
     - ``runtime_get_version``
     -
   * - ``cudaSetDevice``
     - ``set_device``
     -
   * - ``cudaSetDeviceFlags``
     - ``set_device_flags``
     -
   * - ``cudaSignalExternalSemaphoresAsync``
     - ``signal_external_semaphores_async``
     - Parameters removed: ``numExtSems``.
   * - ``cudaStreamAddCallback``
     - ``stream_add_callback``
     -
   * - ``cudaStreamAttachMemAsync``
     - ``stream_attach_mem_async``
     -
   * - ``cudaStreamBeginCapture``
     - ``stream_begin_capture``
     -
   * - ``cudaStreamBeginCaptureToGraph``
     - ``stream_begin_capture_to_graph``
     - Parameters removed: ``numDependencies``.
   * - ``cudaStreamBeginRecaptureToGraph``
     - ``stream_begin_recapture_to_graph``
     -
   * - ``cudaStreamCopyAttributes``
     - ``stream_copy_attributes``
     -
   * - ``cudaStreamCreate``
     - ``stream_create``
     -
   * - ``cudaStreamCreateWithFlags``
     - ``stream_create_with_flags``
     -
   * - ``cudaStreamCreateWithPriority``
     - ``stream_create_with_priority``
     -
   * - ``cudaStreamDestroy``
     - ``stream_destroy``
     -
   * - ``cudaStreamEndCapture``
     - ``stream_end_capture``
     -
   * - ``cudaStreamGetAttribute``
     - ``stream_get_attribute``
     -
   * - ``cudaStreamGetCaptureInfo``
     - ``stream_get_capture_info``
     - Returns a 5-tuple ``(status, id, graph, dependencies, edge_data)``. The dependency count is no longer returned.
   * - ``cudaStreamGetDevResource``
     - ``stream_get_dev_resource``
     -
   * - ``cudaStreamGetDevice``
     - ``stream_get_device``
     -
   * - ``cudaStreamGetFlags``
     - ``stream_get_flags``
     -
   * - ``cudaStreamGetId``
     - ``stream_get_id``
     -
   * - ``cudaStreamGetPriority``
     - ``stream_get_priority``
     -
   * - ``cudaStreamIsCapturing``
     - ``stream_is_capturing``
     -
   * - ``cudaStreamQuery``
     - ``stream_query``
     - Raises ``NotReadyError`` while the stream has pending work. Returns ``None`` when it is idle.
   * - ``cudaStreamQuery``
     - ``stream_query_no_raise``
     - Returns the status code as an ``int`` (``0`` when the stream is idle, ``Error.ERROR_NOT_READY`` while work is pending) instead of raising.
   * - ``cudaStreamSetAttribute``
     - ``stream_set_attribute``
     -
   * - ``cudaStreamSynchronize``
     - ``stream_synchronize``
     -
   * - ``cudaStreamUpdateCaptureDependencies``
     - ``stream_update_capture_dependencies``
     - Parameters removed: ``numDependencies``.
   * - ``cudaStreamWaitEvent``
     - ``stream_wait_event``
     -
   * - ``cudaThreadExchangeStreamCaptureMode``
     - ``thread_exchange_stream_capture_mode``
     -
   * - ``cudaUserObjectCreate``
     - ``user_object_create``
     - ``ptr`` is a buffer (also a read-only one such as ``bytes``), an address or ``None``, as before. CUDA keeps the pointer and passes it to the destroy callback after the call returns, so a buffer must be kept alive until then.
   * - ``cudaUserObjectRelease``
     - ``user_object_release``
     -
   * - ``cudaUserObjectRetain``
     - ``user_object_retain``
     -
   * - ``cudaVDPAUGetDevice``
     - ``vdpau_get_device``
     -
   * - ``cudaVDPAUSetVDPAUDevice``
     - ``vdpau_set_vdpau_device``
     -
   * - ``cudaWaitExternalSemaphoresAsync``
     - ``wait_external_semaphores_async``
     - Parameters removed: ``numExtSems``.
   * - ``getLocalRuntimeVersion``
     - ``get_local_runtime_version``
     -
   * - ``make_cudaExtent``
     - ``make_extent``
     -
   * - ``make_cudaPitchedPtr``
     - ``make_pitched_ptr``
     -
   * - ``make_cudaPos``
     - ``make_pos``
     -
   * - *(none)*
     - ``func_get_name``
     - Legacy does not expose ``cudaFuncGetName``.
   * - *(none)*
     - ``func_get_param_info``
     - Legacy does not expose ``cudaFuncGetParamInfo``.

Classes
-------

The legacy module exposes several aliases for the same class (``X``, ``X_st``). Only one legacy name per class is shown. Handle types such as ``cudaStream_t`` and ``cudaEvent_t`` have no class in the new module (see above), and neither do the other classes that only wrapped a C scalar: ``cudaSurfaceObject_t``, ``cudaTextureObject_t``, ``cudaGraphConditionalHandle``, ``cudaLogIterator``, the callback types (``cudaHostFn_t``, ``cudaStreamCallback_t``, ``cudaLogsCallback_t`` and so on) and the EGL, OpenGL and VDPAU types. All of these are plain ``int`` values. Each class is followed by its renamed members. Members that are not listed keep their name apart from the general rename to ``snake_case``.

.. rubric:: ``cudaAccessPolicyWindow`` -> ``AccessPolicyWindow``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``hitProp``
     - ``hit_prop``
   * - ``hitRatio``
     - ``hit_ratio``
   * - ``missProp``
     - ``miss_prop``

.. rubric:: ``cudaArrayMemoryRequirements`` -> ``ArrayMemoryRequirements``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``size``
     - ``size_``

.. rubric:: ``cudaArraySparseProperties`` -> ``ArraySparseProperties``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``miptailFirstLevel``
     - ``miptail_first_level``
   * - ``miptailSize``
     - ``miptail_size``
   * - ``tileExtent``
     - ``tile_extent``

.. rubric:: ``cudaAsyncNotificationInfo`` -> ``AsyncNotificationInfo``

.. rubric:: ``cudaChannelFormatDesc`` -> ``ChannelFormatDesc``

.. rubric:: ``cudaChildGraphNodeParams`` -> ``ChildGraphNodeParams``

.. rubric:: ``cudaConditionalNodeParams`` -> ``ConditionalNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``phGraph_out``
     - ``ph_graph_out``
   * - ``size``
     - ``size_``

.. rubric:: ``cudaDeviceProp`` -> ``DeviceProp``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``ECCEnabled``
     - ``ecc_enabled``
   * - ``accessPolicyMaxWindowSize``
     - ``access_policy_max_window_size``
   * - ``asyncEngineCount``
     - ``async_engine_count``
   * - ``canMapHostMemory``
     - ``can_map_host_memory``
   * - ``canUseHostPointerForRegisteredMem``
     - ``can_use_host_pointer_for_registered_mem``
   * - ``clusterLaunch``
     - ``cluster_launch``
   * - ``computePreemptionSupported``
     - ``compute_preemption_supported``
   * - ``concurrentKernels``
     - ``concurrent_kernels``
   * - ``concurrentManagedAccess``
     - ``concurrent_managed_access``
   * - ``cooperativeLaunch``
     - ``cooperative_launch``
   * - ``deferredMappingCudaArraySupported``
     - ``deferred_mapping_cuda_array_supported``
   * - ``deviceNumaConfig``
     - ``device_numa_config``
   * - ``deviceNumaId``
     - ``device_numa_id``
   * - ``directManagedMemAccessFromHost``
     - ``direct_managed_mem_access_from_host``
   * - ``globalL1CacheSupported``
     - ``global_l1cache_supported``
   * - ``gpuDirectRDMAFlushWritesOptions``
     - ``gpu_direct_rdma_flush_writes_options``
   * - ``gpuDirectRDMASupported``
     - ``gpu_direct_rdma_supported``
   * - ``gpuDirectRDMAWritesOrdering``
     - ``gpu_direct_rdma_writes_ordering``
   * - ``gpuPciDeviceID``
     - ``gpu_pci_device_id``
   * - ``gpuPciSubsystemID``
     - ``gpu_pci_subsystem_id``
   * - ``hostNativeAtomicSupported``
     - ``host_native_atomic_supported``
   * - ``hostNumaId``
     - ``host_numa_id``
   * - ``hostNumaMultinodeIpcSupported``
     - ``host_numa_multinode_ipc_supported``
   * - ``hostRegisterReadOnlySupported``
     - ``host_register_read_only_supported``
   * - ``hostRegisterSupported``
     - ``host_register_supported``
   * - ``ipcEventSupported``
     - ``ipc_event_supported``
   * - ``isMultiGpuBoard``
     - ``is_multi_gpu_board``
   * - ``l2CacheSize``
     - ``l2cache_size``
   * - ``localL1CacheSupported``
     - ``local_l1cache_supported``
   * - ``luidDeviceNodeMask``
     - ``luid_device_node_mask``
   * - ``managedMemory``
     - ``managed_memory``
   * - ``maxBlocksPerMultiProcessor``
     - ``max_blocks_per_multi_processor``
   * - ``maxGridSize``
     - ``max_grid_size``
   * - ``maxSurface1D``
     - ``max_surface1d``
   * - ``maxSurface1DLayered``
     - ``max_surface1d_layered``
   * - ``maxSurface2D``
     - ``max_surface2d``
   * - ``maxSurface2DLayered``
     - ``max_surface2d_layered``
   * - ``maxSurface3D``
     - ``max_surface3d``
   * - ``maxSurfaceCubemap``
     - ``max_surface_cubemap``
   * - ``maxSurfaceCubemapLayered``
     - ``max_surface_cubemap_layered``
   * - ``maxTexture1D``
     - ``max_texture1d``
   * - ``maxTexture1DLayered``
     - ``max_texture1d_layered``
   * - ``maxTexture1DMipmap``
     - ``max_texture1d_mipmap``
   * - ``maxTexture2D``
     - ``max_texture2d``
   * - ``maxTexture2DGather``
     - ``max_texture2d_gather``
   * - ``maxTexture2DLayered``
     - ``max_texture2d_layered``
   * - ``maxTexture2DLinear``
     - ``max_texture2d_linear``
   * - ``maxTexture2DMipmap``
     - ``max_texture2d_mipmap``
   * - ``maxTexture3D``
     - ``max_texture3d``
   * - ``maxTexture3DAlt``
     - ``max_texture3d_alt``
   * - ``maxTextureCubemap``
     - ``max_texture_cubemap``
   * - ``maxTextureCubemapLayered``
     - ``max_texture_cubemap_layered``
   * - ``maxThreadsDim``
     - ``max_threads_dim``
   * - ``maxThreadsPerBlock``
     - ``max_threads_per_block``
   * - ``maxThreadsPerMultiProcessor``
     - ``max_threads_per_multi_processor``
   * - ``memPitch``
     - ``mem_pitch``
   * - ``memoryBusWidth``
     - ``memory_bus_width``
   * - ``memoryPoolSupportedHandleTypes``
     - ``memory_pool_supported_handle_types``
   * - ``memoryPoolsSupported``
     - ``memory_pools_supported``
   * - ``mpsEnabled``
     - ``mps_enabled``
   * - ``multiGpuBoardGroupID``
     - ``multi_gpu_board_group_id``
   * - ``multiProcessorCount``
     - ``multi_processor_count``
   * - ``pageableMemoryAccess``
     - ``pageable_memory_access``
   * - ``pageableMemoryAccessUsesHostPageTables``
     - ``pageable_memory_access_uses_host_page_tables``
   * - ``pciBusID``
     - ``pci_bus_id``
   * - ``pciDeviceID``
     - ``pci_device_id``
   * - ``pciDomainID``
     - ``pci_domain_id``
   * - ``persistingL2CacheMaxSize``
     - ``persisting_l2cache_max_size``
   * - ``regsPerBlock``
     - ``regs_per_block``
   * - ``regsPerMultiprocessor``
     - ``regs_per_multiprocessor``
   * - ``reservedSharedMemPerBlock``
     - ``reserved_shared_mem_per_block``
   * - ``sharedMemPerBlock``
     - ``shared_mem_per_block``
   * - ``sharedMemPerBlockOptin``
     - ``shared_mem_per_block_optin``
   * - ``sharedMemPerMultiprocessor``
     - ``shared_mem_per_multiprocessor``
   * - ``sparseCudaArraySupported``
     - ``sparse_cuda_array_supported``
   * - ``streamPrioritiesSupported``
     - ``stream_priorities_supported``
   * - ``surfaceAlignment``
     - ``surface_alignment``
   * - ``tccDriver``
     - ``tcc_driver``
   * - ``textureAlignment``
     - ``texture_alignment``
   * - ``texturePitchAlignment``
     - ``texture_pitch_alignment``
   * - ``timelineSemaphoreInteropSupported``
     - ``timeline_semaphore_interop_supported``
   * - ``totalConstMem``
     - ``total_const_mem``
   * - ``totalGlobalMem``
     - ``total_global_mem``
   * - ``unifiedAddressing``
     - ``unified_addressing``
   * - ``unifiedFunctionPointers``
     - ``unified_function_pointers``
   * - ``warpSize``
     - ``warp_size``

.. rubric:: ``cudaDevResource`` -> ``DevResource``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``nextResource``
     - ``next_resource``
   * - ``wqConfig``
     - ``wq_config``

.. rubric:: ``cudaDevSmResource`` -> ``DevSmResource``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``localityDomainId``
     - ``locality_domain_id``
   * - ``minSmPartitionSize``
     - ``min_sm_partition_size``
   * - ``smCoscheduledAlignment``
     - ``sm_coscheduled_alignment``
   * - ``smCount``
     - ``sm_count``

.. rubric:: ``cudaDevSmResourceGroupParams`` -> ``DevSmResourceGroupParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``coscheduledSmCount``
     - ``coscheduled_sm_count``
   * - ``flags``
     - ``flags_``
   * - ``localityDomainId``
     - ``locality_domain_id``
   * - ``preferredCoscheduledSmCount``
     - ``preferred_coscheduled_sm_count``
   * - ``smCount``
     - ``sm_count``

.. rubric:: ``cudaDevWorkqueueConfigResource`` -> ``DevWorkqueueConfigResource``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``device``
     - ``device_``
   * - ``sharingScope``
     - ``sharing_scope``
   * - ``wqConcurrencyLimit``
     - ``wq_concurrency_limit``

.. rubric:: ``cudaDevWorkqueueResource`` -> ``DevWorkqueueResource``

.. rubric:: ``cudaEglFrame`` -> ``EglFrame``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``eglColorFormat``
     - ``egl_color_format``
   * - ``frameType``
     - ``frame_type``
   * - ``planeCount``
     - ``plane_count``
   * - ``planeDesc``
     - ``plane_desc``

.. rubric:: ``cudaEglPlaneDesc`` -> ``EglPlaneDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``channelDesc``
     - ``channel_desc``
   * - ``numChannels``
     - ``num_channels``

.. rubric:: ``cudaEventRecordNodeParams`` -> ``EventRecordNodeParams``

.. rubric:: ``cudaEventWaitNodeParams`` -> ``EventWaitNodeParams``

.. rubric:: ``cudaExtent`` -> ``Extent``

.. rubric:: ``cudaExternalMemoryBufferDesc`` -> ``ExternalMemoryBufferDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``size``
     - ``size_``

.. rubric:: ``cudaExternalMemoryHandleDesc`` -> ``ExternalMemoryHandleDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``size``
     - ``size_``

.. rubric:: ``cudaExternalMemoryMipmappedArrayDesc`` -> ``ExternalMemoryMipmappedArrayDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``formatDesc``
     - ``format_desc``
   * - ``numLevels``
     - ``num_levels``

.. rubric:: ``cudaExternalSemaphoreHandleDesc`` -> ``ExternalSemaphoreHandleDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``cudaExternalSemaphoreSignalNodeParams`` -> ``ExternalSemaphoreSignalNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``cudaExternalSemaphoreSignalNodeParamsV2`` -> ``ExternalSemaphoreSignalNodeParamsV2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``cudaExternalSemaphoreSignalParams`` -> ``ExternalSemaphoreSignalParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``cudaExternalSemaphoreWaitNodeParams`` -> ``ExternalSemaphoreWaitNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``cudaExternalSemaphoreWaitNodeParamsV2`` -> ``ExternalSemaphoreWaitNodeParamsV2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``extSemArray``
     - ``ext_sem_array``
   * - ``numExtSems``
     - ``num_ext_sems``
   * - ``paramsArray``
     - ``params_array``

.. rubric:: ``cudaExternalSemaphoreWaitParams`` -> ``ExternalSemaphoreWaitParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``cudaFuncAttributes`` -> ``FuncAttributes``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``binaryVersion``
     - ``binary_version``
   * - ``cacheModeCA``
     - ``cache_mode_ca``
   * - ``clusterDimMustBeSet``
     - ``cluster_dim_must_be_set``
   * - ``clusterSchedulingPolicyPreference``
     - ``cluster_scheduling_policy_preference``
   * - ``constSizeBytes``
     - ``const_size_bytes``
   * - ``deviceNodeUpdateStatus``
     - ``device_node_update_status``
   * - ``localSizeBytes``
     - ``local_size_bytes``
   * - ``maxDynamicSharedSizeBytes``
     - ``max_dynamic_shared_size_bytes``
   * - ``maxThreadsPerBlock``
     - ``max_threads_per_block``
   * - ``nonPortableClusterSizeAllowed``
     - ``non_portable_cluster_size_allowed``
   * - ``numRegs``
     - ``num_regs``
   * - ``preferredShmemCarveout``
     - ``preferred_shmem_carveout``
   * - ``ptxVersion``
     - ``ptx_version``
   * - ``requiredClusterDepth``
     - ``required_cluster_depth``
   * - ``requiredClusterHeight``
     - ``required_cluster_height``
   * - ``requiredClusterWidth``
     - ``required_cluster_width``
   * - ``sharedMemoryMode``
     - ``shared_memory_mode``
   * - ``sharedSizeBytes``
     - ``shared_size_bytes``

.. rubric:: ``cudaGraphEdgeData`` -> ``GraphEdgeData``

.. rubric:: ``cudaGraphExecUpdateResultInfo`` -> ``GraphExecUpdateResultInfo``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``errorFromNode``
     - ``error_from_node``
   * - ``errorNode``
     - ``error_node``

.. rubric:: ``cudaGraphInstantiateParams`` -> ``GraphInstantiateParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``errNode_out``
     - ``err_node_out``
   * - ``flags``
     - ``flags_``
   * - ``uploadStream``
     - ``upload_stream``

.. rubric:: ``cudaGraphKernelNodeUpdate`` -> ``GraphKernelNodeUpdate``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``updateData``
     - ``update_data``

.. rubric:: ``cudaGraphNodeParams`` -> ``GraphNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``eventRecord``
     - ``event_record``
   * - ``eventWait``
     - ``event_wait``
   * - ``extSemSignal``
     - ``ext_sem_signal``
   * - ``extSemWait``
     - ``ext_sem_wait``

.. rubric:: ``cudaGraphRecaptureCallbackData`` -> ``GraphRecaptureCallbackData``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``callbackFunc``
     - ``callback_func``
   * - ``userData``
     - ``user_data``

.. rubric:: ``cudaHostNodeParams`` -> ``HostNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``userData``
     - ``user_data``

.. rubric:: ``cudaHostNodeParamsV2`` -> ``HostNodeParamsV2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``syncMode``
     - ``sync_mode``
   * - ``userData``
     - ``user_data``

.. rubric:: ``cudaIpcEventHandle_t`` -> ``IpcEventHandle``

.. rubric:: ``cudaIpcMemHandle_t`` -> ``IpcMemHandle``

.. rubric:: ``cudaKernelNodeAttrValue`` -> ``KernelNodeAttrValue``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessPolicyWindow``
     - ``access_policy_window``
   * - ``clusterDim``
     - ``cluster_dim``
   * - ``clusterSchedulingPolicyPreference``
     - ``cluster_scheduling_policy_preference``
   * - ``deviceUpdatableKernelNode``
     - ``device_updatable_kernel_node``
   * - ``launchCompletionEvent``
     - ``launch_completion_event``
   * - ``memSyncDomain``
     - ``mem_sync_domain``
   * - ``memSyncDomainMap``
     - ``mem_sync_domain_map``
   * - ``nvlinkUtilCentricScheduling``
     - ``nvlink_util_centric_scheduling``
   * - ``pad``
     - *(removed)*
   * - ``portableClusterSizeMode``
     - ``portable_cluster_size_mode``
   * - ``preferredClusterDim``
     - ``preferred_cluster_dim``
   * - ``programmaticEvent``
     - ``programmatic_event``
   * - ``programmaticStreamSerializationAllowed``
     - ``programmatic_stream_serialization_allowed``
   * - ``sharedMemCarveout``
     - ``shared_mem_carveout``
   * - ``sharedMemoryMode``
     - ``shared_memory_mode``
   * - ``syncPolicy``
     - ``sync_policy``

.. rubric:: ``cudaKernelNodeParams`` -> ``KernelNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``blockDim``
     - ``block_dim``
   * - ``gridDim``
     - ``grid_dim``
   * - ``kernelParams``
     - ``kernel_params``
   * - ``sharedMemBytes``
     - ``shared_mem_bytes``

.. rubric:: ``cudaKernelNodeParamsV2`` -> ``KernelNodeParamsV2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``blockDim``
     - ``block_dim``
   * - ``cuFunc``
     - ``cu_func``
   * - ``functionType``
     - ``function_type``
   * - ``gridDim``
     - ``grid_dim``
   * - ``kernelParams``
     - ``kernel_params``
   * - ``sharedMemBytes``
     - ``shared_mem_bytes``

.. rubric:: ``cudaLaunchAttribute`` -> ``LaunchAttribute``

.. rubric:: ``cudaLaunchAttributeValue`` -> ``LaunchAttributeValue``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessPolicyWindow``
     - ``access_policy_window``
   * - ``clusterDim``
     - ``cluster_dim``
   * - ``clusterSchedulingPolicyPreference``
     - ``cluster_scheduling_policy_preference``
   * - ``deviceUpdatableKernelNode``
     - ``device_updatable_kernel_node``
   * - ``launchCompletionEvent``
     - ``launch_completion_event``
   * - ``memSyncDomain``
     - ``mem_sync_domain``
   * - ``memSyncDomainMap``
     - ``mem_sync_domain_map``
   * - ``nvlinkUtilCentricScheduling``
     - ``nvlink_util_centric_scheduling``
   * - ``pad``
     - *(removed)*
   * - ``portableClusterSizeMode``
     - ``portable_cluster_size_mode``
   * - ``preferredClusterDim``
     - ``preferred_cluster_dim``
   * - ``programmaticEvent``
     - ``programmatic_event``
   * - ``programmaticStreamSerializationAllowed``
     - ``programmatic_stream_serialization_allowed``
   * - ``sharedMemCarveout``
     - ``shared_mem_carveout``
   * - ``sharedMemoryMode``
     - ``shared_memory_mode``
   * - ``syncPolicy``
     - ``sync_policy``

.. rubric:: ``cudaLaunchMemSyncDomainMap`` -> ``LaunchMemSyncDomainMap``

.. rubric:: ``cudalibraryHostUniversalFunctionAndDataTable`` -> ``LibraryHostUniversalFunctionAndDataTable``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dataTable``
     - ``data_table``
   * - ``dataWindowSize``
     - ``data_window_size``
   * - ``functionTable``
     - ``function_table``
   * - ``functionWindowSize``
     - ``function_window_size``

.. rubric:: ``cudaMemAccessDesc`` -> ``MemAccessDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``

.. rubric:: ``cudaMemAllocNodeParams`` -> ``MemAllocNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessDescCount``
     - ``access_desc_count``
   * - ``accessDescs``
     - ``access_descs``
   * - ``poolProps``
     - ``pool_props``

.. rubric:: ``cudaMemAllocNodeParamsV2`` -> ``MemAllocNodeParamsV2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessDescCount``
     - ``access_desc_count``
   * - ``accessDescs``
     - ``access_descs``
   * - ``poolProps``
     - ``pool_props``

.. rubric:: ``cudaMemcpy3DBatchOp`` -> ``MemCpy3dBatchOp``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``srcAccessOrder``
     - ``src_access_order``

.. rubric:: ``cudaMemcpy3DOperand`` -> ``MemCpy3dOperand``

.. rubric:: ``cudaMemcpy3DParms`` -> ``MemCpy3dParms``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dstArray``
     - ``dst_array``
   * - ``dstPos``
     - ``dst_pos``
   * - ``dstPtr``
     - ``dst_ptr``
   * - ``srcArray``
     - ``src_array``
   * - ``srcPos``
     - ``src_pos``
   * - ``srcPtr``
     - ``src_ptr``

.. rubric:: ``cudaMemcpy3DPeerParms`` -> ``MemCpy3dPeerParms``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dstArray``
     - ``dst_array``
   * - ``dstDevice``
     - ``dst_device``
   * - ``dstPos``
     - ``dst_pos``
   * - ``dstPtr``
     - ``dst_ptr``
   * - ``srcArray``
     - ``src_array``
   * - ``srcDevice``
     - ``src_device``
   * - ``srcPos``
     - ``src_pos``
   * - ``srcPtr``
     - ``src_ptr``

.. rubric:: ``cudaMemcpyAttributes`` -> ``MemCpyAttributes``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``dstLocHint``
     - ``dst_loc_hint``
   * - ``flags``
     - ``flags_``
   * - ``srcAccessOrder``
     - ``src_access_order``
   * - ``srcLocHint``
     - ``src_loc_hint``

.. rubric:: ``cudaMemcpyBatchNodeParams`` -> ``MemCpyBatchNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``attrsIdxs``
     - ``attrs_idxs``
   * - ``numAttrs``
     - ``num_attrs``

.. rubric:: ``cudaMemcpyNodeParams`` -> ``MemCpyNodeParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``copyParams``
     - ``copy_params``
   * - ``flags``
     - ``flags_``

.. rubric:: ``cudaMemFabricHandle_t`` -> ``MemFabricHandle``

.. rubric:: ``cudaMemFreeNodeParams`` -> ``MemFreeNodeParams``

.. rubric:: ``cudaMemLocation`` -> ``MemLocation``

.. rubric:: ``cudaMemPoolProps`` -> ``MemPoolProps``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``allocType``
     - ``alloc_type``
   * - ``handleTypes``
     - ``handle_types``
   * - ``maxSize``
     - ``max_size``
   * - ``win32SecurityAttributes``
     - ``win32security_attributes``

.. rubric:: ``cudaMemPoolPtrExportData`` -> ``MemPoolPtrExportData``

.. rubric:: ``cudaMemsetParams`` -> ``MemsetParams``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``elementSize``
     - ``element_size``

.. rubric:: ``cudaMemsetParamsV2`` -> ``MemsetParamsV2``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``elementSize``
     - ``element_size``

.. rubric:: ``cudaOffset3D`` -> ``Offset3d``

.. rubric:: ``cudaPitchedPtr`` -> ``PitchedPtr``

.. rubric:: ``cudaPointerAttributes`` -> ``PointerAttributes``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``device``
     - ``device_``
   * - ``devicePointer``
     - ``device_pointer``
   * - ``hostPointer``
     - ``host_pointer``
   * - ``localityDomainOrdinal``
     - ``locality_domain_ordinal``

.. rubric:: ``cudaPos`` -> ``Pos``

.. rubric:: ``cudaResourceDesc`` -> ``ResourceDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``flags``
     - ``flags_``
   * - ``resType``
     - ``res_type``

.. rubric:: ``cudaResourceViewDesc`` -> ``ResourceViewDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``firstLayer``
     - ``first_layer``
   * - ``firstMipmapLevel``
     - ``first_mipmap_level``
   * - ``lastLayer``
     - ``last_layer``
   * - ``lastMipmapLevel``
     - ``last_mipmap_level``

.. rubric:: ``cudaStreamAttrValue`` -> ``StreamAttrValue``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``accessPolicyWindow``
     - ``access_policy_window``
   * - ``clusterDim``
     - ``cluster_dim``
   * - ``clusterSchedulingPolicyPreference``
     - ``cluster_scheduling_policy_preference``
   * - ``deviceUpdatableKernelNode``
     - ``device_updatable_kernel_node``
   * - ``launchCompletionEvent``
     - ``launch_completion_event``
   * - ``memSyncDomain``
     - ``mem_sync_domain``
   * - ``memSyncDomainMap``
     - ``mem_sync_domain_map``
   * - ``nvlinkUtilCentricScheduling``
     - ``nvlink_util_centric_scheduling``
   * - ``pad``
     - *(removed)*
   * - ``portableClusterSizeMode``
     - ``portable_cluster_size_mode``
   * - ``preferredClusterDim``
     - ``preferred_cluster_dim``
   * - ``programmaticEvent``
     - ``programmatic_event``
   * - ``programmaticStreamSerializationAllowed``
     - ``programmatic_stream_serialization_allowed``
   * - ``sharedMemCarveout``
     - ``shared_mem_carveout``
   * - ``sharedMemoryMode``
     - ``shared_memory_mode``
   * - ``syncPolicy``
     - ``sync_policy``

.. rubric:: ``cudaTextureDesc`` -> ``TextureDesc``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``addressMode``
     - ``address_mode``
   * - ``borderColor``
     - ``border_color``
   * - ``disableTrilinearOptimization``
     - ``disable_trilinear_optimization``
   * - ``filterMode``
     - ``filter_mode``
   * - ``maxAnisotropy``
     - ``max_anisotropy``
   * - ``maxMipmapLevelClamp``
     - ``max_mipmap_level_clamp``
   * - ``minMipmapLevelClamp``
     - ``min_mipmap_level_clamp``
   * - ``mipmapFilterMode``
     - ``mipmap_filter_mode``
   * - ``mipmapLevelBias``
     - ``mipmap_level_bias``
   * - ``normalizedCoords``
     - ``normalized_coords``
   * - ``readMode``
     - ``read_mode``
   * - ``sRGB``
     - ``s_rgb``
   * - ``seamlessCubemap``
     - ``seamless_cubemap``

.. rubric:: ``CUuuid`` -> ``Uuid``

.. rubric:: ``dim3`` -> ``Dim3``


Enumerations
------------

Enumeration members lose the common C prefix shown in the *Prefix removed* column and are written in ``UPPER_SNAKE_CASE``. For example ``cudaDevAttrMaxThreadsPerBlock`` becomes ``DeviceAttr.MAX_THREADS_PER_BLOCK`` and ``cudaErrorNotReady`` becomes ``Error.ERROR_NOT_READY``. The old full C names are not kept as aliases. The ``#define`` constants that the legacy module exposed as module attributes (``cudaHostAllocMapped`` and so on) are now members of enumerations grouped by purpose, for example ``HostAllocFlags.MAPPED``. Members that changed in any other way are listed under the enumeration. Outputs that hold an enumeration value are returned as plain ``int`` values. 

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - Legacy
     - New
     - Prefix removed
   * - ``cudaAccessProperty``
     - ``AccessProperty``
     - ``cudaAccessProperty``
   * - ``cudaAsyncNotificationType``
     - ``AsyncNotificationType``
     - ``cudaAsyncNotificationType``
   * - ``cudaAtomicOperation``
     - ``AtomicOperation``
     - ``cudaAtomicOperation``
   * - ``cudaAtomicOperationCapability``
     - ``AtomicOperationCapability``
     - ``cudaAtomicCapability``
   * - ``cudaCGScope``
     - ``CGScope``
     - ``cudaCGScope``
   * - ``cudaChannelFormatKind``
     - ``ChannelFormatKind``
     - ``cudaChannelFormatKind``
   * - ``cudaClusterSchedulingPolicy``
     - ``ClusterSchedulingPolicy``
     - ``cudaClusterSchedulingPolicy``
   * - ``cudaComputeMode``
     - ``ComputeMode``
     - ``cudaComputeMode``
   * - ``cudaDataType``
     - ``DataType``
     - ``CUDA_``
   * - ``cudaDeviceAttr``
     - ``DeviceAttr``
     - ``cudaDevAttr``
   * - ``cudaDeviceNumaConfig``
     - ``DeviceNumaConfig``
     - ``cudaDeviceNumaConfig``
   * - ``cudaDeviceP2PAttr``
     - ``DeviceP2PAttr``
     - ``cudaDevP2PAttr``
   * - ``cudaDevResourceType``
     - ``DevResourceType``
     - ``cudaDevResourceType``
   * - ``cudaDevSmResourceGroup_flags``
     - ``DevSmResourceGroupFlags``
     - ``cudaDevSmResourceGroup``
   * - ``cudaDevSmResourceSplitByCount_flags``
     - ``DevSmResourceSplitByCountFlags``
     - ``cudaDevSmResourceSplit``
   * - ``cudaDevWorkqueueConfigScope``
     - ``DevWorkqueueConfigScope``
     - ``cudaDevWorkqueueConfigScope``
   * - ``cudaDriverEntryPointQueryResult``
     - ``DriverEntryPointQueryResult``
     - ``cudaDriverEntryPoint``
   * - ``cudaEglColorFormat``
     - ``EglColorFormat``
     - ``cudaEglColorFormat``
   * - ``cudaEglFrameType``
     - ``EglFrameType``
     - ``cudaEglFrameType``
   * - ``cudaEglResourceLocationFlags``
     - ``EglResourceLocationFlags``
     - ``cudaEglResourceLocation``
   * - ``cudaEmulationMantissaControl``
     - ``EmulationMantissaControl``
     - ``CUDA_EMULATION_MANTISSA_CONTROL_``
   * - ``cudaEmulationSpecialValuesSupport``
     - ``EmulationSpecialValuesSupport``
     - ``CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_``
   * - ``cudaEmulationStrategy``
     - ``EmulationStrategy``
     - ``CUDA_EMULATION_STRATEGY_``
   * - ``cudaError_t``
     - ``Error``
     - ``cuda``
   * - ``cudaExternalMemoryHandleType``
     - ``ExternalMemoryHandleType``
     - ``cudaExternalMemoryHandleType``
   * - ``cudaExternalSemaphoreHandleType``
     - ``ExternalSemaphoreHandleType``
     - ``cudaExternalSemaphoreHandleType``
   * - ``cudaFabricOpStatusInfo``
     - ``FabricOpStatusInfo``
     - ``cudaFabricOpStatusInfo``
   * - ``cudaFabricOpStatusSource``
     - ``FabricOpStatusSource``
     - ``cudaFabricOpStatusSource``
   * - ``cudaFlushGPUDirectRDMAWritesOptions``
     - ``FlushGPUDirectRDMAWritesOptions``
     - ``cudaFlushGPUDirectRDMAWritesOption``
   * - ``cudaFlushGPUDirectRDMAWritesScope``
     - ``FlushGPUDirectRDMAWritesScope``
     - ``cudaFlushGPUDirectRDMAWritesTo``
   * - ``cudaFlushGPUDirectRDMAWritesTarget``
     - ``FlushGPUDirectRDMAWritesTarget``
     - ``cudaFlushGPUDirectRDMAWritesTarget``
   * - ``cudaFuncAttribute``
     - ``FuncAttribute``
     - ``cudaFuncAttribute``
   * - ``cudaFuncCache``
     - ``FuncCache``
     - ``cudaFuncCachePrefer``
   * - ``cudaGetDriverEntryPointFlags``
     - ``GetDriverEntryPointFlags``
     - ``cudaEnable``
   * - ``cudaGLDeviceList``
     - ``GLDeviceList``
     - ``cudaGLDeviceList``
   * - ``cudaGLMapFlags``
     - ``GLMapFlags``
     - ``cudaGLMapFlags``
   * - ``cudaGPUDirectRDMAWritesOrdering``
     - ``GPUDirectRDMAWritesOrdering``
     - ``cudaGPUDirectRDMAWritesOrdering``
   * - ``cudaGraphChildGraphNodeOwnership``
     - ``GraphChildGraphNodeOwnership``
     - ``cudaGraphChildGraphOwnership``
   * - ``cudaGraphConditionalHandleFlags``
     - ``GraphConditionalHandleFlags``
     - ``cudaGraphCond``
   * - ``cudaGraphConditionalNodeType``
     - ``GraphConditionalNodeType``
     - ``cudaGraphCondType``
   * - ``cudaGraphDebugDotFlags``
     - ``GraphDebugDotFlags``
     - ``cudaGraphDebugDotFlags``
   * - ``cudaGraphDependencyType``
     - ``GraphDependencyType``
     - ``cudaGraphDependencyType``
   * - ``cudaGraphExecUpdateResult``
     - ``GraphExecUpdateResult``
     - ``cudaGraphExecUpdate``
   * - ``cudaGraphicsCubeFace``
     - ``GraphicsCubeFace``
     - ``cudaGraphicsCubeFace``
   * - ``cudaGraphicsMapFlags``
     - ``GraphicsMapFlags``
     - ``cudaGraphicsMapFlags``
   * - ``cudaGraphicsRegisterFlags``
     - ``GraphicsRegisterFlags``
     - ``cudaGraphicsRegisterFlags``
   * - ``cudaGraphInstantiateFlags``
     - ``GraphInstantiateFlags``
     - ``cudaGraphInstantiateFlag``
   * - ``cudaGraphInstantiateResult``
     - ``GraphInstantiateResult``
     - ``cudaGraphInstantiate``
   * - ``cudaGraphKernelNodeField``
     - ``GraphKernelNodeField``
     - ``cudaGraphKernelNodeField``
   * - ``cudaGraphMemAttributeType``
     - ``GraphMemAttributeType``
     - ``cudaGraphMemAttr``
   * - ``cudaGraphNodeType``
     - ``GraphNodeType``
     - ``cudaGraphNodeType``
   * - ``cudaGraphRecaptureStatus``
     - ``GraphRecaptureStatus``
     - ``cudaGraphRecapture``
   * - ``cudaHostTaskSyncMode``
     - ``HostTaskSyncMode``
     - ``cudaHostTask``
   * - ``cudaJit_CacheMode``
     - ``JitCacheMode``
     - ``cudaJitCacheOption``
   * - ``cudaJit_Fallback``
     - ``JitFallback``
     - ``cudaPrefer``
   * - ``cudaJitOption``
     - ``JitOption``
     - ``cudaJit``
   * - ``cudaKernelFunctionType``
     - ``KernelFunctionType``
     - ``cudaKernelFunctionType``
   * - ``cudaKernelNodeAttrID``
     - ``KernelNodeAttrID``
     - ``cudaLaunchAttribute``
   * - ``cudaLaunchAttributeID``
     - ``LaunchAttributeID``
     - ``cudaLaunchAttribute``
   * - ``cudaLaunchAttributePortableClusterMode``
     - ``LaunchAttributePortableClusterMode``
     - ``cudaLaunchPortableClusterMode``
   * - ``cudaLaunchMemSyncDomain``
     - ``LaunchMemSyncDomain``
     - ``cudaLaunchMemSyncDomain``
   * - ``cudaLibraryOption``
     - ``LibraryOption``
     - ``cudaLibrary``
   * - ``cudaLimit``
     - ``Limit``
     - ``cudaLimit``
   * - ``cudaLogLevel``
     - ``LogLevel``
     - ``cudaLogLevel``
   * - ``cudaMemAccessFlags``
     - ``MemAccessFlags``
     - ``cudaMemAccessFlagsProt``
   * - ``cudaMemAllocationHandleType``
     - ``MemAllocationHandleType``
     - ``cudaMemHandleType``
   * - ``cudaMemAllocationType``
     - ``MemAllocationType``
     - ``cudaMemAllocationType``
   * - ``cudaMemcpy3DOperandType``
     - ``MemCpy3dOperandType``
     - ``cudaMemcpyOperandType``
   * - ``cudaMemcpyFlags``
     - ``MemCpyFlags``
     - ``cudaMemcpyFlag``
   * - ``cudaMemcpyKind``
     - ``MemCpyKind``
     - ``cudaMemcpy``
   * - ``cudaMemcpySrcAccessOrder``
     - ``MemCpySrcAccessOrder``
     - ``cudaMemcpySrcAccessOrder``
   * - ``cudaMemLocationType``
     - ``MemLocationType``
     - ``cudaMemLocationType``
   * - ``cudaMemoryAdvise``
     - ``MemoryAdvise``
     - ``cudaMemAdvise``
   * - ``cudaMemoryType``
     - ``MemoryType``
     - ``cudaMemoryType``
   * - ``cudaMemPoolAttr``
     - ``MemPoolAttr``
     - ``cudaMemPoolAttr``
   * - ``cudaMemRangeAttribute``
     - ``MemRangeAttribute``
     - ``cudaMemRangeAttribute``
   * - ``cudaResourceType``
     - ``ResourceType``
     - ``cudaResourceType``
   * - ``cudaResourceViewFormat``
     - ``ResourceViewFormat``
     - ``cudaResViewFormat``
   * - ``cudaRoundMode``
     - ``RoundMode``
     - ``cudaRound``
   * - ``cudaSharedCarveout``
     - ``SharedCarveout``
     - ``cudaSharedmemCarveout``
   * - ``cudaSharedMemConfig``
     - ``SharedMemConfig``
     - ``cudaSharedMemBankSize``
   * - ``cudaSharedMemoryMode``
     - ``SharedMemoryMode``
     - ``cudaSharedMemoryMode``
   * - ``cudaStreamAttrID``
     - ``StreamAttrID``
     - ``cudaLaunchAttribute``
   * - ``cudaStreamCaptureMode``
     - ``StreamCaptureMode``
     - ``cudaStreamCaptureMode``
   * - ``cudaStreamCaptureStatus``
     - ``StreamCaptureStatus``
     - ``cudaStreamCaptureStatus``
   * - ``cudaStreamUpdateCaptureDependenciesFlags``
     - ``StreamUpdateCaptureDependenciesFlags``
     - ``cudaStream``
   * - ``cudaSurfaceBoundaryMode``
     - ``SurfaceBoundaryMode``
     - ``cudaBoundaryMode``
   * - ``cudaSurfaceFormatMode``
     - ``SurfaceFormatMode``
     - ``cudaFormatMode``
   * - ``cudaSynchronizationPolicy``
     - ``SynchronizationPolicy``
     - ``cudaSyncPolicy``
   * - ``cudaTextureAddressMode``
     - ``TextureAddressMode``
     - ``cudaAddressMode``
   * - ``cudaTextureFilterMode``
     - ``TextureFilterMode``
     - ``cudaFilterMode``
   * - ``cudaTextureReadMode``
     - ``TextureReadMode``
     - ``cudaReadMode``
   * - ``cudaUserObjectFlags``
     - ``UserObjectFlags``
     - ``cudaUserObject``
   * - ``cudaUserObjectRetainFlags``
     - ``UserObjectRetainFlags``
     - ``cudaGraphUserObject``
   * - *(module constants ``cudaArray*``)*
     - ``ArrayFlags``
     - ``cudaArray``
   * - *(module constants ``cudaArraySparsePropertiesSingleMipTail``)*
     - ``ArraySparsePropertiesFlags``
     - ``cudaArraySparseProperties``
   * - *(module constants ``cudaCpuDeviceId``, ``cudaInvalidDeviceId``)*
     - ``SpecialDevice``
     - ``cuda`` and the ``DeviceId`` suffix
   * - *(module constants ``cudaDevice*``)*
     - ``DeviceFlags``
     - ``cudaDevice``
   * - *(module constants ``cudaEvent*``)*
     - ``EventFlags``
     - ``cudaEvent``
   * - *(module constants ``cudaEventRecordDefault``, ``cudaEventRecordExternal``)*
     - ``EventRecordFlags``
     - ``cudaEventRecord``
   * - *(module constants ``cudaEventWaitDefault``, ``cudaEventWaitExternal``)*
     - ``EventWaitFlags``
     - ``cudaEventWait``
   * - *(module constants ``cudaExternalMemoryDedicated``)*
     - ``ExternalMemoryFlags``
     - ``cudaExternalMemory``
   * - *(module constants ``cudaExternalSemaphoreSignalSkipNvSciBufMemSync``)*
     - ``ExternalSemaphoreSignalFlags``
     - ``cudaExternalSemaphoreSignal``
   * - *(module constants ``cudaExternalSemaphoreWaitSkipNvSciBufMemSync``)*
     - ``ExternalSemaphoreWaitFlags``
     - ``cudaExternalSemaphoreWait``
   * - *(module constants ``cudaGraphKernelNodePortDefault``, ``cudaGraphKernelNodePortLaunchCompletion``, ``cudaGraphKernelNodePortProgrammatic``)*
     - ``GraphKernelNodePort``
     - ``cudaGraphKernelNodePort``
   * - *(module constants ``cudaHostAlloc*``)*
     - ``HostAllocFlags``
     - ``cudaHostAlloc``
   * - *(module constants ``cudaHostRegister*``)*
     - ``HostRegisterFlags``
     - ``cudaHostRegister``
   * - *(module constants ``cudaInitDeviceFlagsAreValid``)*
     - ``InitDeviceFlags``
     - ``cudaInitDevice``
   * - *(module constants ``cudaIpcMemLazyEnablePeerAccess``)*
     - ``IpcMemFlags``
     - ``cudaIpcMem``
   * - *(module constants ``cudaKernelNodeAttribute*``)*
     - ``KernelNodeAttrID``
     - ``cudaKernelNodeAttribute``
   * - *(module constants ``cudaMemAttachGlobal``, ``cudaMemAttachHost``, ``cudaMemAttachSingle``)*
     - ``MemAttachFlags``
     - ``cudaMemAttach``
   * - *(module constants ``cudaMemPoolCreateUsageHwDecompress``)*
     - ``MemPoolCreateUsage``
     - ``cudaMemPoolCreateUsage``
   * - *(module constants ``cudaNvSciSyncAttrSignal``, ``cudaNvSciSyncAttrWait``)*
     - ``NvSciSyncAttr``
     - ``cudaNvSciSyncAttr``
   * - *(module constants ``cudaOccupancyDefault``, ``cudaOccupancyDisableCachingOverride``)*
     - ``OccupancyFlags``
     - ``cudaOccupancy``
   * - *(module constants ``cudaPeerAccessDefault``)*
     - ``PeerAccessFlags``
     - ``cudaPeerAccess``
   * - *(module constants ``cudaStreamAttribute*``)*
     - ``StreamAttrID``
     - ``cudaStreamAttribute``
   * - *(module constants ``cudaStreamDefault``, ``cudaStreamNonBlocking``)*
     - ``StreamFlags``
     - ``cudaStream``
   * - *(module constants ``cudaStreamLegacy``, ``cudaStreamPerThread``)*
     - ``SpecialStream``
     - ``cudaStream``
   * - *(module constants ``cudaSurface*``)*
     - ``SurfaceType``
     - ``cudaSurface``
   * - *(module constants ``cudaTexture*``)*
     - ``TextureType``
     - ``cudaTexture``

.. rubric:: ``cudaMemPoolAttr`` -> ``MemPoolAttr``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy
     - New
   * - ``cudaMemPoolReuseFollowEventDependencies``
     - ``REUSE_FOLLOW_EVENT_DEPENDENCIES``
   * - ``cudaMemPoolReuseAllowOpportunistic``
     - ``REUSE_ALLOW_OPPORTUNISTIC``
   * - ``cudaMemPoolReuseAllowInternalDependencies``
     - ``REUSE_ALLOW_INTERNAL_DEPENDENCIES``

.. rubric:: *(module constants)* -> ``DeviceFlags``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy
     - New
   * - ``cudaDeviceBlockingSync``
     - ``SCHEDULE_BLOCKING_SYNC``

.. rubric:: *(module constants)* -> ``SurfaceType``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy
     - New
   * - ``cudaSurfaceTypeCubemap``
     - ``CUBEMAP``
   * - ``cudaSurfaceTypeCubemapLayered``
     - ``CUBEMAP_LAYERED``

.. rubric:: *(module constants)* -> ``TextureType``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy
     - New
   * - ``cudaTextureTypeCubemap``
     - ``CUBEMAP``
   * - ``cudaTextureTypeCubemapLayered``
     - ``CUBEMAP_LAYERED``

NVRTC
=====

The ``cuda.bindings._v2.nvrtc`` module replaces ``cuda.bindings.nvrtc``.

Functions
---------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Legacy
     - New
     - Notes
   * - ``nvrtcVersion``
     - ``version``
     - Returns ``(major, minor)`` as a tuple.
   * - ``nvrtcGetNumSupportedArchs``
     - ``get_num_supported_archs``
     -
   * - ``nvrtcGetSupportedArchs``
     - ``get_supported_archs``
     - Returns the sorted architectures as an integer array (legacy returned a ``list[int]``).
   * - ``nvrtcCreateProgram``
     - ``create_program``
     - Parameter ``numHeaders`` removed (the number of headers is taken from ``headers``). ``headers`` and ``include_names`` default to ``None``. Returns the program handle as an ``int``.
   * - ``nvrtcDestroyProgram``
     - ``destroy_program``
     -
   * - ``nvrtcCompileProgram``
     - ``compile_program``
     - Parameter ``numOptions`` removed (taken from ``options``). ``options`` defaults to ``None``.
   * - ``nvrtcGetPTXSize``
     - ``get_ptx_size``
     -
   * - ``nvrtcGetPTX``
     - ``get_ptx``
     - Parameter ``ptx`` (a caller-allocated buffer) removed. Returns the result as ``bytes``.
   * - ``nvrtcGetCUBINSize``
     - ``get_cubin_size``
     -
   * - ``nvrtcGetCUBIN``
     - ``get_cubin``
     - Parameter ``cubin`` (a caller-allocated buffer) removed. Returns the result as ``bytes``.
   * - ``nvrtcGetLTOIRSize``
     - ``get_ltoir_size``
     -
   * - ``nvrtcGetLTOIR``
     - ``get_ltoir``
     - Parameter ``LTOIR`` (a caller-allocated buffer) removed. Returns the result as ``bytes``.
   * - ``nvrtcGetOptiXIRSize``
     - ``get_optix_ir_size``
     -
   * - ``nvrtcGetOptiXIR``
     - ``get_optix_ir``
     - Parameter ``optixir`` (a caller-allocated buffer) removed. Returns the result as ``bytes``.
   * - ``nvrtcGetTileIRSize``
     - ``get_tile_ir_size``
     -
   * - ``nvrtcGetTileIR``
     - ``get_tile_ir``
     - Parameter ``TileIR`` (a caller-allocated buffer) removed. Returns the result as ``bytes``.
   * - ``nvrtcGetProgramLogSize``
     - ``get_program_log_size``
     -
   * - ``nvrtcGetProgramLog``
     - ``get_program_log``
     - Parameter ``log`` (a caller-allocated buffer) removed. Returns the result as ``bytes``.
   * - ``nvrtcAddNameExpression``
     - ``add_name_expression``
     -
   * - ``nvrtcGetLoweredName``
     - ``get_lowered_name``
     - Returns the lowered name as ``bytes``.
   * - ``nvrtcSetFlowCallback``
     - ``set_flow_callback``
     - ``callback`` and ``payload`` are plain integers (a C function pointer and an opaque pointer).
   * - ``nvrtcGetPCHHeapSize``
     - ``get_pch_heap_size``
     -
   * - ``nvrtcSetPCHHeapSize``
     - ``set_pch_heap_size``
     -
   * - ``nvrtcGetPCHCreateStatus``
     - ``get_pch_create_status``
     - Returns the status as an ``int`` holding a ``Result`` value (for example ``Result.ERROR_NO_PCH_CREATE_ATTEMPTED``) instead of a result code.
   * - ``nvrtcGetPCHHeapSizeRequired``
     - ``get_pch_heap_size_required``
     -
   * - ``nvrtcInstallBundledHeaders``
     - ``install_bundled_headers``
     - ``flags`` takes ``InstallHeadersFlag`` values. Returns the optional error message as ``bytes``, empty (``b""``) when there is none.
   * - ``nvrtcGetBundledHeadersInfo``
     - ``get_bundled_headers_info``
     - Returns ``(BundledHeadersInfo, error_log)`` as a tuple, with ``error_log`` empty (``b""``) when there is no error message.
   * - ``nvrtcRemoveBundledHeaders``
     - ``remove_bundled_headers``
     - Returns the optional error message as ``bytes``, empty (``b""``) when there is none.
   * - ``nvrtcGetErrorString``
     - ``get_error_string``
     - Takes the result code as an ``int``. Returns ``str`` (legacy returned ``bytes``).

Classes
-------

.. rubric:: ``nvrtcBundledHeadersInfo`` -> ``BundledHeadersInfo``

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy member
     - New member
   * - ``compressedSize``
     - ``compressed_size``
   * - ``cudaVersionMajor``
     - ``cuda_version_major``
   * - ``cudaVersionMinor``
     - ``cuda_version_minor``
   * - ``numFiles``
     - ``num_files``
   * - ``uncompressedSize``
     - ``uncompressed_size``
   * - ``getPtr()``
     - ``.ptr``

.. rubric:: ``nvrtcProgram`` (removed)

Programs are plain ``int`` handles.

Enumerations
------------

Members lose the prefix shown in the *Prefix removed* column. No members changed in any other way. ``NVRTC_SUCCESS`` becomes ``Result.SUCCESS`` and ``NVRTC_ERROR_OUT_OF_MEMORY`` becomes ``Result.ERROR_OUT_OF_MEMORY``. The installation flags were plain module-level constants in the legacy module and are now members of the ``InstallHeadersFlag`` enumeration.

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - Legacy
     - New
     - Prefix removed
   * - ``nvrtcResult``
     - ``Result``
     - ``NVRTC_``
   * - ``NVRTC_INSTALL_HEADERS_*`` (module constants)
     - ``InstallHeadersFlag``
     - ``NVRTC_INSTALL_HEADERS_``
