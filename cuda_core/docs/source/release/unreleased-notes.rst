.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

New features
------------

- Added ``nvvm_latest`` to :class:`ProgramOptions` and :class:`LinkerOptions`
  (CUDA 13.5+ ``-nvvm-latest``) to opt into the modern LLVM-based NVVM backend
  on pre-Blackwell architectures (``sm < 100``).
  (`#3908 <https://github.com/NVIDIA/cuda-python/issues/3908>`__)

- Added ``ObjectCodeFormatType.ANY`` and :meth:`ObjectCode.from_any` to pass
  ``NVJITLINK_INPUT_ANY`` inputs to :class:`Linker` (nvJitLink 12.4+), and
  added :meth:`Linker.backend_version` to query the active linking backend's
  ``(major, minor)`` version.

- Added CUDA Tile IR support: ``ObjectCodeFormatType.TILEIR``,
  :meth:`ObjectCode.from_tileir`, ``Program.compile("tileir")`` (via
  ``nvrtcGetTileIR``, CUDA 13.3+), and NVRTC Tile options (``enable_tile``,
  ``tile_only``, ``simt_only``, ``tile_as_default_execution_space``,
  ``diagnose_implicit_tile_var``, ``tile_preview``).
  (`#1322 <https://github.com/NVIDIA/cuda-python/issues/1322>`__,
  `#1434 <https://github.com/NVIDIA/cuda-python/issues/1434>`__)

- Added :attr:`ProgramOptions.ptx_version_target` (libNVVM
  ``-ptx-version-target``, CUDA 13.4+), :attr:`LinkerOptions.ofast_compile`
  (nvJitLink ``-Ofc``, forwarded from :class:`ProgramOptions` on PTX inputs),
  PTX forwarding of :attr:`ProgramOptions.device_code_optimize`, and new NVRTC
  options ``warning_as_error``, ``wreorder``, ``wconversion``, ``fmax_errors``,
  ``fno_signed_zeros``, ``ffinite_math_only``, and ``utf8``.
  (`#2368 <https://github.com/NVIDIA/cuda-python/issues/2368>`__)

- Added the ``KernelAttributes.virtual_arch`` and ``KernelAttributes.binary_arch``
  properties. ``virtual_arch`` is the virtual architecture the kernel's PTX was
  generated for (the ``.target`` directive, for example ``86`` for
  ``.target sm_86``), and ``binary_arch`` is the architecture of the binary
  code loaded for the device. Neither is the PTX ISA version given by the
  ``.version`` directive, which the CUDA driver does not expose.
  (`#627 <https://github.com/NVIDIA/cuda-python/issues/627>`__)

Deprecations
------------

- ``KernelAttributes.ptx_version`` and ``KernelAttributes.binary_version`` are
  deprecated in favor of ``KernelAttributes.virtual_arch`` and
  ``KernelAttributes.binary_arch``, which return the same values. Accessing the
  old names emits a :class:`DeprecationWarning`; they will be removed in
  ``cuda.core`` 2.0.0.
  (`#627 <https://github.com/NVIDIA/cuda-python/issues/627>`__)

- Passing a foreign ``__cuda_stream__`` object directly to :meth:`Stream.wait`
  is deprecated. Wrap it once with :meth:`Device.create_stream` and pass the
  resulting :class:`Stream` to ``wait()``.

Fixes and enhancements
----------------------

- :attr:`ProgramOptions.use_bundled_headers` now installs NVRTC bundled headers
  into a versioned ``nvrtc-bundled-headers/<major>.<minor>`` subdirectory so
  upgrading NVRTC across minor releases no longer fails with a header version
  mismatch.

- :meth:`LinkerOptions` on the CUDA driver (``cuLink*``) fallback backend now
  raises ``ValueError`` for ``no_cache=True`` instead of setting
  ``CU_JIT_CACHE_MODE`` (which controls GPU L1 load caching rather than the JIT
  disk cache).

- :meth:`Program.compile` now forwards linker info and error logs to ``logs``
  for ``code_type="ptx"``, and :attr:`ProgramOptions.time` is coerced to
  ``bool`` when translated to :class:`LinkerOptions`.

- NVVM program cache keys now include ``nvvm.llvm_version("compute_100")`` when
  available (CUDA 13.1+), invalidating cached artifacts across LLVM backend
  upgrades where ``nvvm.version()`` and ``nvvm.ir_version()`` remain unchanged.

- Threads that share a :class:`LaunchConfig` with a launch attribute, such as
  ``cluster`` or ``priority``, no longer corrupt the heap on free-threaded
  Python. Each :func:`launch` and cluster occupancy query rebuilt an attribute
  array stored on the config, so concurrent calls could crash or fail with
  ``CUDA_ERROR_INVALID_VALUE``.
  (`#3804 <https://github.com/NVIDIA/cuda-python/issues/3804>`__)

- :class:`LinkerOptions` fields now behave as documented. ``time=False`` and
  ``optimize_unused_variables=False`` no longer enable those flags, and
  ``time=False`` no longer raises with the driver backend. ``kernels_used``
  and ``variables_used`` accept tuples, which were ignored. ``name=None`` falls
  back to the default name instead of raising ``AttributeError``.
  (`#2582 <https://github.com/NVIDIA/cuda-python/pull/2582>`__)

- ``EventData.device`` now returns the device from the NVML event payload,
  instead of raising ``AttributeError`` because it read the wrong bindings field.

- :meth:`graph.GraphDefinition.clone` creates an independent copy of a graph
  definition, including its nested child graphs. The source and clone retain
  referenced resources independently. Use :meth:`graph.GraphDefinition.find_node`
  on the clone to look up the counterpart of a source node. CUDA rejects
  cloning graphs with allocation, free, or conditional nodes.
  (`#3461 <https://github.com/NVIDIA/cuda-python/pull/3461>`__)

- ``StridedMemoryView`` now verifies the actual Tensor type before using the
  PyTorch native bridge. Protocol adapters with a ``torch``-prefixed module
  name and a ``data_ptr`` attribute now use their declared data exchange
  protocol instead of failing or being passed to the native Tensor interface.

- Kernels, :meth:`Buffer.fill` and asynchronous copies now work on
  :class:`PinnedMemoryResource` buffers on every device that supports the
  pool's kind of host memory pool, as on ``cudaMallocHost`` memory. In
  ``cuda.core`` 1.3.0, only the device that was current when the resource
  was created could access its buffers. A process that imported the pool,
  through :meth:`PinnedMemoryResource.from_allocation_handle` or by
  unpickling, granted no device access at all, because pool access is per
  process. There, kernels failed with ``CUDA_ERROR_ILLEGAL_ADDRESS``,
  ``fill`` failed with ``CUDA_ERROR_INVALID_VALUE``, and copies silently
  blocked the host until earlier work on the stream completed. The creating
  and the importing process now both grant read and write access to every
  supporting device.
  (`#3415 <https://github.com/NVIDIA/cuda-python/issues/3415>`__,
  `#3501 <https://github.com/NVIDIA/cuda-python/issues/3501>`__)

- Repeat imports of a memory pool in one process, for example passing a raw
  file descriptor to :meth:`PinnedMemoryResource.from_allocation_handle`
  twice, now share one owner, which releases the pool with the last of them.
  Closing one import no longer removes device access to a pinned pool from
  the others, or emits a ``CUDAWarning`` from ``cuMemPoolDestroy`` for a
  device pool while a buffer imported through another is alive. An import
  that overlaps the release of the last one waits for it, and concurrent
  imports of one allocation handle return the same resource instead of
  raising an internal error.
  (`#3510 <https://github.com/NVIDIA/cuda-python/issues/3510>`__)

- :meth:`DeviceMemoryResource.from_allocation_handle` takes the pool's owning
  device in the importing process, not the device that will access the memory.
  It raises ``ValueError`` if the supplied ``device_id`` differs from the
  device of an already registered resource, or from the device the driver
  reports for a pool with a plain device location. It raises ``RuntimeError``
  if the driver reports that the owner is not visible. The driver check needs
  a CUDA 13 build of ``cuda.core`` and a 13.2 or later driver.
  (`#3510 <https://github.com/NVIDIA/cuda-python/issues/3510>`__,
  `#3615 <https://github.com/NVIDIA/cuda-python/issues/3615>`__)

- :meth:`DeviceMemoryResource.from_allocation_handle` now raises
  ``TypeError`` for the allocation handle of a host memory pool, and
  :meth:`PinnedMemoryResource.from_allocation_handle` for the handle of a
  device memory pool. Unless the memory resource was already registered in
  the importing process, for example by unpickling it, the import used to
  succeed and return a resource that misreported ``device_id``,
  ``is_host_accessible`` and ``is_device_accessible``. Code that imported a
  pool with the class of the other pool kind must now use the exporting
  resource's class. An imported :class:`PinnedMemoryResource` now also
  reports the pool's NUMA node as ``numa_id`` instead of 0. The check and
  the ``numa_id`` lookup need a CUDA 13 build of ``cuda.core`` and a 13.2 or
  later driver; with a CUDA 12 build or an older driver, imports behave as
  before.
  (`#3502 <https://github.com/NVIDIA/cuda-python/issues/3502>`__)

- An imported :class:`PinnedMemoryResource` reports the exporting resource's
  NUMA node as ``numa_id`` also with a CUDA 12 build of ``cuda.core`` or a
  driver before 13.2, where the pool's node cannot be queried. Unpickling a
  resource now carries the node, and
  :meth:`PinnedMemoryResource.from_allocation_handle` accepts an optional
  ``numa_id`` argument for a raw allocation handle. If the handle's resource is
  already registered in the process with an unknown node, the argument becomes
  its node. ``from_allocation_handle`` raises ``TypeError`` for a ``numa_id``
  that is not an integer, and ``ValueError`` for a negative or too large one
  or one that differs from the pool's known node. When the node can be neither queried nor taken from the
  argument, :attr:`PinnedMemoryResource.numa_id` now raises ``RuntimeError``
  instead of returning 0, which was not known to be the pool's node.
  (`#3508 <https://github.com/NVIDIA/cuda-python/issues/3508>`__)

- A :class:`Context`, :class:`Stream` or :class:`Event` no longer fails with
  ``CUDA_ERROR_CONTEXT_IS_DESTROYED`` after other threads that used the same
  device exit. Each thread that called :meth:`Device.set_current` retained
  the primary context separately, and a thread's exit could leave later
  lookups, such as :meth:`Stream.from_handle` or recording an event on
  :attr:`Device.default_stream`, with a :class:`Context` that held no
  retain. Once the last retaining thread exited, the driver destroyed the
  primary context while the application still used it. All threads now
  share one retain per primary context, which ``cuda.core`` keeps until the
  process exits. A primary context therefore stays active after the threads
  and objects that used it are gone, where it used to be released. A context
  that ``cuda.core`` did not retain, for example one made current by another
  library, stays valid only as long as that library keeps it alive.
  (`#3533 <https://github.com/NVIDIA/cuda-python/issues/3533>`__)

- :meth:`Device.create_context` no longer returns a destroyed context with
  ``is_green == False`` when the driver reuses the address of a context that
  ``cuda.core`` saw earlier but did not create, for example as the previous
  context returned by :meth:`Device.set_current`.
  (`#3533 <https://github.com/NVIDIA/cuda-python/issues/3533>`__)

- :meth:`Context.close` on one thread no longer destroys a green context that
  is still bound to a :class:`Device` on another thread.
  :meth:`Device.set_current` now keeps a reference to the bound context on
  that :class:`Device`. Switching to another device does not release the
  first device's bound context. Calling :meth:`Device.set_current` with a
  different context for the same device replaces that device's reference.
  (`#3534 <https://github.com/NVIDIA/cuda-python/issues/3534>`__)

- :meth:`Context.close` no longer raises ``RuntimeError`` when the context is
  current on the calling thread. It now behaves the same on every thread: it
  releases only the wrapper's reference. Making a context current by other
  means, such as ``cuCtxSetCurrent`` or another library, does not by itself
  make ``cuda.core`` keep it alive. Make sure the context is no longer current
  on any thread before releasing its last reference. The check used to catch
  this mistake only on the calling thread.
  Code that expected the ``RuntimeError`` must be updated.
  (`#3721 <https://github.com/NVIDIA/cuda-python/pull/3721>`__)

- A :class:`~utils.StridedMemoryView` created from a DLPack producer now
  releases the producer's memory when the view is collected as part of a
  reference cycle, for example when a caught exception keeps the frame that
  holds the view alive. The memory used to leak.
  (`#3802 <https://github.com/NVIDIA/cuda-python/issues/3802>`__)

- Closing a memory pool resource (:class:`DeviceMemoryResource`,
  :class:`PinnedMemoryResource`, or :class:`ManagedMemoryResource`) while
  another thread uses it no longer crashes the process under free-threaded
  Python. Racing calls now either run against a co-owned pool handle or raise
  ``RuntimeError`` once the resource is closed.
  (`#3554 <https://github.com/NVIDIA/cuda-python/issues/3554>`__)

- On Windows, :meth:`Device.create_context` now raises :class:`CUDAError`
  with the sticky error, such as ``CUDA_ERROR_ILLEGAL_ADDRESS``, when the
  device's primary context has hit an unrecoverable error. It used to crash
  the process with an access violation inside the CUDA driver.
  (`#3888 <https://github.com/NVIDIA/cuda-python/issues/3888>`__)

Known issues
------------

- :attr:`system.Device.compute_running_processes` can raise ``InsufficientSizeError``
  when a process starts on the device while the property is being read. This is
  a bug in ``cuda.bindings``. With CUDA 13, upgrade ``cuda.bindings`` to 13.6 or
  later to resolve it. With CUDA 12, upgrade to the next ``cuda.bindings`` 12.9.x
  release, because ``cuda.core`` requires ``cuda.bindings`` of the same CUDA major
  version as its own build.
  (`#3801 <https://github.com/NVIDIA/cuda-python/issues/3801>`__)
