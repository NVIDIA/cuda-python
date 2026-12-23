.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.bindings

Breaking Changes
----------------

Enhancements
------------

* The struct wrappers of ``nvml`` and ``cufile`` now define ``__index__`` (in addition to ``__int__``), returning the
  address of the struct, so that they can be used wherever an integer address is expected, such as
  ``operator.index()`` and ``hex()``. ``int()`` is unchanged. Arguments that take a pointer to a struct (for
  example ``nvml.device_query_drain_state``) are now converted with ``__index__`` instead of ``int()``, so they accept
  a struct wrapper or an integer address as before, but a float or a string is now a ``TypeError``.
  Because ``bytes()`` prefers ``__index__`` over the buffer protocol, these wrappers also define ``__bytes__`` so that
  ``bytes(wrapper)`` still returns the struct's contents. ``bytearray(wrapper)`` is not covered and now treats the
  wrapper as a size, so use ``bytes(memoryview(wrapper))`` or ``bytearray(memoryview(wrapper))`` instead.

- ``from_buffer()`` on the struct wrappers of ``nvml`` and ``cufile`` now keeps the buffer export
  active for as long as the wrapper is alive, as ``memoryview`` does. Resizing the source (for example ``bytearray.append()``) while the wrapper
  exists now raises ``BufferError`` instead of leaving the wrapper with a dangling address.

Bug Fixes
---------

* Output arguments that the C function does not always write are now zero in the ``nvml``, ``cufile``,
  ``nvfatbin``, ``nvjitlink`` and ``nvvm`` bindings, and so are the elements of a returned array that the C
  function leaves unwritten. Before, they were uninitialized memory, so the value was unpredictable.

* Fixed a crash on free-threaded Python when callbacks are registered or
  unregistered from multiple threads at the same time. Access to the internal
  callback registry is now synchronized.

* NumPy arrays returned by the getters of array members of ``nvml`` struct wrappers
  (for example ``nvml.PlatformInfo_v2.ib_guid`` or ``nvml.VgpuPlacementList_v2.placement_ids``) used to alias
  memory without keeping its owner alive, so reading or writing them after the wrapper was garbage-collected or
  the member was reassigned was a use-after-free. They now keep the memory alive, so such an array stays valid
  for as long as it is referenced. In addition, an array obtained from a read-only wrapper is now read-only;
  before, it was writable. The element types and shapes, and write-through to the struct, are unchanged.
  (`Issue #3193 <https://github.com/NVIDIA/cuda-python/issues/3193>`_)

* Empty array members of ``nvml`` struct wrappers now return the same kind of object as non-empty ones.
  Previously a NULL numeric pointer member returned ``[]``, a zero-length fixed array with a size member returned a
  float64 ``numpy.array([])``, and a NULL struct-pointer member (or one of size 0) returned ``[]``. They now return an empty
  NumPy array of the element dtype, or an empty struct array wrapper. Pointer-to-pointer members are now returned as a
  ``memoryview`` of pointer-sized integers (before, a ``cython.view.array``); elements are still ``int``. Code that
  compared such a value to ``[]`` should test ``len(x) == 0`` instead.
  (`Issue #3193 <https://github.com/NVIDIA/cuda-python/issues/3193>`_)

* Wrappers of the ``nvml`` structs that point into the memory of another wrapper (a nested struct member, or
  one made with ``from_ptr(..., owner=...)``) now keep alive what backs that wrapper. Before, assigning to the
  whole parent (``parent[0] = ...``) released that memory while the nested wrapper still pointed into it, which was
  a use-after-free. Assigning a whole struct from a wrapper of the same type (``obj[0] = other``) now also keeps
  alive what the pointer members of ``other`` refer to: the buffers that were assigned to them, and the owner of
  ``other`` (for example, the object that a wrapper made with ``from_ptr(..., owner=...)`` keeps alive). Before,
  they were freed when ``other`` was, and the arrays and wrappers that read them used freed memory.
  (`Issue #3193 <https://github.com/NVIDIA/cuda-python/issues/3193>`_)

* ``nvml.value_dtype``, and so the ``ul_val`` field of the arrays of ``nvml.Value``, now has the width of the C
  ``unsigned long`` (8 bytes on Linux, 4 on Windows) that ``nvmlValue_t.ulVal`` has. Before, it was always 32 bits
  wide, so on Linux a value above 2**32 - 1 was truncated when read.
  (`Issue #3193 <https://github.com/NVIDIA/cuda-python/issues/3193>`_)

* Assigning an empty sequence to an array member of ``nvml`` structs that has a separate size (such as
  ``VgpuPlacementList_v2.placement_ids``) now sets the member to ``NULL`` with size 0. Before, it raised a
  ``ValueError``. A value that cannot be converted still raises, and leaves the member as it was.
  (`Issue #3193 <https://github.com/NVIDIA/cuda-python/issues/3193>`_)

* ``nvml.device_set_nvlink_device_low_power_threshold`` now passes its ``threshold`` argument to NVML. Before, it
  was ignored.
  (`Issue #3801 <https://github.com/NVIDIA/cuda-python/issues/3801>`_)

* ``nvml.device_get_gsp_firmware_version`` no longer overflows the stack, which crashed the process on any GPU
  running GSP firmware.
  (`Issue #3801 <https://github.com/NVIDIA/cuda-python/issues/3801>`_)

* ``nvml.device_set_hostname_v1`` now always sends a null-terminated hostname, and accepts at most 63 characters
  (it accepted 64).
  (`Issue #3801 <https://github.com/NVIDIA/cuda-python/issues/3801>`_)

* The ``nvml`` running-process getters (``device_get_compute_running_processes_v3``,
  ``device_get_graphics_running_processes_v3``, ``device_get_mps_compute_running_processes_v3``,
  ``device_get_running_process_detail_list`` and ``device_get_processes_utilization_info``) no longer raise
  ``InsufficientSizeError`` when a process starts while they are running. All but
  ``device_get_processes_utilization_info`` handle at most 1024 processes. This also fixes
  ``cuda.core.system.Device.compute_running_processes``.
  (`Issue #3801 <https://github.com/NVIDIA/cuda-python/issues/3801>`_)

* Assigning a struct-array wrapper of ``nvml`` or ``cufile`` to an element or slice of another wrapper of the
  same type (for example ``a[0] = b[0]`` or ``a[0:2] = b``) now copies its elements. Before, it raised
  ``OverflowError``, or stored the address of the wrapper in the first field if that fit. The key may be an
  integer, a NumPy integer or a slice. A source whose size does not match the destination raises ``ValueError``.

Deprecations
------------

Packaging and Source Builds
---------------------------

Documentation and Maintenance
-----------------------------

Known Issues
------------
