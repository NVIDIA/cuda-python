.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. py:currentmodule:: cuda.pathfinder

Getting started
===============

``cuda.pathfinder`` answers one question: *where is this CUDA component on
this machine?* It looks in NVIDIA wheels, conda environments and system-wide
CUDA Toolkit installs, in a fixed order, and tells you where it found the
component.

Everything is imported from ``cuda.pathfinder``:

.. code-block:: python

   from cuda import pathfinder

Load a dynamic library
----------------------

:func:`load_nvidia_dynamic_lib` finds a library, loads it into the process and
returns a :class:`LoadedDL`:

.. code-block:: python

   cudart = pathfinder.load_nvidia_dynamic_lib("cudart")
   print(cudart.abs_path)   # e.g. /usr/local/cuda/lib64/libcudart.so.13
   print(cudart.found_via)  # e.g. "system-search"

Libraries that the requested one depends on are loaded first.
:data:`SUPPORTED_NVIDIA_LIBNAMES` lists the CUDA Toolkit libraries available
on this platform. The loader also accepts driver libraries (``cuda``,
``nvml``) and libraries shipped outside the toolkit, such as ``cudnn``.

.. warning::

   Never close the returned handle. The result is cached and shared by the
   whole process.

Find headers
------------

:func:`find_nvidia_header_directory` returns the directory that holds a
library's headers, or ``None``:

.. code-block:: python

   include_dir = pathfinder.find_nvidia_header_directory("cudart")
   if include_dir is None:
       raise RuntimeError("CUDA runtime headers are not installed")

:func:`locate_nvidia_header_directory` returns a :class:`LocatedHeaderDir`
instead, which also says where the directory was found.

Find a binary utility
---------------------

:func:`find_nvidia_binary_utility` returns the path of a command-line tool,
or ``None``:

.. code-block:: python

   nvcc = pathfinder.find_nvidia_binary_utility("nvcc")

The supported names are listed in :data:`SUPPORTED_BINARY_UTILITIES`.

Find static and bitcode libraries
---------------------------------

These files are needed to compile and link device code:

.. code-block:: python

   libdevice = pathfinder.find_bitcode_lib("device")
   cudadevrt = pathfinder.find_static_lib("cudadevrt")

:func:`locate_bitcode_lib` and :func:`locate_static_lib` return an object
with the path, the file name and where it was found.

When something is not found
---------------------------

.. list-table::
   :header-rows: 1

   * - Function
     - Not found
     - Unknown name
   * - :func:`load_nvidia_dynamic_lib`
     - raises :class:`DynamicLibNotFoundError`
     - raises :class:`DynamicLibUnknownError`
   * - :func:`find_nvidia_header_directory`,
       :func:`locate_nvidia_header_directory`
     - returns ``None``
     - raises ``RuntimeError``
   * - :func:`find_nvidia_binary_utility`
     - returns ``None``
     - raises ``UnsupportedBinaryError`` (not importable from
       ``cuda.pathfinder``)
   * - :func:`find_bitcode_lib`, :func:`locate_bitcode_lib`
     - raises :class:`BitcodeLibNotFoundError`
     - raises ``ValueError``
   * - :func:`find_static_lib`, :func:`locate_static_lib`
     - raises :class:`StaticLibNotFoundError`
     - raises ``ValueError``

A library that is known but does not ship for the current platform raises
:class:`DynamicLibNotAvailableError`.

Next steps
----------

* :doc:`search_order` explains where each function looks, and in what order.
* :doc:`troubleshooting` covers the common reasons a component is not found.
