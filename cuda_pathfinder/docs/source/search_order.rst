.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. py:currentmodule:: cuda.pathfinder

How the search works
====================

Every function tries a fixed list of places, in order, and stops at the first
one that has the component. The search is done separately for each component:
two libraries can come from two different places.

The places
----------

**NVIDIA wheels**
   Packages installed with ``pip``, such as ``cuda-toolkit``. They put their
   files under ``nvidia/`` in ``site-packages``.

**Conda environment**
   The active conda environment, read from the ``CONDA_PREFIX`` environment
   variable.

**Operating system loader** (dynamic libraries only)
   The normal search of ``dlopen`` on Linux (``LD_LIBRARY_PATH``, the linker
   cache) and of ``LoadLibraryExW`` on Windows (which includes ``PATH``).

**Product environment variables**
   A variable that names the install root of one product, such as
   ``CUDNN_PATH`` or ``NCCL_HOME``.

**CUDA Toolkit environment variables**
   ``CUDA_PATH``, then ``CUDA_HOME``. See :func:`get_cuda_path_or_home`. If
   both are set and differ, ``CUDA_PATH`` wins and a warning is issued.

**CUDA Toolkit root found through the loader**
   If the operating system loader can find ``cudart``, the toolkit root is
   derived from its path. This check runs in a separate Python process, so
   it does not load anything into yours.

**System install directories**
   Standard install locations for some products, such as ``/usr/include`` on
   Linux or a versioned cuDNN directory under ``Program Files`` on Windows.

The order for each kind of component
------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Component
     - Search order
   * - Dynamic libraries
     - 1. Already loaded in this process
       2. NVIDIA wheels
       3. Conda environment
       4. Operating system loader
       5. Product environment variables
       6. CUDA Toolkit environment variables
       7. ``Program Files`` (Windows, selected libraries)
       8. CUDA Toolkit root found through the loader (selected libraries,
          such as ``nvvm`` and ``cupti``)
   * - Driver libraries (``cuda``, ``nvml``)
     - 1. Already loaded in this process
       2. Operating system loader
   * - Headers
     - 1. NVIDIA wheels
       2. Conda environment
       3. Product environment variables
       4. CUDA Toolkit environment variables
       5. CUDA Toolkit root found through the loader (CUDA Toolkit headers)
       6. System install directories
   * - Binary utilities
     - 1. NVIDIA wheels
       2. Conda environment
       3. Nsight install (Windows, ``nsys`` and ``ncu`` only). The search
          for these two stops here.
       4. CUDA Toolkit environment variables
       5. CUDA Toolkit root found through the loader
   * - Static and bitcode libraries
     - 1. NVIDIA wheels
       2. Conda environment
       3. CUDA Toolkit environment variables

Each function's reference page describes its order in full detail.

``CUDA_PATH`` is a fallback, not a selector
-------------------------------------------

For dynamic libraries, ``CUDA_PATH`` is read *after* wheels, conda and the
operating system loader. Setting it does not override a copy that an earlier
step finds. To use a specific toolkit, make sure no earlier step finds
another one: for example, uninstall the wheel or leave the conda environment.

The searched places are trusted
-------------------------------

The search selects code. A dynamic library that
:func:`load_nvidia_dynamic_lib` finds is loaded into your process and runs
with the privileges of that process. The other functions return paths to
headers, libraries and utilities, which the caller then compiles, links or
runs. Make sure that only users you trust can write to the places listed
above or set the environment variables that name them. The "Security model"
page of the `cuda.core documentation
<https://nvidia.github.io/cuda-python/cuda-core/latest/>`_ states what CUDA
Python treats as trusted.

Where a component was found
---------------------------

The objects returned by :func:`load_nvidia_dynamic_lib` and the ``locate_*``
functions carry a ``found_via`` label. The ``find_*`` functions return only a
path.

.. list-table::
   :header-rows: 1

   * - ``found_via``
     - Meaning
   * - ``"was-already-loaded-from-elsewhere"``
     - Another component had already loaded the library.
   * - ``"site-packages"``
     - An NVIDIA wheel.
   * - ``"conda"``
     - The active conda environment.
   * - ``"system-search"``
     - The operating system loader.
   * - An environment variable name, such as ``"CUDNN_PATH"``
     - That product environment variable.
   * - ``"CUDA_PATH"``
     - ``CUDA_PATH`` or ``CUDA_HOME``.
   * - ``"ProgramFiles"``
     - An install directory under ``Program Files``.
   * - ``"system-ctk-root"``
     - The CUDA Toolkit root found through the loader.
   * - ``"supported_install_dir"``
     - A system install directory (headers).

Results are cached
------------------

Most lookups cache their result, per name, for the lifetime of the process:
:func:`load_nvidia_dynamic_lib`, the header lookups,
:func:`find_nvidia_binary_utility`, :func:`find_static_lib` and
:func:`find_bitcode_lib`. The value of ``CUDA_PATH`` / ``CUDA_HOME`` is
cached too. :func:`locate_static_lib` and :func:`locate_bitcode_lib` search
again on every call, but the list of wheel directories they read is cached,
so a wheel installed after the first call is not seen.

For a cached lookup, changing an environment variable or installing a
package after the first call for a name has no effect on later calls for
that name. Set up the environment before the first use of
``cuda.pathfinder``, and restart Python after installing a package.

Architecture on Windows
-----------------------

On Windows on Arm, dynamic and static libraries are chosen to match the
architecture of the Python interpreter, because they are loaded into or
linked for that process.

For a standalone Nsight install, Pathfinder chooses ``nsys`` and ``ncu`` to
match the machine architecture. These tools run as separate processes and
can use a different architecture from the Python interpreter. Pathfinder
skips the architecture check for other utilities.
