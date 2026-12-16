.. SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

*******************************************************
cuda-pathfinder: Utilities for locating CUDA components
*******************************************************

.. image:: https://img.shields.io/badge/NVIDIA-black?logo=nvidia
   :target: https://www.nvidia.com/
   :alt: NVIDIA

`cuda.pathfinder <https://nvidia.github.io/cuda-python/cuda-pathfinder/>`_
finds the CUDA components installed on a machine, wherever they came from:
NVIDIA wheels, conda packages, or a system-wide CUDA Toolkit. It is pure
Python, has no dependencies, and works on Linux and Windows.

It locates:

* **Dynamic libraries** (``.so``, ``.dll``), and loads them
* **Header directories**
* **Binary utilities** such as ``nvcc`` and ``nvdisasm``
* **Static libraries** and **bitcode libraries**

Example
=======

.. code-block:: python

   from cuda import pathfinder

   # Load a library. The result says where it was found.
   cudart = pathfinder.load_nvidia_dynamic_lib("cudart")
   print(cudart.abs_path, cudart.found_via)

   # Locate headers and tools. These return None when nothing is found.
   include_dir = pathfinder.find_nvidia_header_directory("cudart")
   nvcc = pathfinder.find_nvidia_binary_utility("nvcc")

   # Locate files needed to compile and link device code.
   libdevice = pathfinder.find_bitcode_lib("device")
   cudadevrt = pathfinder.find_static_lib("cudadevrt")

Installation
============

.. code-block:: bash

   pip install cuda-pathfinder

or

.. code-block:: bash

   conda install -c conda-forge cuda-pathfinder

``cuda-pathfinder`` is `CUDA Toolkit (CTK) <https://developer.nvidia.com/cuda-toolkit>`_
version-agnostic. It follows the general CUDA Toolkit support policy: the
two most recent major versions are supported simultaneously.

Links
=====

* `Documentation <https://nvidia.github.io/cuda-python/cuda-pathfinder/>`_
* `Release notes <https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/release.html>`_
* `Repository <https://github.com/NVIDIA/cuda-python/tree/main/cuda_pathfinder/>`_
* `Issue tracker <https://github.com/NVIDIA/cuda-python/issues/>`_ (select component ``cuda.pathfinder``)
