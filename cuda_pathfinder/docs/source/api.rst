.. SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. module:: cuda.pathfinder

``cuda.pathfinder`` API Reference
=================================

The ``cuda.pathfinder`` module provides utilities for loading NVIDIA dynamic libraries,
locating NVIDIA C/C++ header directories, finding CUDA binary utilities, and locating
CUDA bitcode and static libraries.

Header, binary-utility, bitcode-library, and static-library lookups return
resolved absolute paths. Symlinks and parent-directory components (``..``)
are resolved using the filesystem, so the returned path identifies the
selected component even when a configured root contains a symlink followed
by ``..``. Cached results retain the resolved path selected by the first
lookup. Public path values remain strings.

.. NOTE: The source of truth for public APIs is cuda_pathfinder/cuda/pathfinder/__init__.py.
.. Keep this documentation in sync when adding or removing exports.

.. autosummary::
   :toctree: generated/

   get_cuda_path_or_home

   SUPPORTED_NVIDIA_LIBNAMES
   load_nvidia_dynamic_lib
   LoadedDL
   DynamicLibNotFoundError
   DynamicLibUnknownError
   DynamicLibNotAvailableError
   UnsupportedArchError

   SUPPORTED_HEADERS_CTK
   find_nvidia_header_directory
   locate_nvidia_header_directory
   LocatedHeaderDir

   SUPPORTED_BINARY_UTILITIES
   find_nvidia_binary_utility

   SUPPORTED_BITCODE_LIBS
   find_bitcode_lib
   locate_bitcode_lib
   LocatedBitcodeLib
   BitcodeLibNotFoundError

   SUPPORTED_STATIC_LIBS
   find_static_lib
   locate_static_lib
   LocatedStaticLib
   StaticLibNotFoundError

Command line
------------

``python -m cuda.pathfinder`` runs every lookup above for every supported
name and prints where each component was found:

.. code-block:: console

   $ python -m cuda.pathfinder
   cuda.pathfinder 1.10.0
   Python 3.13.1 (linux, x86_64)

   Environment
     CUDA_PATH     /usr/local/cuda
     CUDA_HOME     (not set)
     CONDA_PREFIX  (not set)

   Dynamic libraries
     cudart  system-search  /usr/local/cuda/lib64/libcudart.so.13
     cudnn   not found
     ...

   Found 60 of 101 components.

Include this output when reporting a problem.

A lookup that fails for another reason, such as a library that is found but
cannot be loaded, is shown as ``error`` with the reason, and the report
continues.

Pass ``-v`` to also print why a component was not found. The reason can list
the files in the directories that were searched, so review the ``-v`` output
before sharing it.

The command loads every dynamic library it finds into its own process, as
:func:`load_nvidia_dynamic_lib` does.
