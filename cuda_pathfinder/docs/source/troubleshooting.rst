.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. py:currentmodule:: cuda.pathfinder

Troubleshooting
===============

A component is not found
------------------------

Read the error message first. For dynamic, static and bitcode libraries it
names the file that was searched for and lists the directories that were
tried.

Then check, in this order:

1. **Is it installed?** A wheel such as ``cuda-toolkit[cudart]`` provides
   the runtime library only. Headers, ``nvcc`` and static libraries come from
   other wheels, conda packages or the full CUDA Toolkit.
2. **Is it for this platform?** :data:`SUPPORTED_NVIDIA_LIBNAMES` lists the
   libraries available for the current operating system and architecture.
3. **Can the search reach it?** For a system-wide CUDA Toolkit, set
   ``CUDA_PATH`` to its root (the directory that contains ``bin`` and
   ``include``) before starting Python. See :doc:`search_order` for every
   place that is tried.

The wrong copy is found
-----------------------

Print ``found_via`` to see which step found it:

.. code-block:: python

   from cuda import pathfinder

   lib = pathfinder.load_nvidia_dynamic_lib("cudart")
   print(lib.abs_path, lib.found_via)

Earlier steps win. A wheel is found before a conda package, and both are
found before a system install. ``CUDA_PATH`` does not override them. Remove
the copy you do not want, or start from an environment that does not have it.

``found_via`` is ``"was-already-loaded-from-elsewhere"``
--------------------------------------------------------

Another package loaded the library before ``cuda.pathfinder`` was asked for
it. ``cuda.pathfinder`` reuses that copy and does not search. To control
which copy is used, call :func:`load_nvidia_dynamic_lib` before importing the
other package.

A change to an environment variable has no effect
-------------------------------------------------

Lookups and the value of ``CUDA_PATH`` / ``CUDA_HOME`` are cached on first
use. Set environment variables before the first call, ideally before
starting Python.

A warning says ``CUDA_PATH`` and ``CUDA_HOME`` differ
-----------------------------------------------------

Both are set and point to different directories. ``CUDA_PATH`` is used. Unset
one of them, or make them equal.

The library loads but the headers are not found
-----------------------------------------------

Libraries and headers are searched for separately and often come from
different packages. A runtime wheel does not include headers. Install the
package that provides them, or point ``CUDA_PATH`` at a full CUDA Toolkit.

``UnsupportedArchError`` on Windows
-----------------------------------

The Python interpreter reports a Windows architecture other than x64 or
Arm64. ``cuda.pathfinder`` supports those two only.

Reporting a problem
-------------------

Open an issue in the `issue tracker
<https://github.com/NVIDIA/cuda-python/issues/>`_ and select the component
``cuda.pathfinder``. Include:

* the version: ``python -c "import cuda.pathfinder as p; print(p.__version__)"``
* the operating system and how CUDA was installed (wheels, conda, system)
* the full error message, or the ``abs_path`` and ``found_via`` that you got
* the values of ``CUDA_PATH``, ``CUDA_HOME`` and ``CONDA_PREFIX``
