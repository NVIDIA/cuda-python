.. SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

Overview
========

What is ``cuda.core``?
----------------------

``cuda.core`` provides a Pythonic interface to the CUDA runtime and other functionality,
including:

- Compiling and launching CUDA kernels
- Asynchronous concurrent execution with CUDA graphs, streams and events
- Coordinating work across multiple CUDA devices
- Allocating, transferring, and managing device memory
- Runtime linking of device code with Link-Time Optimization (LTO)
- and much more!

Rather than providing 1:1 equivalents of the CUDA driver and runtime APIs
(for that, see `cuda.bindings <https://nvidia.github.io/cuda-python/cuda-bindings/latest/>`_), ``cuda.core`` provides high-level constructs such as:

- :class:`Device` class for GPU device operations and context management.
- :class:`Buffer` and :class:`MemoryResource` classes for memory allocation and management.
- :class:`Program` for JIT compilation of CUDA kernels.
- :class:`graph.GraphBuilder` for building and executing CUDA graphs.
- :class:`Stream` and :class:`Event` for asynchronous execution and timing.

.. note::

   ``cuda.core`` is named for the *core* software functionality of the CUDA platform
   (devices, streams, events, memory management, compilation, and launching), not GPU
   hardware "CUDA cores". It does not expose or directly schedule work on individual
   hardware CUDA cores.

Example: Compiling and Launching a CUDA kernel
----------------------------------------------

To get a taste for ``cuda.core``, let's walk through a simple example that compiles and launches a vector addition kernel.
You can find the complete example in :sample-file:`samples/cuda_core/vectorAdd/vectorAdd.py <vectorAdd/vectorAdd.py>`
and browse the :doc:`examples page <examples>` for the rest of the shipped
workflows.

First, we define a string containing the CUDA C++ kernel. Note that this is a templated kernel:

.. code-block:: python

   # compute c = a + b
   code = """
   template<typename T>
   __global__ void vector_add(const T* A,
                              const T* B,
                              T* C,
                              size_t N) {
       const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
       for (size_t i=tid; i<N; i+=gridDim.x*blockDim.x) {
           C[i] = A[i] + B[i];
       }
   }
   """

Next, we create a :class:`Device` object
and a corresponding :class:`Stream`.
Don't forget to use :meth:`Device.set_current`!

.. code-block:: python

   import cupy as cp
   from cuda.core import Device, LaunchConfig, Program, ProgramOptions, launch

   dev = Device()
   dev.set_current()
   s = dev.create_stream()

Next, we compile the CUDA C++ kernel from earlier using the :class:`Program` class.
The result of the compilation is saved as a CUBIN.
Note the use of the ``name_expressions`` parameter to the :meth:`Program.compile` method to specify which kernel template instantiations to compile:

.. code-block:: python

   program_options = ProgramOptions(std="c++17", arch=f"sm_{dev.arch}")
   prog = Program(code, code_type="c++", options=program_options)
   mod = prog.compile("cubin", name_expressions=("vector_add<float>",))

Next, we retrieve the compiled kernel from the CUBIN and prepare the arguments and kernel configuration.
We're using `CuPy <https://cupy.dev/>`_ arrays as inputs for this example, but
you can use PyTorch tensors too (see
:sample-file:`samples/cuda_core/customPyTorchKernel/customPyTorchKernel.py <customPyTorchKernel/customPyTorchKernel.py>`
and the :doc:`examples page <examples>`).

.. code-block:: python

   ker = mod.get_kernel("vector_add<float>")

   # Prepare input/output arrays (using CuPy)
   size = 50000
   rng = cp.random.default_rng()
   a = rng.random(size, dtype=cp.float32)
   b = rng.random(size, dtype=cp.float32)
   c = cp.empty_like(a)

   # Configure launch parameters
   block = 256
   grid = (size + block - 1) // block
   config = LaunchConfig(grid=grid, block=block)

Finally, we use the :func:`launch` function to execute our kernel on the specified stream with the given configuration and arguments. Note the use of ``.data.ptr`` to get the pointer to the array data.

.. code-block:: python

   launch(s, config, ker, a.data.ptr, b.data.ptr, c.data.ptr, cp.uint64(size))
   s.sync()

This example demonstrates one of the core workflows enabled by ``cuda.core``: compiling and launching CUDA code.
Note the clean, Pythonic interface, and absence of any direct calls to the CUDA runtime/driver APIs.

Examples and Recipes
--------------------

As we mentioned before, ``cuda.core`` can do much more than just compile and
launch kernels.

Browse the :doc:`examples page <examples>` for direct links to every shipped
example, including multi-GPU workflows, CUDA graphs, memory utilities, and
interop-focused recipes.
