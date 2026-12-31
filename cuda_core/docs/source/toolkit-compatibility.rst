.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Compiling for the toolkit your driver supports
==============================================

``cuda.core`` compiles at run time with NVRTC from a CUDA Toolkit, but the driver that loads the result can be older than that toolkit. Compiling and loading are separate steps, so a program can compile cleanly and still fail when the module is loaded. This page keeps the two in step.

Check the driver first
----------------------

The driver sets the newest CUDA version that can run on the machine. The minimum for each major version is in the :doc:`installation page <install>`: CUDA 12 needs driver 525.60.13 or newer on Linux (527.41 on Windows), and CUDA 13 needs 580.65 or newer (580.88 on Windows).

From Python:

.. code-block:: python

   from cuda.bindings.driver import cuDriverGetVersion

   err, version = cuDriverGetVersion()
   print(f"{version // 1000}.{version % 1000 // 10}")   # for example 580.65

``nvidia-smi --query-gpu=driver_version --format=csv,noheader`` prints the same number. ``cuda.core`` also warns at import when ``cuda-bindings`` was built for a newer CUDA major version than the driver supports; ``CUDA_PYTHON_DISABLE_MAJOR_VERSION_WARNING=1`` silences that warning once the combination is deliberate.

Choose the toolkit that compiles
--------------------------------

``cuda-core[cu12]`` and ``cuda-core[cu13]`` install the CUDA Toolkit wheels, which require ``cuda-toolkit==12.*`` and ``cuda-toolkit==13.*``. When the driver is older than the newest toolkit in that series, pin the toolkit as well:

.. code-block:: console

   $ pip install "cuda-core[cu13]" "cuda-toolkit==13.0.*"

To compile with a toolkit that is already installed on the machine, use the matching ``minimal-sysctk`` extra, which installs only ``cuda-bindings``; ``cuda.core`` then finds the toolkit through ``CUDA_PATH`` or ``CUDA_HOME``:

.. code-block:: console

   $ pip install "cuda-core[minimal-sysctk13]"

``nvrtcVersion()`` reports the compiler that will be used:

.. code-block:: python

   from cuda.bindings import nvrtc

   _, major, minor = nvrtc.nvrtcVersion()
   print(f"NVRTC {major}.{minor}")

Pick the compile target
-----------------------

``ProgramOptions`` takes an ``arch``. Use ``compute_<CC>`` to produce PTX and ``sm_<CC>`` to produce a cubin. If ``arch`` is omitted, the current device's architecture is used.

.. code-block:: python

   from cuda.core import Device, Program, ProgramOptions

   source = r"""
   extern "C" __global__
   void scale(float* data, float factor, size_t n) {
       size_t i = threadIdx.x + blockIdx.x * blockDim.x;
       if (i < n)
           data[i] *= factor;
   }
   """

   dev = Device()
   dev.set_current()

   opts = ProgramOptions(arch=f"compute_{dev.arch}")
   program = Program(source, code_type="c++", options=opts)
   object_code = program.compile("ptx")

The driver compiles PTX to machine code when the module is loaded, so the PTX has to stay within the PTX ISA version that driver supports. A cubin is already machine code and has to match the GPU architecture. PTX keeps the artifact usable on GPUs of that architecture and newer; a cubin skips the load-time compilation but ties the artifact to one architecture.

Handle a load that fails
------------------------

The module is loaded the first time a kernel is taken from it, so that is where an incompatible one shows up. Catching it and naming the likely cause makes the failure easier to read:

.. code-block:: python

   try:
       kernel = object_code.get_kernel("scale")
   except Exception as error:
       raise RuntimeError(
           "Could not load the compiled kernel. The driver may be older than the "
           "CUDA Toolkit used to compile it; see 'Compiling for the toolkit your "
           "driver supports' in the installation docs."
       ) from error

If the driver cannot be updated
-------------------------------

Pin the toolkit to the version the driver supports and keep compiling with it, or compile on a machine with the newer toolkit and ship the PTX. The `CUDA Compatibility guide <https://docs.nvidia.com/deploy/cuda-compatibility/>`_ covers the supported combinations of driver, toolkit and GPU.
