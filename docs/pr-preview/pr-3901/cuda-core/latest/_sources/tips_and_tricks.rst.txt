.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

Tips and Tricks
===============

This page collects practical tips, runtime behaviors, and usage patterns for
working effectively with ``cuda.core``.

Operations that do not require an active CUDA context
-----------------------------------------------------

Many ``cuda.core`` operations do not require an active CUDA context on the
calling thread (that is, you do not need to call :meth:`Device.set_current`
first).

Operations requiring only CUDA initialization (``cuInit(0)``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Device enumeration and property queries only require the CUDA driver to be
initialized via ``cuInit(0)``, which ``cuda.core`` handles internally without
creating or activating a CUDA context:

.. code-block:: python

   from cuda.core import Device

   # Calls cuInit(0) internally without creating or activating a CUDA context
   devices = Device.get_all_devices()
   dev = Device(0)
   name = dev.name
   cc = dev.compute_capability
   props = dev.properties

Operations requiring no CUDA initialization or GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some operations do not require ``cuInit(0)``, a CUDA driver, or a GPU to be
present, provided the necessary options are passed explicitly. For example,
offline JIT compilation to ``"cubin"`` with :class:`Program` works without a
GPU or CUDA driver when ``arch`` is set in :class:`ProgramOptions` (if
``arch`` is omitted, :class:`ProgramOptions` queries ``Device().arch``, which
initializes CUDA):

.. code-block:: python

   from cuda.core import Program, ProgramOptions

   code = """
   extern "C" __global__ void noop() {}
   """

   # Works without cuInit(0), a CUDA driver, or a GPU when arch is specified
   options = ProgramOptions(arch="sm_80")
   prog = Program(code, code_type="c++", options=options)
   obj = prog.compile("cubin")

Launching kernels from the compiled :class:`ObjectCode` still requires an
initialized device.

Context stack management
------------------------

When used on its own, ``cuda.core`` keeps each host thread's CUDA context stack
size at **0 or 1**. Before :meth:`Device.set_current` is called on a thread,
the stack is empty (size 0). Each call to :meth:`Device.set_current` invokes
``cuCtxSetCurrent``, which binds the context on an empty stack or replaces the
top entry in place rather than pushing a new one:

.. code-block:: python

   from cuda.core import Device

   dev0, dev1 = Device(0), Device(1)  # stack size: 0
   dev0.set_current()                 # stack size: 1 ([dev0])
   dev1.set_current()                 # stack size: 1 ([dev1], replaces top rather than pushing)
   dev0.set_current()                 # stack size: 1 ([dev0], no manual pop needed)

See :doc:`interoperability` for per-thread and bound-context rules, and
:doc:`error_handling` for context restoration guarantees on errors.
