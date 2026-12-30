.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

Known Issues and Limitations
============================

This page documents known issues, behavioral caveats, and limitations in
``cuda.core``.

External resets of primary contexts
-----------------------------------

``cuda.core`` does not support external calls that tear down CUDA primary
contexts, such as ``cudaDeviceReset()`` or ``cuDevicePrimaryCtxReset()``.
Destroying a primary context underneath ``cuda.core`` invalidates cached
contexts and resource handles managed by the library, which can cause
subsequent operations or destructors to fail with
``CUDA_ERROR_CONTEXT_IS_DESTROYED`` or ``CUDA_ERROR_INVALID_CONTEXT``
(see :doc:`error_handling`).

Implicit buffer deallocation stream
-----------------------------------

When a :class:`Buffer` goes out of scope without an explicit
:meth:`Buffer.close` call, it is deallocated on the stream recorded at
allocation time (the allocation stream). If the buffer was used on other
streams, you are responsible for ordering those accesses before deallocation,
either by calling :meth:`Buffer.close` with the appropriate stream, updating it
with :meth:`Buffer.set_deallocation_stream`, or synchronizing the streams
beforehand. For :class:`VirtualMemoryResource` buffers, closing waits for work
queued on the recorded deallocation stream before calling ``cuMemUnmap``. See
:cuda-core-example:`buffer_deallocation_stream.py <buffer_deallocation_stream.py>`
for a complete example.

Running under ``compute-sanitizer``
-----------------------------------

When running a ``cuda.core`` application under NVIDIA ``compute-sanitizer``,
pass ``--report-api-errors=no``:

.. code-block:: console

   compute-sanitizer --report-api-errors=no python your_script.py

``cuda.core`` relies on CUDA API calls whose expected error codes are handled
internally (for example, probing device or context state during :class:`Device`
initialization). Without ``--report-api-errors=no``, ``compute-sanitizer``
reports these expected status codes as API errors.
