.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

Sharing memory between processes
================================

On Linux, ``cuda.core`` can share memory between processes, so that each
process reads and writes the same allocation. The process that allocates the
memory is the *exporter*. A process that receives it is an *importer*. These
objects can be shared:

- a :class:`Buffer` from a :class:`DeviceMemoryResource` or a
  :class:`PinnedMemoryResource` created with ``ipc_enabled=True``, and the
  memory resource itself;
- a buffer from a :class:`VirtualMemoryResource` whose
  :attr:`~VirtualMemoryResource.is_ipc_enabled` is true;
- an :class:`Event` that :meth:`Stream.record` creates with
  ``EventOptions(ipc_enabled=True)``, so that a stream in one process can
  wait for work in another.

An object reaches the other process in one of two ways:

- Send the object itself through :mod:`multiprocessing`, as a ``Process``
  argument or through a ``Queue`` or a ``Pipe``. The receiving process imports
  the object when it unpickles it. Use the ``spawn`` start method, because
  CUDA does not support forked processes.
- Send a handle or a descriptor and import it yourself:
  :attr:`DeviceMemoryResource.allocation_handle` with
  :meth:`DeviceMemoryResource.from_allocation_handle`,
  :attr:`Buffer.ipc_descriptor` with :meth:`Buffer.from_ipc_descriptor`, and
  :attr:`Event.ipc_descriptor` with :meth:`Event.from_ipc_descriptor`.

:class:`DeviceMemoryResource` describes both ways in detail.
:sample:`ipcMemoryPool <ipcMemoryPool/>` is a complete program that also
checks whether the system supports sharing.

The next two sections apply to a buffer from a memory pool
(:class:`DeviceMemoryResource` or :class:`PinnedMemoryResource`). A buffer
from a :class:`VirtualMemoryResource` follows the lifetime rules in that
class's documentation.

Order of allocation and free
----------------------------

The CUDA driver requires this order for a shared pool allocation. See
``cuMemPoolImportPointer`` in the driver's `stream-ordered memory allocator
<https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MALLOC__ASYNC.html>`_
reference.

1. No importer accesses the memory before the allocation has completed in the
   exporter.
2. Every importer frees the memory before the exporter frees it.
3. Each importer's free has completed, not only been queued, before the
   exporter frees the memory.

``cuda.core`` cannot check this order, because each process sees only its own
side. The application must keep it:

- **Exporter, before it sends the buffer.** :meth:`MemoryResource.allocate`
  queues the allocation on a stream. Call :meth:`Stream.sync` on that stream.
- **Importer, when it has finished.** Call :meth:`Buffer.close`, which queues
  the free on the buffer's deallocation stream. Then call :meth:`Stream.sync`
  on that stream. When the sync returns, the free has completed. Only then
  tell the exporter, for example through a ``Queue``.
- **Exporter, before it closes its buffer.** Wait until every importer has
  reported that its free has completed.

Close an imported buffer explicitly. Do not leave the free to the garbage
collector, which runs at a time that the application does not control.
Buffers that import the same allocation in one process share one mapping.
The free is queued when the last of them is closed.

In this example, the child waits for its free to complete before it reports
to the parent:

.. code-block:: python

   import multiprocessing as mp

   from cuda.core import Device, DeviceMemoryResource, DeviceMemoryResourceOptions


   def child(q_in, q_out):
       device = Device()
       device.set_current()
       stream = device.create_stream()
       buffer = q_in.get(timeout=30)  # unpickling imports the buffer
       buffer.fill(1, stream=stream)
       buffer.close(stream)  # queue the free after the fill
       stream.sync()  # the free has completed
       q_out.put("freed")


   if __name__ == "__main__":
       mp.set_start_method("spawn", force=True)
       device = Device()
       device.set_current()
       stream = device.create_stream()
       options = DeviceMemoryResourceOptions(max_size=1 << 20, ipc_enabled=True)
       mr = DeviceMemoryResource(device, options=options)
       buffer = mr.allocate(4096, stream=stream)
       stream.sync()  # the allocation has completed

       q_to_child, q_from_child = mp.Queue(), mp.Queue()
       process = mp.Process(target=child, args=(q_to_child, q_from_child))
       process.start()
       q_to_child.put(buffer)
       q_from_child.get(timeout=30)  # the child has freed its import
       process.join()
       buffer.close()
       stream.sync()
       mr.close()

Deallocation stream of an imported buffer
-----------------------------------------

A pool buffer records the stream that orders its free.
:meth:`Buffer.from_ipc_descriptor` takes that stream as its required
``stream`` argument. A buffer that is rebuilt by unpickling cannot use the
exporter's stream, because a stream is valid in one process only. It records
the default stream (:attr:`Device.default_stream`) of the CUDA context that
is current when it is unpickled. If no context is current, unpickling first
calls :meth:`Device.set_current` on the device of the buffer's memory
resource, or on device 0 for pinned memory. This is the usual case for a
buffer passed as an argument to a spawned ``Process``, because the child
unpickles its arguments before its target function runs.

To free on another stream, call :meth:`Buffer.set_deallocation_stream`, or
pass the stream to :meth:`Buffer.close`. Neither call orders the streams. The
free must follow every use of the buffer, so free on the stream that last
used it. If you keep the default stream, wait for the free by synchronizing
the context that was current at unpickling, for example with
:meth:`Device.sync`. For an example of
:meth:`Buffer.set_deallocation_stream`, see
:cuda-core-example:`buffer_deallocation_stream.py <buffer_deallocation_stream.py>`.

Unpickle only trusted data
--------------------------

Unpickling can run any code that the sender chooses. Unpickling a shared
buffer, memory resource, or event also performs a live import into the
receiving process. Do not unpickle these objects from untrusted sources, and
import a descriptor only if it comes from a process that you trust.

``Queue.get()`` and ``Connection.recv()`` unpickle what they receive, so keep
the channel private to processes that you trust. A
:class:`multiprocessing.connection.Listener` or
:func:`multiprocessing.connection.Client` authenticates the other end only if
it has an ``authkey``. Set one and keep it secret.
