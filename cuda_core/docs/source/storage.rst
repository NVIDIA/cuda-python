.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

GPU file I/O
============

.. currentmodule:: cuda.core.storage

:func:`open_file` transfers bytes between a regular filesystem file and
host or device memory through NVIDIA cuFile on Linux. It accepts binary
modes and takes a ``Device`` or CUDA device ordinal in ``device=``.
:meth:`~cuda.core.Device.open_file` opens a file using that device's CUDA
context. Use a context manager to close the file and drain pending requests.

Positional transfers
--------------------

``readinto(buffer, offset=..., size=...)`` and
``write(buffer, offset=..., size=...)`` return the actual byte count.
The offset defaults to zero and the size defaults to the buffer's byte
capacity. Supply a device or host ``Buffer``, or a C-contiguous host buffer
exporter such as a ``bytearray``. Read destinations must be writable.
Synchronize any previous CUDA work on the memory before blocking I/O.

.. code-block:: python

   header = bytearray(4096)
   with device.open_file("weights.bin") as file:
       count = file.readinto(header)
       parse_header(memoryview(header)[:count])

``readinto_async`` and ``write_async`` take a device or pinned host
``Buffer`` and a required ``stream=``. The stream must be explicit and use
the file's CUDA context. Stream capture is unsupported. The transfer is
ordered with other work on that stream. Wait for ``request.result()`` to
obtain the byte count or raise the transfer error before consuming data
that depends on the result. Only that many bytes are valid after a short
read. The caller keeps the allocation valid through completion.

The first nonempty stream transfer allocates a pinned host slab for
transfer byte counts. Set ``CUDA_PYTHON_CUFILE_PINNED_SLAB_SIZE`` to change
its capacity in bytes from the 512 KiB default. Each in-flight transfer
uses one slot. Transfers allocate individual count storage if the slab
is full.

Batch transfers
---------------

Use ``file.read_batch()`` or ``file.write_batch()`` for several ranges of
one file. Each entry is ``(buffer, offset, size)``. Module-level calls take
``(file_or_path, buffer, offset, size)`` entries and use the caller's current
CUDA context. Pass ``None`` for size to transfer the full buffer. Module-level
calls close the files they open for paths. Writing
to a path creates a missing file and preserves existing bytes outside
the written ranges.

A call can mix host and device buffers, which use separate native
batches. The call waits and returns counts in input order. Transfers
within a batch can execute in any order. Synchronize prior CUDA work
on the affected memory and use independent ranges and buffers where
accesses would conflict.

Prefetch on a separate stream
-----------------------------

``file.iter_chunks()`` reads one file in consecutive blocks, and
:func:`iter_files` reads consecutive blocks from a sequence of files.
It yields ``(path, offset, buffer, nbytes)`` in input-file order, with byte
offsets starting at zero for each file. Empty files yield nothing.
Supply a device or pinned host ring with at least ``depth * block_size``
bytes. The default depth is three. Each iterator submits reads on
``io_stream``, checks completion and byte counts before yielding, and uses
events on ``consumer_stream`` to gate slot reuse. Enqueue all uses of the
borrowed view on the consumer stream before advancing. On exit the iterator
drains pending reads and consumer work, including after an early break.

.. code-block:: python

   from contextlib import closing

   block_size = 8 << 20
   with (
       closing(device.create_stream()) as io,
       closing(device.create_stream()) as compute,
       device.allocate(3 * block_size, stream=io) as ring,
       device.open_file("frames.bin") as file,
       file.iter_chunks(ring, block_size=block_size, io_stream=io, consumer_stream=compute) as chunks,
   ):
       for offset, block, count in chunks:
           process_chunk(block, count, file_offset=offset, stream=compute)

For runnable workflows including pageable host I/O, device chunk reads,
and multi-file prefetch into pinned host memory, run
``python examples/storage_workflows.py --directory /path/to/filesystem``
from the ``cuda_core`` directory.

Compatibility mode
------------------

cuFile normally allows compatibility fallback. Call
``storage.configure(allow_compat_mode=False)`` before any client initializes
cuFile in the process to disallow this fallback. The Python setter requires
cuFile 1.14 or newer. You can also configure cuFile at process startup with
``CUFILE_ALLOW_COMPAT_MODE=false`` or ``properties.allow_compat_mode=false``
in ``cufile.json``. Other cuFile settings and filesystem routing can still
affect the path used. ``direct=True`` opens the descriptor with ``O_DIRECT``.
Use `cuFile statistics
<https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/gds-library-tracing.html>`__
to verify a workload's actual path.

API reference
-------------

.. autofunction:: configure
.. autofunction:: open_file
.. autofunction:: iter_files
.. autofunction:: read_batch
.. autofunction:: write_batch
