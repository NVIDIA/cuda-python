.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

Security model
==============

CUDA Python (``cuda.core``, ``cuda.bindings`` and ``cuda.pathfinder``) runs
inside your Python process and trusts what your application gives it: the
arguments, the code, the objects that arrive from other processes, the files
it reads, and the environment. This page states what is trusted and what your
application must therefore protect.

An in-process library
---------------------

CUDA Python runs with the privileges of the process that imports it. It has
no network service, no daemon and no privilege boundary of its own, and it
does not sandbox anything. If your application accepts input from a party it
does not trust, the application must check that input before it reaches CUDA
Python.

Arguments are trusted
---------------------

Validate every value that comes from an untrusted source before you pass it
to CUDA Python. This applies to pointer integers, sizes, shapes and strides,
for example the arguments of :meth:`Buffer.from_handle`. It also applies to
foreign objects consumed through DLPack or the CUDA Array Interface, for
example by :class:`~utils.StridedMemoryView`: ``cuda.core`` uses the pointer,
shape and strides that such an object reports.

``cuda.bindings`` passes pointers and sizes to the CUDA libraries as given.
It does not check that a pointer is valid or that a size matches the memory
that the pointer refers to, and ``cuda.core`` does not have to check this
either. The CUDA driver and the operating system are the backstop: a wrong
value can produce a CUDA error, crash the process, or corrupt memory.

Code is trusted
---------------

Compiling or loading code means running it. Kernel source, headers, compile
options, NVVM IR, LTO-IR, PTX and object code (cubin, fatbin) are trusted.
Give :class:`Program`, :class:`Linker` and :class:`ObjectCode` only code,
options and include directories that come from a source you trust.

Processes and channels belong to the application
------------------------------------------------

A process that your application starts and talks to is, for security
purposes, part of your application. ``cuda.core`` trusts whatever arrives
over the application's channels: a pickle stream, an IPC descriptor, a file
descriptor, a fabric handle. Protecting each channel is the application's
job: make sure that only processes you trust can write to it.

Unpickling can run arbitrary code, whatever object the stream claims to
hold; see the warning in the :mod:`pickle` documentation. Pickling, directly
or through :mod:`multiprocessing`, is therefore one transport among others,
and ``cuda.core`` has explicit import methods:

- :meth:`DeviceMemoryResource.from_allocation_handle` and
  :meth:`PinnedMemoryResource.from_allocation_handle` import a memory pool
  from an allocation handle (a file descriptor on Linux).
- :meth:`Buffer.from_ipc_descriptor` imports a buffer from a descriptor. The
  descriptor of a :class:`VirtualMemoryResource` buffer can be rebuilt from
  file descriptors or fabric handles that the application sends itself.
- :meth:`Event.from_ipc_descriptor` imports an event from a descriptor.

These methods and the driver check a handle or a descriptor where they can.
The checks catch mistakes. They cannot make a handle or a descriptor from an
untrusted process safe to import.

The program cache is trusted data
---------------------------------

:class:`~utils.FileStreamProgramCache` keeps compiled programs in files. When
:meth:`Program.compile` is given a cache and finds an entry in it, it returns
that entry as the compiled program instead of compiling, and it does not
check the content of the entry. Protect the cache directory with file
permissions, like any other file that your program depends on.

By default the cache is in the user's own cache directory. Several users can
share one cache directory; each of them then trusts every user who can write
to it.

The environment is trusted
--------------------------

``cuda.bindings`` loads the CUDA libraries through ``cuda.pathfinder``, and
``cuda.core`` uses them through ``cuda.bindings``. The places that
``cuda.pathfinder`` searches select code that runs in your process: the
``nvidia`` packages in ``site-packages``, the conda environment that
``CONDA_PREFIX`` names, the directories that ``CUDA_PATH`` and ``CUDA_HOME``
name, and the search path of the operating system loader. Make sure that only
users you trust can write to these directories or set these environment
variables. The `cuda.pathfinder documentation
<https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/search_order.html>`_
lists every place.

GPU isolation belongs to the driver and the operating system
------------------------------------------------------------

Isolation between processes and between users that share a GPU is the job of
the CUDA driver, the operating system and the administrator's configuration.
This includes the contents of GPU memory and the setup of MPS and MIG.

An application that serves several tenants from one process must isolate them
from each other. ``cuda.core`` adds no isolation of its own. For example, it
does not clear memory when a buffer is allocated or freed.

Bugs and vulnerabilities
------------------------

Memory corruption or a crash under correct use of the API with valid inputs
is a defect in CUDA Python. Please report it. If you believe that a defect is
a security vulnerability, report it through the process in `SECURITY.md
<https://github.com/NVIDIA/cuda-python/blob/main/SECURITY.md>`_ and not in a
public issue. Report other defects in the `issue tracker
<https://github.com/NVIDIA/cuda-python/issues/>`_.
