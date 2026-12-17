.. SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.core

Interoperability
================

``cuda.core`` is designed to be interoperable with other Python GPU libraries. Below
we cover a list of possible such scenarios.


Current device/context
----------------------

``Device()`` selects the device of the calling host thread's current CUDA
context, or device 0 if no context is current. It does not change the current
context.

:meth:`Device.set_current` without a context argument makes that device's
primary context current on the calling host thread. If another library has
already made the same primary context current, both libraries use it. If a
different context is current, even on the same device, the call replaces it
at the top of the thread's context stack rather than adopting it. Pass a
:class:`Context` explicitly to select a context other than the primary context.

The current context is tracked per host thread. Calling
:meth:`Device.set_current` on one thread does not change the current context
on another thread.

The context that :meth:`Device.set_current` makes current also becomes that
device's *bound context*, returned by :attr:`Device.context`. Other
:class:`Device` methods do not change the current context. Methods that create
resources or synchronize act on the device's bound context, even when a
different context is current. The exception is :meth:`Device.allocate`, which
delegates to :attr:`Device.memory_resource` and the stream it is given. For
example, ``dev1.sync()`` synchronizes device 1's bound context and leaves the
current context unchanged, even when another device is current. It does not
wait for work in other contexts on device 1, such as a green context.


``__cuda_stream__`` protocol
----------------------------

The :class:`~_stream.Stream` class is a vocabulary type representing CUDA streams
in Python. While we encourage new Python projects to start using streams (and other
CUDA types) from ``cuda.core``, we understand that there are already several projects
exposing their own stream types.

To address this issue, we propose the :attr:`~_stream.IsStreamType.__cuda_stream__` protocol
(currently version 0) as follows: For any Python objects that are meant to be interpreted
as a stream, they should add a ``__cuda_stream__`` *method* that returns a 2-tuple: The
version number (``0``) and the address of ``cudaStream_t`` (both as Python ``int``):

.. code-block:: python

   class MyStream:

       def __cuda_stream__(self):
           return (0, self.ptr)

       ...

Then such objects can be understood and wrapped by :meth:`Device.create_stream`.

We suggest all existing Python projects that already expose a stream class to also support
this protocol. For new Python projects that need to access CUDA streams, we encourage you
to use :class:`~_stream.Stream` from ``cuda.core`` directly.


Memory view utilities for CPU/GPU buffers
-----------------------------------------

The Python community has defined protocols such as CUDA Array Interface (CAI) [1]_ and DLPack
[2]_ (part of the Python array API standard [3]_) for facilitating zero-copy data exchange
between two GPU projects. In particular, performance considerations prompted the protocol
designs gearing toward *stream-ordered* operations so as to avoid unnecessary synchronizations.
While the designs are robust, *implementing* such protocols can be tricky and often requires
a few iterations to ensure correctness.

``cuda.core`` offers a :func:`~utils.args_viewable_as_strided_memory` decorator
for extracting the metadata (such as pointer address, shape, strides, and
dtype) from any Python objects supporting either CAI or DLPack and returning a
:class:`~utils.StridedMemoryView` object. See the
:sample-file:`stridedMemoryViewConstructors.py <stridedMemoryViewConstructors/stridedMemoryViewConstructors.py>`
example for the explicit constructors, or
:sample-file:`stridedMemoryViewCpu.py <stridedMemoryViewCpu/stridedMemoryViewCpu.py>`
and
:sample-file:`stridedMemoryViewGpu.py <stridedMemoryViewGpu/stridedMemoryViewGpu.py>`
for decorator-based workflows. This provides a *concrete implementation* to
both protocols that is **array-library-agnostic**, so that all Python projects
can just rely on this without either re-implementing (the consumer-side of)
the protocols or tying to any particular array libraries.

The :attr:`~utils.StridedMemoryView.is_device_accessible` attribute can be used to check
whether or not the underlying buffer can be accessed on GPU.

The :class:`~utils.StridedMemoryView` class supports narrow data types (e.g., ``bfloat16``) when the optional
`ml_dtypes <https://github.com/jax-ml/ml_dtypes>`_ package is installed. This enables interoperability with libraries that use
narrow dtype tensors, such as PyTorch with ``torch.bfloat16`` or CuPy with ``"bfloat16"`` dtype.
If ``ml_dtypes`` is not available and such a tensor is encountered, a
:obj:`NotImplementedError` will be raised.

Currently supported narrow data types:

* ``bfloat16``

.. rubric:: Footnotes

.. [1] https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html
.. [2] https://dmlc.github.io/dlpack/latest/python_spec.html
.. [3] https://data-apis.org/array-api/latest/design_topics/data_interchange.html
