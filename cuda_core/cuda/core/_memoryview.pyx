# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

cimport cython
from ._dlpack cimport *
from ._dlpack import classify_dl_device
from libc.stdint cimport intptr_t
from cuda.core._layout cimport _StridedLayout, get_strides_ptr
from cuda.core._stream import Stream

import ctypes
import functools
import sys
import warnings
from collections.abc import Callable  # no-cython-lint  # used in string annotations below
from typing import TYPE_CHECKING, Any  # no-cython-lint  # used in string annotations below

if TYPE_CHECKING:
    from cuda.core._tensor_map import TensorMapDescriptorOptions

import numpy

from cuda.bindings cimport cydriver
from cuda.core._rt cimport (
    EventHandle,
    create_event_handle_for_stream,
    as_cu,
    get_last_error,
)

from cuda.core._utils.cuda_utils import handle_return, driver
from cuda.core._utils.cuda_utils cimport HANDLE_RETURN


from cuda.core._memory import Buffer
from cuda.core._memory._buffer cimport Buffer as cyBuffer, Buffer_check_open


# ---------------------------------------------------------------------------
# Lazy tensor bridge (avoids loading _tensor_bridge.so until torch is used)
# ---------------------------------------------------------------------------

cdef object _tensor_bridge = None
# Cache: type(obj) -> True/False for the torch tensor check.
# Once a type is seen, we never re-check.
cdef dict _torch_type_cache = {}
cdef object _torch_tensor_type = None
# Tri-state: None = not checked, True/False = result of version check
cdef object _torch_version_ok = None

cdef inline bint _torch_version_check():
    """Return True if torch >= 2.3.  Memoized.

    Lower bound: AOTI functions we use were introduced in PyTorch 2.3.

    No upper bound.  The dispatch in ``_tensor_bridge.view_as_torch_tensor``
    selects between two safe paths per torch version:

    * torch >= 2.14 -- stable PyObject->Tensor C ABI shim
      (``torch_tensor_from_pyobject`` + ``aoti_torch_delete_tensor_object``);
      part of torch's stable contract, so any 2.14+ release is covered.
    * torch 2.3-2.13 -- ``pyobj_to_aten_handle`` pointer-arithmetic trick,
      validated against the two known THPVariable layouts
      (``c10::MaybeOwned<at::Tensor>`` for 2.3-2.9; ``at::Tensor`` directly
      for 2.10-2.13; see ``_get_cdata_extra_offset`` in ``_tensor_bridge.pyx``).
    """
    global _torch_version_ok
    if _torch_version_ok is not None:
        return <bint>_torch_version_ok
    torch = sys.modules.get("torch")
    if torch is None:
        _torch_version_ok = False
        return False
    try:
        major, minor = int(torch.__version__.split(".")[0]), \
                       int(torch.__version__.split(".")[1])
        _torch_version_ok = (major, minor) >= (2, 3)
    except (ValueError, IndexError):
        _torch_version_ok = False
    return <bint>_torch_version_ok


cdef object _get_torch_tensor_type():
    global _torch_tensor_type
    cdef object tensor_type
    with cython.critical_section(_torch_type_cache):
        tensor_type = _torch_tensor_type
    if tensor_type is None:
        torch = sys.modules.get("torch")
        tensor_type = getattr(torch, "Tensor", None)
        if tensor_type is None:
            # Torch may be imported after an earlier protocol-only call.
            return None
        # The critical section only protects the check-and-set of the
        # cached global; the Python-level lookups above run outside it.
        with cython.critical_section(_torch_type_cache):
            if _torch_tensor_type is None:
                _torch_tensor_type = tensor_type
            else:
                tensor_type = _torch_tensor_type
    if not _torch_version_check():
        return None
    return tensor_type


cdef inline bint _is_torch_tensor(object obj):
    cdef type tp = type(obj)
    cdef object cached = _torch_type_cache.get(tp)
    if cached is not None:
        return <bint>cached
    cdef str mod = tp.__module__ or ""
    cdef object tensor_type
    cdef bint result = mod.startswith("torch") and hasattr(obj, "data_ptr")
    if result:
        tensor_type = _get_torch_tensor_type()
        # The bridge requires a real Tensor, not just Tensor-like attributes.
        result = tensor_type is not None and issubclass(tp, tensor_type)
    _torch_type_cache[tp] = result  # setdefault not needed for bools
    return result


cdef object _get_tensor_bridge():
    """Bootstrap AOTI symbols, then import _tensor_bridge on first use."""
    global _tensor_bridge
    if _tensor_bridge is not None:
        return _tensor_bridge
    torch_C = sys.modules.get("torch._C")
    if torch_C is None:
        raise RuntimeError(
            "torch._C is not loaded; cannot initialise the tensor bridge. "
            "Make sure PyTorch is imported before passing a torch.Tensor.")
    ctypes.CDLL(torch_C.__file__, mode=ctypes.RTLD_GLOBAL)
    from cuda.core import _tensor_bridge as tb
    _tensor_bridge = tb
    return _tensor_bridge


try:
    from ml_dtypes import bfloat16
except ImportError:
    bfloat16 = None

# TODO(leofang): support NumPy structured dtypes


cdef extern from "Python.h":
    ctypedef struct PyTypeObject:
        void* tp_dict
    void PyType_Modified(PyTypeObject*)


cdef DLPackExchangeAPI _SMV_DLPACK_EXCHANGE_API
cdef bint _SMV_DLPACK_EXCHANGE_API_INITED = False
_SMV_DLPACK_EXCHANGE_API_CAPSULE = cpython.PyCapsule_New(
    <void*>&_SMV_DLPACK_EXCHANGE_API,
    b"dlpack_exchange_api",
    NULL,
)


# __dealloc__ reads the DLPack capsule from metadata to call the producer's
# deleter. When a view dies in a reference cycle, tp_clear would set metadata
# to None first, and the producer's memory would never be released.
@cython.no_gc_clear
cdef class StridedMemoryView:
    """A class holding metadata of a strided dense array/tensor.

    A :obj:`StridedMemoryView` instance can be created in three ways:

      1. Using the :obj:`args_viewable_as_strided_memory` decorator (recommended)
      2. Explicit construction relying on DLPack or CUDA Array Interface, see below.
      3. From :obj:`~_memory.Buffer` and shape and size tuples (see
         :meth:`from_buffer` classmethod)

    ``StridedMemoryView(obj, stream_ptr)`` can be used to create a view from
    objects supporting either DLPack (up to v1.0) or CUDA Array Interface
    (CAI) v3. When wrapping an arbitrary object it will try the DLPack protocol
    first, then the CAI protocol. A :obj:`BufferError` is raised if neither is
    supported.

    Since either way would take a consumer stream, for DLPack it is passed to
    ``obj.__dlpack__()`` as-is (except for :obj:`None`, see below); for CAI, a
    stream order will be established between the consumer stream and the
    producer stream (from ``obj.__cuda_array_interface__()["stream"]``), as if
    ``cudaStreamWaitEvent`` is called by this method.

    To opt-out of the stream ordering operation in either DLPack or CAI,
    please pass ``stream_ptr=-1``. Note that this deviates (on purpose)
    from the semantics of ``obj.__dlpack__(stream=None, ...)`` since ``cuda.core``
    does not encourage using the (legacy) default/null stream, but is
    consistent with the CAI's semantics. For DLPack, ``stream=-1`` will be
    internally passed to ``obj.__dlpack__()`` instead.

    Parameters
    ----------
    obj : Any
        Any objects that supports either DLPack (up to v1.0) or CUDA Array
        Interface (v3).
    stream_ptr: int
        The pointer address (as Python `int`) to the **consumer** stream.
        Stream ordering will be properly established unless ``-1`` is passed.


    Attributes
    -----------
    ptr : int
        Pointer to the tensor buffer (as a Python `int`).
    device_id : int
        The device ID for where the tensor is located. It is -1 for CPU tensors
        (meaning those only accessible from the host).
    is_device_accessible : bool
        Whether the tensor data can be accessed on the GPU.
    readonly: bool
        Whether the tensor data can be modified in place.
    exporting_obj : Any
        A reference to the original tensor object that is being viewed.
        If the view is created with :meth:`from_buffer`,
        it will be the Buffer instance passed to the method.

    """
    def __init__(self, obj: object = None, stream_ptr: int | None = None) -> None:
        cdef str clsname = self.__class__.__name__
        if obj is not None:
            # populate self's attributes
            if check_has_dlpack(obj):
                warnings.warn(
                    f"Constructing a {clsname} directly from a DLPack-supporting object is deprecated; "
                    "Use `StridedMemoryView.from_dlpack` or `StridedMemoryView.from_any_interface` instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                view_as_dlpack(obj, stream_ptr, self)
            else:
                warnings.warn(
                    f"Constructing a {clsname} directly from a CUDA-array-interface-supporting object is deprecated; "
                    "Use `StridedMemoryView.from_cuda_array_interface` or `StridedMemoryView.from_any_interface` instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                view_as_cai(obj, stream_ptr, self)
        else:
            warnings.warn(
                f"Constructing an empty {clsname} is deprecated; "
                "use one of the classmethods `from_dlpack`, `from_cuda_array_interface` or `from_any_interface` "
                "to construct a StridedMemoryView from an object",
                DeprecationWarning,
                stacklevel=2,
            )

    @classmethod
    def from_dlpack(cls, obj: object, stream_ptr: int | None=None) -> StridedMemoryView:
        """Create a view from an object supporting the `DLPack <https://dmlc.github.io/dlpack/latest/>`_ protocol.

        Parameters
        ----------
        obj : object
            An object implementing the `DLPack <https://dmlc.github.io/dlpack/latest/>`_ protocol
            (via ``__dlpack__``).
        stream_ptr : int, optional
            Stream pointer for synchronization. If ``None``, no synchronization is performed.
        """
        cdef StridedMemoryView buf = StridedMemoryView.__new__(cls)
        if _is_torch_tensor(obj):
            _get_tensor_bridge().view_as_torch_tensor(obj, stream_ptr, buf)
            return buf
        view_as_dlpack(obj, stream_ptr, buf)
        return buf

    @classmethod
    def from_cuda_array_interface(cls, obj: object, stream_ptr: int | None=None) -> StridedMemoryView:
        """Create a view from an object supporting the `__cuda_array_interface__ <https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html>`_ protocol.

        Parameters
        ----------
        obj : object
            An object implementing the `__cuda_array_interface__ <https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html>`_ protocol.
        stream_ptr : int, optional
            Stream pointer for synchronization. If ``None``, no synchronization is performed.
        """
        cdef StridedMemoryView buf = StridedMemoryView.__new__(cls)
        if _is_torch_tensor(obj):
            _get_tensor_bridge().view_as_torch_tensor(obj, stream_ptr, buf)
            return buf
        view_as_cai(obj, stream_ptr, buf)
        return buf

    @classmethod
    def from_array_interface(cls, obj: object) -> StridedMemoryView:
        """Create a view from an object supporting the `__array_interface__ <https://numpy.org/doc/stable/reference/arrays.interface.html>`_ protocol.

        Parameters
        ----------
        obj : object
            An object implementing the `__array_interface__ <https://numpy.org/doc/stable/reference/arrays.interface.html>`_ protocol (e.g., a numpy array).
        """
        cdef StridedMemoryView buf = StridedMemoryView.__new__(cls)
        if _is_torch_tensor(obj):
            _get_tensor_bridge().view_as_torch_tensor(obj, None, buf)
            return buf
        view_as_array_interface(obj, buf)
        return buf

    @classmethod
    def from_any_interface(cls, obj: object, stream_ptr: int | None = None) -> StridedMemoryView:
        """Create a view by automatically selecting the best available protocol.

        Tries `DLPack <https://dmlc.github.io/dlpack/latest/>`_ first, then falls back to
        `__cuda_array_interface__ <https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html>`_.
        ``torch.Tensor`` objects are transparently handled via a fast AOTI path
        regardless of which protocol is selected.

        Parameters
        ----------
        obj : object
            An object implementing `DLPack <https://dmlc.github.io/dlpack/latest/>`_ or
            `__cuda_array_interface__ <https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html>`_.
        stream_ptr : int, optional
            Stream pointer for synchronization. If ``None``, no synchronization is performed.
        """
        if check_has_dlpack(obj):
            return cls.from_dlpack(obj, stream_ptr)
        return cls.from_cuda_array_interface(obj, stream_ptr)

    @classmethod
    def from_buffer(
        cls,
        cyBuffer buffer not None : Buffer,
        shape : tuple[int, ...],
        strides : tuple[int, ...] | None = None,
        *,
        itemsize : int | None = None,
        dtype : numpy.dtype | None = None,
        is_readonly : bool = False
    ) -> StridedMemoryView:
        """
        Creates a :obj:`StridedMemoryView` instance from a :obj:`~_memory.Buffer` and shape and strides tuples.
        The Buffer can be either allocation coming from a :obj:`MemoryResource` or an external allocation
        wrapped in a :obj:`~_memory.Buffer` object with ``Buffer.from_handle(ptr, size, owner=...)``.

        .. caution::
            When creating a :obj:`StridedMemoryView` from a :obj:`~_memory.Buffer`,
            no synchronization is performed. It is the user's responsibility to ensure
            the data in ``buffer`` is properly synchronized when consuming the view.

        Parameters
        ----------
        buffer : :obj:`~_memory.Buffer`
            The buffer to create the view from.
        shape : :obj:`tuple`
            The layout describing the shape, strides and itemsize of the elements in
            the buffer.
        strides : :obj:`tuple`
            The layout describing the shape, strides and itemsize of the elements in
            the buffer.
        dtype : :obj:`numpy.dtype`
            Optional dtype.
            If specified, the dtype's itemsize must match the layout's itemsize.
        is_readonly : bool, optional
            Whether the mark the view as readonly.
        """
        cdef StridedMemoryView view = StridedMemoryView.__new__(cls)
        if itemsize is None and dtype is None:
            raise ValueError("Either itemsize or dtype must be specified")
        if itemsize is not None and dtype is not None and itemsize != dtype.itemsize:
            raise ValueError(
                f"itemsize ({itemsize}) does not match dtype.itemsize ({dtype.itemsize})"
            )
        # (itemsize is None XOR dtype is None) OR they are equal
        view_buffer_strided(
            view,
            buffer,
            _StridedLayout(shape=shape, strides=strides, itemsize=getattr(dtype, "itemsize", itemsize)),
            dtype,
            is_readonly,
        )
        return view

    def __dealloc__(self) -> None:
        if self.dl_tensor == NULL:
            return

        if cpython.PyCapsule_IsValid(
                self.metadata, DLPACK_VERSIONED_TENSOR_USED_NAME):
            data = cpython.PyCapsule_GetPointer(
                self.metadata, DLPACK_VERSIONED_TENSOR_USED_NAME)
            dlm_tensor_ver = <DLManagedTensorVersioned*>data
            if dlm_tensor_ver.deleter != NULL:
                dlm_tensor_ver.deleter(dlm_tensor_ver)
        elif cpython.PyCapsule_IsValid(
                self.metadata, DLPACK_TENSOR_USED_NAME):
            data = cpython.PyCapsule_GetPointer(
                self.metadata, DLPACK_TENSOR_USED_NAME)
            dlm_tensor = <DLManagedTensor*>data
            if dlm_tensor.deleter != NULL:
                dlm_tensor.deleter(dlm_tensor)

    def view(
        self, layout : _StridedLayout | None = None, dtype : numpy.dtype | None = None
    ) -> StridedMemoryView:
        """
        Creates a new view with adjusted layout and dtype.
        Same as calling :meth:`from_buffer` with the current buffer.
        """
        cdef StridedMemoryView view = StridedMemoryView.__new__(self.__class__)
        if layout is None and dtype is None:
            return self
        if layout is None:
            layout = self.get_layout()
        if dtype is None:
            dtype = self.get_dtype()
        view_buffer_strided(view, self.get_buffer(), layout, dtype, self.readonly)
        return view

    def as_tensor_map(
        self,
        box_dim: tuple[int, ...] | None = None,
        *,
        options: TensorMapDescriptorOptions | None = None,
        element_strides: tuple[int, ...] | None = None,
        data_type: object = None,
        interleave: object = None,
        swizzle: object = None,
        l2_promotion: object = None,
        oob_fill: object = None,
    ) -> object:
        """Create a tiled :obj:`TensorMapDescriptor` from this view.

        This is the public entry point for creating tiled tensor map
        descriptors in ``cuda.core``. Pass either ``box_dim`` and the
        individual keyword arguments directly, or provide bundled tiled
        options via ``options=``.
        """
        from cuda.core._tensor_map import TensorMapDescriptor

        kwargs = {}
        if options is not None:
            kwargs["options"] = options
        if element_strides is not None:
            kwargs["element_strides"] = element_strides
        if data_type is not None:
            kwargs["data_type"] = data_type
        if interleave is not None:
            kwargs["interleave"] = interleave
        if swizzle is not None:
            kwargs["swizzle"] = swizzle
        if l2_promotion is not None:
            kwargs["l2_promotion"] = l2_promotion
        if oob_fill is not None:
            kwargs["oob_fill"] = oob_fill
        return TensorMapDescriptor._from_tiled(self, box_dim, **kwargs)

    def copy_from(
        self,
        StridedMemoryView other not None: StridedMemoryView,
        stream: Stream | None,
        allocator: object = None,
        blocking: bool | None = None,
    ) -> None:
        """
        Copies the data from the other view into this view.

        The copy can be performed between following memory spaces:
        host-to-device, device-to-host, device-to-device (on the same device).

        Parameters
        ----------
        other : StridedMemoryView
            The view to copy data from.
        stream : Stream | None, optional
            The stream to schedule the copy on.
        allocator : MemoryResource | None, optional
            If temporary buffers are needed, the specified memory resources
            will be used to allocate the memory. If not specified, default
            resources will be used.
        blocking : bool | None, optional
            Whether the call should block until the copy is complete.
                * ``True``: the ``stream`` is synchronized with the host at the end of the call,
                  blocking until the copy is complete.
                * ``False``: if possible, the call returns immediately once the copy is scheduled.
                  However, in some cases of host-to-device or device-to-host copies, the call may
                  still synchronize with the host if necessary.
                * ``None`` (default):
                    * for device-to-device, it defaults to ``False`` (non-blocking),
                    * for host-to-device or device-to-host, it defaults to ``True`` (blocking).
        """
        raise NotImplementedError("Sorry, not supported: copy_from")

    def copy_to(
        self,
        StridedMemoryView other not None: StridedMemoryView,
        stream: Stream | None = None,
        allocator: object = None,
        blocking: bool | None = None,
    ) -> None:
        """
        Copies the data from this view into the ``other`` view.

        For details, see :meth:`copy_from`.
        """
        raise NotImplementedError("Sorry, not supported: copy_to")

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> object:
        # Similar to Buffer.__dlpack__: no implicit synchronization is performed.
        if dl_device is not None:
            raise BufferError("Sorry, not supported: dl_device other than None")
        if copy is True:
            raise BufferError("Sorry, not supported: copy=True")

        cdef bint versioned
        if max_version is None:
            versioned = False
        else:
            if not isinstance(max_version, tuple) or len(max_version) != 2:
                raise BufferError(f"Expected max_version tuple[int, int], got {max_version}")
            versioned = max_version >= (1, 0)

        # NOTE: stream is accepted for protocol compatibility but not used.
        cdef object capsule = _smv_make_py_capsule(self, versioned)
        return capsule

    def __dlpack_device__(self) -> tuple[int, int]:
        cdef _DLDeviceType device_type
        cdef int32_t device_id
        _smv_get_dl_device(self, &device_type, &device_id)
        return (<int>device_type, int(device_id))

    @property
    def _layout(self) -> _StridedLayout:
        """
        The layout of the tensor. For StridedMemoryView created from DLPack or CAI,
        the layout is inferred from the tensor object's metadata.
        """
        return self.get_layout()

    @property
    def size(self) -> int:
        return self.get_layout().get_volume()

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Shape of the tensor.
        """
        return self.get_layout().get_shape_tuple()

    @property
    def strides(self) -> tuple[int, ...] | None:
        """
        Strides of the tensor (in **counts**, not bytes).
        """
        return self.get_layout().get_strides_tuple()

    @property
    def dtype(self) -> numpy.dtype | None:
        """
        Data type of the tensor.

        Supports standard NumPy dtypes as well as narrow data types (e.g., ``bfloat16``)
        when the optional `ml_dtypes <https://github.com/jax-ml/ml_dtypes>`_ package is
        installed. If ``ml_dtypes`` is not available and such a tensor is encountered,
        a :obj:`NotImplementedError` will be raised.
        """
        return self.get_dtype()

    def __repr__(self) -> str:
        return (f"StridedMemoryView(ptr={self.ptr},\n"
              + f"                  shape={self.shape},\n"
              + f"                  strides={self.strides},\n"
              + f"                  itemsize={self._layout.itemsize},\n"
              + f"                  dtype={get_simple_repr(self.dtype)},\n"
              + f"                  device_id={self.device_id},\n"
              + f"                  is_device_accessible={self.is_device_accessible},\n"
              + f"                  readonly={self.readonly},\n"
              + f"                  exporting_obj={get_simple_repr(self.exporting_obj)})")

    @cython.critical_section
    cdef inline _StridedLayout get_layout(self):
        cdef _StridedLayout layout
        if self._layout is None:
            if self.dl_tensor:
                layout = layout_from_dlpack(self.dl_tensor)
            elif self.metadata is not None:
                layout = layout_from_cai(self.metadata)
            else:
                raise ValueError("Cannot infer layout from the exporting object")
            if self._layout is None:
                self._layout = layout
        return self._layout

    cdef inline object get_buffer(self):
        """
        Returns Buffer instance with the underlying data.
        If the SMV was created from a Buffer, it will return the same Buffer instance.
        If the SMV was imported via DLPack, it will return a new instance owned by this view.
        Otherwise, it will create a new instance with owner set to the exporting object.
        """
        cdef object buffer
        with cython.critical_section(self):
            buffer = self._buffer
        if buffer is None:
            if isinstance(self.exporting_obj, Buffer):
                buffer = self.exporting_obj
            elif self.dl_tensor != NULL:
                # This view holds the consumed capsule and calls its deleter in
                # __dealloc__; the exporting object need not keep the memory alive.
                # Not cached: a cached Buffer owned by self would form a cycle.
                return Buffer.from_handle(self.ptr, 0, owner=self)
            else:
                buffer = Buffer.from_handle(self.ptr, 0, owner=self.exporting_obj)
            with cython.critical_section(self):
                if self._buffer is None:
                    self._buffer = buffer
                else:
                    buffer = self._buffer
        return buffer

    cdef inline object get_dtype(self):
        cdef object dtype
        with cython.critical_section(self):
            dtype = self._dtype
        if dtype is None:
            if self.dl_tensor != NULL:
                dtype = dtype_dlpack_to_numpy(&self.dl_tensor.dtype)
            elif isinstance(self.metadata, int):
                # AOTI dtype code stored by the torch tensor bridge
                dtype = _get_tensor_bridge().resolve_aoti_dtype(
                    self.metadata)
            elif self.metadata is not None:
                dtype = _typestr2dtype(self.metadata["typestr"])
            with cython.critical_section(self):
                if self._dtype is None:
                    self._dtype = dtype
                else:
                    dtype = self._dtype
        return dtype


cdef void _smv_pycapsule_deleter(object capsule) noexcept:
    cdef DLManagedTensor* dlm_tensor
    cdef DLManagedTensorVersioned* dlm_tensor_ver
    # Do not invoke the deleter on a used capsule.
    if cpython.PyCapsule_IsValid(capsule, DLPACK_TENSOR_UNUSED_NAME):
        dlm_tensor = <DLManagedTensor*>(
            cpython.PyCapsule_GetPointer(capsule, DLPACK_TENSOR_UNUSED_NAME)
        )
        if dlm_tensor.deleter:
            dlm_tensor.deleter(dlm_tensor)
    elif cpython.PyCapsule_IsValid(capsule, DLPACK_VERSIONED_TENSOR_UNUSED_NAME):
        dlm_tensor_ver = <DLManagedTensorVersioned*>(
            cpython.PyCapsule_GetPointer(capsule, DLPACK_VERSIONED_TENSOR_UNUSED_NAME)
        )
        if dlm_tensor_ver.deleter:
            dlm_tensor_ver.deleter(dlm_tensor_ver)


cdef inline void _smv_release_export_resources(void* manager_ctx, int64_t* shape_ptr) noexcept with gil:
    if shape_ptr:
        stdlib.free(shape_ptr)
    if manager_ctx:
        cpython.Py_DECREF(<object>manager_ctx)


cdef void _smv_deleter(DLManagedTensor* tensor) noexcept with gil:
    if tensor:
        _smv_release_export_resources(tensor.manager_ctx, tensor.dl_tensor.shape)
        tensor.manager_ctx = NULL
        stdlib.free(tensor)


cdef void _smv_versioned_deleter(DLManagedTensorVersioned* tensor) noexcept with gil:
    if tensor:
        _smv_release_export_resources(tensor.manager_ctx, tensor.dl_tensor.shape)
        tensor.manager_ctx = NULL
        stdlib.free(tensor)


cdef inline DLManagedTensorVersioned* _smv_allocate_dlm_tensor_versioned() except? NULL:
    cdef DLManagedTensorVersioned* dlm_tensor_ver = NULL
    dlm_tensor_ver = <DLManagedTensorVersioned*>stdlib.malloc(sizeof(DLManagedTensorVersioned))
    if dlm_tensor_ver == NULL:
        raise MemoryError()
    dlm_tensor_ver.dl_tensor.shape = NULL
    dlm_tensor_ver.manager_ctx = NULL
    return dlm_tensor_ver


cdef inline DLManagedTensor* _smv_allocate_dlm_tensor() except? NULL:
    cdef DLManagedTensor* dlm_tensor = NULL
    dlm_tensor = <DLManagedTensor*>stdlib.malloc(sizeof(DLManagedTensor))
    if dlm_tensor == NULL:
        raise MemoryError()
    dlm_tensor.dl_tensor.shape = NULL
    dlm_tensor.manager_ctx = NULL
    return dlm_tensor


cdef inline int _smv_dtype_numpy_to_dlpack(object dtype_obj, DLDataType* out_dtype) except -1:
    cdef object np_dtype = numpy.dtype(dtype_obj)
    if np_dtype.fields is not None:
        raise BufferError("Structured dtypes are not supported for DLPack export")
    if not np_dtype.isnative and np_dtype.byteorder not in ("=", "|"):
        raise BufferError("Non-native-endian dtypes are not supported for DLPack export")

    cdef str kind = np_dtype.kind
    cdef int bits = np_dtype.itemsize * 8
    cdef uint8_t code
    if kind == "b":
        if bits != 8:
            raise BufferError(f"Unsupported bool dtype itemsize: {np_dtype.itemsize}")
        code = <uint8_t>kDLBool
    elif kind == "i":
        if bits not in (8, 16, 32, 64):
            raise BufferError(f"Unsupported signed integer dtype: {np_dtype}")
        code = <uint8_t>kDLInt
    elif kind == "u":
        if bits not in (8, 16, 32, 64):
            raise BufferError(f"Unsupported unsigned integer dtype: {np_dtype}")
        code = <uint8_t>kDLUInt
    elif kind == "f":
        if bits not in (16, 32, 64):
            raise BufferError(f"Unsupported floating dtype: {np_dtype}")
        code = <uint8_t>kDLFloat
    elif kind == "c":
        if bits not in (64, 128):
            raise BufferError(f"Unsupported complex dtype: {np_dtype}")
        code = <uint8_t>kDLComplex
    elif np_dtype.type is bfloat16:
        # ml_dtypes bfloat16 has kind "V", so the kind chain cannot reach it;
        # the byte-order check above has already run for it.
        code = <uint8_t>kDLBfloat
    else:
        raise BufferError(f"Unsupported dtype for DLPack export: {np_dtype}")

    out_dtype.code = code
    out_dtype.bits = <uint8_t>bits
    out_dtype.lanes = <uint16_t>1
    return 0


cdef inline int _smv_get_dl_device(
    StridedMemoryView view,
    _DLDeviceType* out_device_type,
    int32_t* out_device_id,
) except -1:
    cdef _DLDeviceType device_type
    cdef int32_t device_id
    cdef object buf
    if view.dl_tensor != NULL:
        device_type = view.dl_tensor.device.device_type
        if device_type == _kDLCUDA:
            device_id = view.dl_tensor.device.device_id
        else:
            # CPU, CUDAHost, and CUDAManaged use device_id=0 in DLPack.
            device_id = 0
    elif view.is_device_accessible:
        buf = view.get_buffer()
        dev_type, dev_id = classify_dl_device(buf)
        device_type = <_DLDeviceType>dev_type
        device_id = <int32_t>dev_id
    else:
        device_type = _kDLCPU
        device_id = 0

    out_device_type[0] = device_type
    out_device_id[0] = device_id
    return 0


cdef inline int _smv_setup_dl_tensor_common(
    DLTensor* dl_tensor,
    StridedMemoryView view,
    _StridedLayout layout,
) except -1:
    cdef object dtype_obj = view.get_dtype()
    if dtype_obj is None:
        raise BufferError(
            "Cannot export StridedMemoryView via DLPack without dtype information; "
            "create the view with dtype specified."
        )
    _smv_dtype_numpy_to_dlpack(dtype_obj, &dl_tensor.dtype)
    _smv_get_dl_device(view, &dl_tensor.device.device_type, &dl_tensor.device.device_id)

    cdef int ndim = layout.base.ndim
    dl_tensor.ndim = ndim
    if layout.get_volume() == 0:
        dl_tensor.data = NULL
    else:
        dl_tensor.data = <void*><intptr_t>view.ptr
    dl_tensor.byte_offset = 0
    return 0


cdef inline int _smv_setup_dl_tensor(DLTensor* dl_tensor, StridedMemoryView view) except -1:
    cdef _StridedLayout layout = view.get_layout()
    _smv_setup_dl_tensor_common(dl_tensor, view, layout)

    cdef int i
    cdef int64_t* shape_strides = NULL
    cdef int64_t* strides_src = NULL
    cdef int ndim = dl_tensor.ndim
    if ndim == 0:
        dl_tensor.shape = NULL
        dl_tensor.strides = NULL
    else:
        # DLPack v1.2+ requires non-NULL strides for ndim != 0.
        shape_strides = <int64_t*>stdlib.malloc(sizeof(int64_t) * 2 * ndim)
        if shape_strides == NULL:
            raise MemoryError()
        try:
            strides_src = get_strides_ptr(layout.base)
            for i in range(ndim):
                shape_strides[i] = layout.base.shape[i]
                shape_strides[i + ndim] = strides_src[i]
        except Exception:
            stdlib.free(shape_strides)
            raise
        dl_tensor.shape = shape_strides
        dl_tensor.strides = shape_strides + ndim
    return 0


cdef inline int _smv_setup_dltensor_borrowed(DLTensor* dl_tensor, StridedMemoryView view) except -1:
    cdef _StridedLayout layout = view.get_layout()
    _smv_setup_dl_tensor_common(dl_tensor, view, layout)

    if dl_tensor.ndim == 0:
        dl_tensor.shape = NULL
        dl_tensor.strides = NULL
    else:
        dl_tensor.shape = layout.base.shape
        # For temporary/non-owning exchange we provide explicit strides.
        dl_tensor.strides = get_strides_ptr(layout.base)
    return 0


cdef inline int _smv_fill_managed_tensor_versioned(
    DLManagedTensorVersioned* dlm_tensor_ver,
    StridedMemoryView view,
) except -1:
    cpython.Py_INCREF(view)
    dlm_tensor_ver.manager_ctx = <void*>view
    dlm_tensor_ver.deleter = _smv_versioned_deleter
    dlm_tensor_ver.version.major = DLPACK_MAJOR_VERSION
    dlm_tensor_ver.version.minor = DLPACK_MINOR_VERSION
    dlm_tensor_ver.flags = DLPACK_FLAG_BITMASK_READ_ONLY if view.readonly else 0
    _smv_setup_dl_tensor(&dlm_tensor_ver.dl_tensor, view)
    return 0


cdef inline int _smv_fill_managed_tensor(
    DLManagedTensor* dlm_tensor,
    StridedMemoryView view,
) except -1:
    cpython.Py_INCREF(view)
    dlm_tensor.manager_ctx = <void*>view
    dlm_tensor.deleter = _smv_deleter
    _smv_setup_dl_tensor(&dlm_tensor.dl_tensor, view)
    return 0


cdef object _smv_make_py_capsule(StridedMemoryView view, bint versioned):
    cdef DLManagedTensor* dlm_tensor = NULL
    cdef DLManagedTensorVersioned* dlm_tensor_ver = NULL
    cdef object capsule = None
    cdef void* tensor_ptr = NULL
    cdef const char* capsule_name
    try:
        if versioned:
            dlm_tensor_ver = _smv_allocate_dlm_tensor_versioned()
            _smv_fill_managed_tensor_versioned(dlm_tensor_ver, view)
            tensor_ptr = <void*>dlm_tensor_ver
            capsule_name = DLPACK_VERSIONED_TENSOR_UNUSED_NAME
        else:
            dlm_tensor = _smv_allocate_dlm_tensor()
            _smv_fill_managed_tensor(dlm_tensor, view)
            tensor_ptr = <void*>dlm_tensor
            capsule_name = DLPACK_TENSOR_UNUSED_NAME
        capsule = cpython.PyCapsule_New(tensor_ptr, capsule_name, _smv_pycapsule_deleter)
    except Exception:
        if capsule is None:
            _smv_deleter(dlm_tensor)
            _smv_versioned_deleter(dlm_tensor_ver)
        raise
    return capsule


cdef inline StridedMemoryView _smv_from_dlpack_capsule(object capsule, object exporting_obj):
    cdef void* data = NULL
    cdef DLTensor* dl_tensor = NULL
    cdef DLManagedTensorVersioned* dlm_tensor_ver = NULL
    cdef DLManagedTensor* dlm_tensor = NULL
    cdef bint is_readonly = False
    cdef const char* used_name = NULL
    if cpython.PyCapsule_IsValid(capsule, DLPACK_VERSIONED_TENSOR_UNUSED_NAME):
        data = cpython.PyCapsule_GetPointer(capsule, DLPACK_VERSIONED_TENSOR_UNUSED_NAME)
        dlm_tensor_ver = <DLManagedTensorVersioned*>data
        dl_tensor = &dlm_tensor_ver.dl_tensor
        is_readonly = bool((dlm_tensor_ver.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0)
        used_name = DLPACK_VERSIONED_TENSOR_USED_NAME
    elif cpython.PyCapsule_IsValid(capsule, DLPACK_TENSOR_UNUSED_NAME):
        data = cpython.PyCapsule_GetPointer(capsule, DLPACK_TENSOR_UNUSED_NAME)
        dlm_tensor = <DLManagedTensor*>data
        dl_tensor = &dlm_tensor.dl_tensor
        is_readonly = False
        used_name = DLPACK_TENSOR_USED_NAME
    else:
        raise BufferError("Invalid DLPack capsule")

    cpython.PyCapsule_SetName(capsule, used_name)

    cdef StridedMemoryView view = StridedMemoryView.__new__(StridedMemoryView)
    view.dl_tensor = dl_tensor
    view.metadata = capsule
    view.ptr = <intptr_t>(dl_tensor.data) + <intptr_t>(dl_tensor.byte_offset)
    view.readonly = is_readonly
    view.exporting_obj = exporting_obj
    if dl_tensor.device.device_type == _kDLCPU:
        view.device_id = -1
        view.is_device_accessible = False
    elif dl_tensor.device.device_type in (_kDLCUDA, _kDLCUDAHost, _kDLCUDAManaged):
        view.device_id = dl_tensor.device.device_id
        view.is_device_accessible = True
    else:
        raise BufferError("device not supported")
    return view


cdef int _smv_managed_tensor_allocator(
    DLTensor* prototype,
    DLManagedTensorVersioned** out,
    void* error_ctx,
    void (*SetError)(void* error_ctx, const char* kind, const char* message) noexcept,
) noexcept with gil:
    if out != NULL:
        out[0] = NULL
    if SetError != NULL:
        SetError(error_ctx, b"NotImplementedError", b"managed_tensor_allocator is not supported by StridedMemoryView")
    cpython.PyErr_SetString(NotImplementedError, b"managed_tensor_allocator is not supported by StridedMemoryView")
    return -1


cdef int _smv_managed_tensor_from_py_object_no_sync(
    void* py_object,
    DLManagedTensorVersioned** out,
) except -1 with gil:
    cdef DLManagedTensorVersioned* dlm_tensor_ver = NULL
    if out == NULL:
        raise RuntimeError("out cannot be NULL")
    out[0] = NULL
    cdef object obj = <object>py_object
    if not isinstance(obj, StridedMemoryView):
        raise TypeError("py_object must be a StridedMemoryView")
    try:
        dlm_tensor_ver = _smv_allocate_dlm_tensor_versioned()
        _smv_fill_managed_tensor_versioned(dlm_tensor_ver, <StridedMemoryView>obj)
    except BaseException:
        # Rollback must also run for KeyboardInterrupt.
        _smv_versioned_deleter(dlm_tensor_ver)
        raise
    out[0] = dlm_tensor_ver
    return 0


cdef int _smv_managed_tensor_to_py_object_no_sync(
    DLManagedTensorVersioned* tensor,
    void** out_py_object,
) except -1 with gil:
    if out_py_object == NULL:
        raise RuntimeError("out_py_object cannot be NULL")
    out_py_object[0] = NULL
    if tensor == NULL:
        raise RuntimeError("tensor cannot be NULL")
    cdef object capsule = cpython.PyCapsule_New(
        <void*>tensor,
        DLPACK_VERSIONED_TENSOR_UNUSED_NAME,
        _smv_pycapsule_deleter,
    )
    cdef object py_view = _smv_from_dlpack_capsule(capsule, capsule)
    cpython.Py_INCREF(py_view)
    out_py_object[0] = <void*>py_view
    return 0


cdef int _smv_dltensor_from_py_object_no_sync(
    void* py_object,
    DLTensor* out,
) except -1 with gil:
    if out == NULL:
        raise RuntimeError("out cannot be NULL")
    cdef object obj = <object>py_object
    if not isinstance(obj, StridedMemoryView):
        raise TypeError("py_object must be a StridedMemoryView")
    _smv_setup_dltensor_borrowed(out, <StridedMemoryView>obj)
    return 0


cdef int _smv_current_work_stream(
    _DLDeviceType device_type,
    int32_t device_id,
    void** out_current_stream,
) except -1 with gil:
    if out_current_stream == NULL:
        raise RuntimeError("out_current_stream cannot be NULL")
    # cuda.core has no global/current stream state today.
    out_current_stream[0] = NULL
    return 0


cdef void _init_smv_dlpack_exchange_api():
    global _SMV_DLPACK_EXCHANGE_API_INITED
    if _SMV_DLPACK_EXCHANGE_API_INITED:
        return
    _SMV_DLPACK_EXCHANGE_API.header.version.major = DLPACK_MAJOR_VERSION
    _SMV_DLPACK_EXCHANGE_API.header.version.minor = DLPACK_MINOR_VERSION
    _SMV_DLPACK_EXCHANGE_API.header.prev_api = NULL
    _SMV_DLPACK_EXCHANGE_API.managed_tensor_allocator = _smv_managed_tensor_allocator
    _SMV_DLPACK_EXCHANGE_API.managed_tensor_from_py_object_no_sync = _smv_managed_tensor_from_py_object_no_sync
    _SMV_DLPACK_EXCHANGE_API.managed_tensor_to_py_object_no_sync = _smv_managed_tensor_to_py_object_no_sync
    _SMV_DLPACK_EXCHANGE_API.dltensor_from_py_object_no_sync = _smv_dltensor_from_py_object_no_sync
    _SMV_DLPACK_EXCHANGE_API.current_work_stream = _smv_current_work_stream
    _SMV_DLPACK_EXCHANGE_API_INITED = True


_init_smv_dlpack_exchange_api()
# cdef classes are immutable types in Cython 3, so inject these attributes
# directly into the type dict.
(<dict>(<PyTypeObject*>StridedMemoryView).tp_dict)["__dlpack_c_exchange_api__"] = _SMV_DLPACK_EXCHANGE_API_CAPSULE
(<dict>(<PyTypeObject*>StridedMemoryView).tp_dict)["__c_dlpack_exchange_api__"] = _SMV_DLPACK_EXCHANGE_API_CAPSULE
PyType_Modified(<PyTypeObject*>StridedMemoryView)


cdef str get_simple_repr(obj):
    # TODO: better handling in np.dtype objects
    cdef object obj_class
    cdef str obj_repr
    if isinstance(obj, type):
        obj_class = obj
    else:
        obj_class = obj.__class__
    if obj_class.__module__ in (None, "builtins"):
        obj_repr = obj_class.__name__
    else:
        obj_repr = f"{obj_class.__module__}.{obj_class.__name__}"
    return obj_repr



cdef bint check_has_dlpack(obj) except*:
    cdef bint has_dlpack
    if hasattr(obj, "__dlpack__") and hasattr(obj, "__dlpack_device__"):
        has_dlpack = True
    elif hasattr(obj, "__cuda_array_interface__"):
        has_dlpack = False
    else:
        raise BufferError(
            "the input object does not support any data exchange protocol")
    return has_dlpack


cdef class _StridedMemoryViewProxy:
    cdef readonly:
        object obj
        bint has_dlpack

    def __init__(self, obj: object) -> None:
        self.obj = obj
        self.has_dlpack = check_has_dlpack(obj)

    cpdef StridedMemoryView view(self, stream_ptr=None):
        if self.has_dlpack:
            return StridedMemoryView.from_dlpack(self.obj, stream_ptr)
        else:
            return StridedMemoryView.from_cuda_array_interface(self.obj, stream_ptr)


cdef StridedMemoryView view_as_dlpack(obj, stream_ptr, view=None):
    cdef int dldevice, device_id
    cdef bint is_device_accessible, is_readonly = False
    is_device_accessible = False
    # Callers may pass an int-convertible stream wrapper (e.g. numba-cuda's
    # CUstream). Normalize it so the -1 and truthiness checks below see an int.
    if stream_ptr is not None:
        stream_ptr = int(stream_ptr)
    dldevice, device_id = obj.__dlpack_device__()
    if dldevice == _kDLCPU:
        if device_id != 0:
            raise ValueError(f"__dlpack_device__() reported device_id {device_id} for a kDLCPU tensor; expected 0")
        device_id = -1
        if stream_ptr is None:
            raise BufferError("stream=None is ambiguous with view()")
        elif stream_ptr == -1:
            stream_ptr = None
    elif dldevice == _kDLCUDA:
        if device_id < 0:
            raise ValueError(
                f"__dlpack_device__() reported device_id {device_id} for a kDLCUDA tensor; expected 0 or more")
        is_device_accessible = True
        # no need to check other stream values, it's a pass-through
        if stream_ptr is None:
            raise BufferError("stream=None is ambiguous with view()")
    elif dldevice in (_kDLCUDAHost, _kDLCUDAManaged):
        is_device_accessible = True
        # just do a pass-through without any checks, as pinned/managed memory can be
        # accessed on both host and device
    else:
        raise BufferError("device not supported")

    cdef object capsule
    try:
        capsule = obj.__dlpack__(
            stream=int(stream_ptr) if stream_ptr else None,
            max_version=(DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION))
    except TypeError:
        capsule = obj.__dlpack__(
            stream=int(stream_ptr) if stream_ptr else None)

    cdef void* data = NULL
    cdef DLTensor* dl_tensor = NULL
    cdef DLManagedTensorVersioned* dlm_tensor_ver
    cdef DLManagedTensor* dlm_tensor
    cdef const char *used_name = NULL
    if cpython.PyCapsule_IsValid(
            capsule, DLPACK_VERSIONED_TENSOR_UNUSED_NAME):
        data = cpython.PyCapsule_GetPointer(
            capsule, DLPACK_VERSIONED_TENSOR_UNUSED_NAME)
        dlm_tensor_ver = <DLManagedTensorVersioned*>data
        dl_tensor = &dlm_tensor_ver.dl_tensor
        is_readonly = bool((dlm_tensor_ver.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0)
        used_name = DLPACK_VERSIONED_TENSOR_USED_NAME
    elif cpython.PyCapsule_IsValid(
            capsule, DLPACK_TENSOR_UNUSED_NAME):
        data = cpython.PyCapsule_GetPointer(
            capsule, DLPACK_TENSOR_UNUSED_NAME)
        dlm_tensor = <DLManagedTensor*>data
        dl_tensor = &dlm_tensor.dl_tensor
        is_readonly = False
        used_name = DLPACK_TENSOR_USED_NAME
    else:
        raise ValueError(f"__dlpack__() returned {capsule!r}, not an unconsumed DLPack capsule")

    cpython.PyCapsule_SetName(capsule, used_name)

    cdef StridedMemoryView buf = StridedMemoryView() if view is None else view
    buf.dl_tensor = dl_tensor
    buf.metadata = capsule
    buf.ptr = <intptr_t>(dl_tensor.data) + <intptr_t>(dl_tensor.byte_offset)
    buf.device_id = device_id
    buf.is_device_accessible = is_device_accessible
    buf.readonly = is_readonly
    buf.exporting_obj = obj

    return buf


@functools.lru_cache
def _typestr2dtype(str typestr) -> numpy.dtype:
    return numpy.dtype(typestr)


@functools.lru_cache
def _typestr2itemsize(str typestr) -> int:
    return _typestr2dtype(typestr).itemsize


cdef object dtype_dlpack_to_numpy(DLDataType* dtype):
    cdef int bits = dtype.bits
    if dtype.lanes != 1:
        # TODO: return a NumPy structured dtype?
        raise NotImplementedError(
            f'vector dtypes (lanes={dtype.lanes}) is not supported')
    if dtype.code == kDLUInt:
        if bits == 8:
            np_dtype = numpy.uint8
        elif bits == 16:
            np_dtype = numpy.uint16
        elif bits == 32:
            np_dtype = numpy.uint32
        elif bits == 64:
            np_dtype = numpy.uint64
        else:
            raise TypeError('uint{} is not supported.'.format(bits))
    elif dtype.code == kDLInt:
        if bits == 8:
            np_dtype = numpy.int8
        elif bits == 16:
            np_dtype = numpy.int16
        elif bits == 32:
            np_dtype = numpy.int32
        elif bits == 64:
            np_dtype = numpy.int64
        else:
            raise TypeError('int{} is not supported.'.format(bits))
    elif dtype.code == kDLFloat:
        if bits == 16:
            np_dtype = numpy.float16
        elif bits == 32:
            np_dtype = numpy.float32
        elif bits == 64:
            np_dtype = numpy.float64
        else:
            raise TypeError('float{} is not supported.'.format(bits))
    elif dtype.code == kDLComplex:
        # TODO(leofang): support complex32
        if bits == 64:
            np_dtype = numpy.complex64
        elif bits == 128:
            np_dtype = numpy.complex128
        else:
            raise TypeError('complex{} is not supported.'.format(bits))
    elif dtype.code == kDLBool:
        if bits == 8:
            np_dtype = numpy.bool_
        else:
            raise TypeError(f'{bits}-bit bool is not supported')
    elif dtype.code == kDLBfloat:
        if bfloat16 is not None:
            np_dtype = numpy.dtype("bfloat16")
        else:
            raise NotImplementedError(
                'Support for bfloat16 within cuda-core requires `ml_dtypes`'
                'to be installed.'
            )
    else:
        raise TypeError('Unsupported dtype. dtype code: {}'.format(dtype.code))

    # We want the dtype object not just the type object
    return numpy.dtype(np_dtype)


cpdef StridedMemoryView view_as_cai(obj, stream_ptr, view=None):
    cdef dict cai_data = obj.__cuda_array_interface__
    if cai_data.get("version", 0) < 3:
        raise BufferError("only CUDA Array Interface v3 or above is supported")
    if cai_data.get("mask") is not None:
        raise BufferError("mask is not supported")
    if stream_ptr is None:
        raise BufferError("stream=None is ambiguous with view()")

    cdef StridedMemoryView buf = StridedMemoryView() if view is None else view
    buf.exporting_obj = obj
    buf.metadata = cai_data
    buf.dl_tensor = NULL
    # Validate shape/strides/typestr eagerly so constructor paths fail fast.
    buf.get_layout()
    buf.ptr, buf.readonly = cai_data["data"]
    buf.is_device_accessible = True
    if buf.ptr != 0:
        buf.device_id = handle_return(
            driver.cuPointerGetAttribute(
                driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                buf.ptr))
    else:
        buf.device_id = handle_return(driver.cuCtxGetDevice())

    cdef intptr_t producer_s, consumer_s
    cdef EventHandle h_event
    stream_ptr = int(stream_ptr)
    if stream_ptr != -1:
        stream = cai_data.get("stream")
        if stream is not None:
            producer_s = <intptr_t>(stream)
            consumer_s = <intptr_t>(stream_ptr)
            if producer_s <= 0:
                raise ValueError(
                    f"__cuda_array_interface__ reported stream {stream}; expected None or a positive stream handle")
            # establish stream order
            if producer_s != consumer_s:
                with nogil:
                    # The event must belong to the producer stream's context to
                    # be recorded on it, whatever context is current here.
                    h_event = create_event_handle_for_stream(
                        <cydriver.CUstream>producer_s, cydriver.CUevent_flags.CU_EVENT_DISABLE_TIMING)
                    if not h_event:
                        HANDLE_RETURN(get_last_error())
                    HANDLE_RETURN(cydriver.cuEventRecord(
                        as_cu(h_event), <cydriver.CUstream>producer_s))
                    HANDLE_RETURN(cydriver.cuStreamWaitEvent(
                        <cydriver.CUstream>consumer_s, as_cu(h_event), 0))
        elif _is_torch_tensor(obj):
            # PyTorch's __cuda_array_interface__ reports version 2 and
            # omits the "stream" field, so the standard CAI sync path
            # above is a no-op for torch tensors.  This is unsafe: the
            # consumer has no guarantee that the producer's work is
            # visible.  We fix this by querying PyTorch's current CUDA
            # stream via the AOTI stable C ABI and performing the same
            # event-based stream ordering.
            _get_tensor_bridge().sync_torch_stream(
                buf.device_id, <intptr_t>(stream_ptr))

    return buf


cpdef StridedMemoryView view_as_array_interface(obj, view=None):
    cdef dict data = obj.__array_interface__
    if data.get("version", 0) < 3:
        raise BufferError("only NumPy Array Interface v3 or above is supported")
    if data.get("mask") is not None:
        raise BufferError("mask is not supported")

    cdef StridedMemoryView buf = StridedMemoryView() if view is None else view
    buf.exporting_obj = obj
    buf.metadata = data
    buf.dl_tensor = NULL
    # Validate shape/strides/typestr eagerly so constructor paths fail fast.
    buf.get_layout()
    buf.ptr, buf.readonly = data["data"]
    buf.is_device_accessible = False
    buf.device_id = -1
    return buf


def args_viewable_as_strided_memory(arg_indices: tuple[int, ...]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Decorator to create proxy objects to :obj:`StridedMemoryView` for the
    specified positional arguments.

    This allows array/tensor attributes to be accessed inside the function
    implementation, while keeping the function body array-library-agnostic (if
    desired).

    Inside the decorated function, the specified arguments become instances
    of an (undocumented) proxy type, regardless of its original source. A
    :obj:`StridedMemoryView` instance can be obtained by passing the (consumer)
    stream pointer (as a Python `int`) to the proxies's ``view()`` method. For
    example:

    .. code-block:: python

        @args_viewable_as_strided_memory((1,))
        def my_func(arg0, arg1, arg2, stream: Stream):
            # arg1 can be any object supporting DLPack or CUDA Array Interface
            view = arg1.view(stream.handle)
            assert isinstance(view, StridedMemoryView)
            ...

    Parameters
    ----------
    arg_indices : tuple
        The indices of the target positional arguments.
    """
    def wrapped_func_with_indices(func: "Callable") -> "Callable":
        @functools.wraps(func)
        def wrapped_func(*args, **kwargs) -> object:
            args = list(args)
            cdef int idx
            for idx in arg_indices:
                args[idx] = _StridedMemoryViewProxy(args[idx])
            return func(*args, **kwargs)
        return wrapped_func
    return wrapped_func_with_indices


cdef inline _StridedLayout layout_from_dlpack(DLTensor* dl_tensor):
    cdef _StridedLayout layout = _StridedLayout.__new__(_StridedLayout)
    cdef int nbits = dl_tensor.dtype.bits * dl_tensor.dtype.lanes
    cdef int itemsize = nbits >> 3
    if (itemsize << 3) != nbits:
        raise ValueError("dl_tensor.dtype.bits must be a multiple of 8")
    layout.init_from_ptr(dl_tensor.ndim, dl_tensor.shape, dl_tensor.strides, itemsize)
    return layout


cdef _StridedLayout layout_from_cai(object metadata):
    cdef _StridedLayout layout = _StridedLayout.__new__(_StridedLayout)
    cdef object shape = metadata["shape"]
    cdef object strides = metadata.get("strides")
    cdef int itemsize = _typestr2itemsize(metadata["typestr"])
    layout.init_from_tuple(shape, strides, itemsize, True)
    return layout


cdef inline intptr_t get_data_ptr(object buffer, _StridedLayout layout) except? 0:
    return <intptr_t>(int(buffer.handle)) + layout.get_slice_offset_in_bytes()


cdef inline int view_buffer_strided(
    StridedMemoryView view,
    object buffer,
    _StridedLayout layout,
    object dtype,
    bint is_readonly,
) except -1:
    if isinstance(buffer, Buffer):
        Buffer_check_open(<cyBuffer>buffer)
    if dtype is not None:
        dtype = numpy.dtype(dtype)
        if dtype.itemsize != layout.itemsize:
            raise ValueError(
                f"The dtype's itemsize ({dtype.itemsize}) does not match the layout's "
                f"itemsize ({layout.itemsize})."
            )
    # Check the layout's offset range [min_offset, max_offset] fits
    # within the [0, buffer.size - 1] range.
    # The required_size_in_bytes fails if min_offset < 0.
    # NB. For external memory, both positive and negative offsets can be valid,
    # but for a proper check we'd need to know both size and data offset,
    # while neither is reported by the packages.
    cdef bint is_allocated = buffer.memory_resource is not None
    if is_allocated and buffer.size < layout.get_required_size_in_bytes():
        raise ValueError(
            f"Buffer size is too small for the layout. "
            f"Expected at least {layout.get_required_size_in_bytes()} bytes, "
            f"got {buffer.size} bytes."
        )
    # set the public attributes
    view.ptr = get_data_ptr(buffer, layout)
    view.device_id = buffer.device_id
    view.is_device_accessible = buffer.is_device_accessible
    view.readonly = is_readonly
    view.exporting_obj = view._buffer = buffer
    # no dlpack/cai metadata
    view.dl_tensor = NULL
    view.metadata = None
    # we get the layout from the caller
    view._layout = layout
    view._dtype = dtype
    return 0
