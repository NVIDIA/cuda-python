# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""DLPack tests for ``StridedMemoryView``: export/import round-trips, capsule +
deleter paths, ``from_dlpack`` error handling, and the
``__dlpack_c_exchange_api__`` C exchange-API helpers driven through ctypes.
"""

import ctypes
import gc
import weakref
from pathlib import Path

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None
import numpy as np
import pytest

from cuda.bindings import driver
from cuda.core._dlpack import DLDeviceType
from cuda.core.utils import StridedMemoryView

_PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = (ctypes.py_object, ctypes.c_char_p)
_PyCapsule_IsValid.restype = ctypes.c_int

_Py_DecRef = ctypes.pythonapi.Py_DecRef
_Py_DecRef.argtypes = (ctypes.c_void_p,)
_Py_DecRef.restype = None

_NUMPY_NATIVE_DLPACK_DTYPES = (
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.float16,
    np.float32,
    np.float64,
    np.complex64,
    np.complex128,
    np.bool_,
)
if ml_dtypes is not None:
    # Supported on NumPy 2.5 and ml_dtypes (probably) 0.5.5+. On older stacks the
    # per-test probe skips it, since NumPy's __dlpack__ doesn't reliably export
    # ml_dtypes-extended dtypes (covered separately via jax/torch).
    _NUMPY_NATIVE_DLPACK_DTYPES += (ml_dtypes.bfloat16,)


def _assert_dlpack_export_roundtrip(src):
    # Skip only if NumPy itself can't round-trip this dtype/shape; past the
    # probe, a failure on our view is a regression, not an env limitation.
    try:
        np.from_dlpack(src)
    except (BufferError, TypeError, RuntimeError) as e:
        pytest.skip(f"NumPy does not support DLPack for {src.dtype} {src.shape}: {e}")
    view = StridedMemoryView.from_any_interface(src, stream_ptr=-1)
    out = np.from_dlpack(view)
    assert out.dtype == src.dtype
    assert out.shape == src.shape
    assert np.array_equal(out, src)


@pytest.mark.parametrize("dtype", _NUMPY_NATIVE_DLPACK_DTYPES)
def test_dlpack_export_roundtrip_dtypes(dtype):
    """Export every NumPy-native DLPack dtype through ``StridedMemoryView.__dlpack__``."""
    _assert_dlpack_export_roundtrip(np.zeros((2, 3), dtype=dtype))


@pytest.mark.agent_authored(model="glm-5.3")
def test_dlpack_export_bfloat16_roundtrip(init_cuda):
    """bfloat16 views export as kDLBfloat and re-import as bfloat16 (#3337).

    This test becomes unnecessary when `_assert_dlpack_export_roundtrip`
    starts testing bfloat16, which should be `ml_dtypes>0.6.0`.
    """
    if ml_dtypes is None:
        pytest.skip("ml_dtypes is not installed")
    src = np.zeros((2, 3), dtype=np.uint16)
    view = StridedMemoryView.from_any_interface(src, stream_ptr=-1).view(dtype=np.dtype(ml_dtypes.bfloat16))
    imported = StridedMemoryView.from_dlpack(view, stream_ptr=-1)
    assert imported.dtype == np.dtype(ml_dtypes.bfloat16)
    assert imported.shape == (2, 3)
    assert imported.ptr == view.ptr
    # Pin the exported type code and bit width directly: the importer maps
    # kDLBfloat to bfloat16 without checking bits (kDLBfloat = 4 in dlpack.h).
    capsule = view.__dlpack__()
    dlm = ctypes.cast(_PyCapsule_GetPointer(capsule, b"dltensor"), ctypes.POINTER(_DLManagedTensor))
    exported_dtype = dlm.contents.dl_tensor.dtype
    assert exported_dtype.code == 4
    assert exported_dtype.bits == 16


@pytest.mark.parametrize(
    "shape",
    [pytest.param((), id="scalar"), pytest.param((0, 3), id="empty")],
)
def test_dlpack_export_roundtrip_special_shapes(shape):
    """Export scalar and zero-volume shapes through ``StridedMemoryView.__dlpack__``."""
    _assert_dlpack_export_roundtrip(np.zeros(shape, dtype=np.complex128))


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_export_array_interface_reports_cpu(init_cuda):
    """An array-interface view without a DLPack tensor exports as CPU memory."""
    src = np.arange(6, dtype=np.int32)
    view = StridedMemoryView.from_array_interface(src)
    assert view.is_device_accessible is False
    assert view.device_id == -1
    assert view.__dlpack_device__() == (int(DLDeviceType.kDLCPU), 0)
    assert np.array_equal(np.from_dlpack(view), src)


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_view_of_buffer_reuses_exporting_buffer(init_cuda):
    """Re-viewing a Buffer-imported tensor reuses the original Buffer owner."""
    buffer = init_cuda.memory_resource.allocate(16, stream=init_cuda.default_stream)
    try:
        view = StridedMemoryView.from_dlpack(buffer, stream_ptr=-1)
        adjusted = view.view(dtype=np.uint8)
        assert adjusted.exporting_obj is buffer
        assert adjusted.ptr == int(buffer.handle)
        del adjusted, view
    finally:
        buffer.close()


class _EphemeralDLPackExporter:
    """CPU exporter whose capsule is the only owner of a freshly created array."""

    def __init__(self):
        self.array_ref = None

    def __dlpack_device__(self):
        return (int(DLDeviceType.kDLCPU), 0)

    def __dlpack__(self, **kwargs):
        array = np.arange(4, dtype=np.int32)
        self.array_ref = weakref.ref(array)
        return array.__dlpack__(**kwargs)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_dlpack_derived_view_keeps_capsule_owned_storage_alive(init_cuda):
    """A derived view keeps capsule-owned storage alive until the last view is released."""
    exporter = _EphemeralDLPackExporter()
    original = StridedMemoryView.from_dlpack(exporter, stream_ptr=-1)
    derived = original.view(dtype=original.dtype)
    ptr = original.ptr
    del original
    gc.collect()

    # Check liveness before reading, so a regression fails without touching freed memory.
    assert exporter.array_ref() is not None
    assert derived.ptr == ptr
    assert np.from_dlpack(derived).tolist() == [0, 1, 2, 3]

    del derived
    # No gc.collect(): the capsule must be released by reference counting, not a cycle.
    assert exporter.array_ref() is None


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_dlpack_view_collected_in_reference_cycle_releases_storage():
    """A view collected by the cyclic GC still calls the producer's deleter."""
    exporter = _EphemeralDLPackExporter()
    view = StridedMemoryView.from_dlpack(exporter, stream_ptr=-1)
    # The view is tracked before the list, so the collector clears the view
    # first instead of freeing it through the list's clear.
    cycle = [view]
    cycle.append(cycle)
    del view, cycle
    gc.collect()

    assert exporter.array_ref() is None


def test_dlpack_export_unversioned_capsule_and_deleter():
    """``__dlpack__()`` with no ``max_version`` yields an *unversioned* unused
    DLPack capsule; dropping it unconsumed runs ``_smv_pycapsule_deleter`` on
    the non-versioned branch (freeing the managed tensor)."""
    src = np.arange(6, dtype=np.int32)
    view = StridedMemoryView.from_any_interface(src, stream_ptr=-1)
    capsule = view.__dlpack__()
    assert _PyCapsule_IsValid(capsule, b"dltensor") == 1
    assert _PyCapsule_IsValid(capsule, b"dltensor_versioned") == 0
    del capsule  # unconsumed -> deleter frees dlm_tensor


def test_dlpack_export_versioned_capsule_and_deleter():
    """``__dlpack__(max_version=(1, 0))`` yields a *versioned* unused capsule;
    dropping it unconsumed runs the versioned ``_smv_pycapsule_deleter`` branch."""
    src = np.arange(6, dtype=np.int32)
    view = StridedMemoryView.from_any_interface(src, stream_ptr=-1)
    capsule = view.__dlpack__(max_version=(1, 0))
    assert _PyCapsule_IsValid(capsule, b"dltensor_versioned") == 1
    assert _PyCapsule_IsValid(capsule, b"dltensor") == 0
    del capsule  # unconsumed -> versioned deleter frees dlm_tensor_ver


def test_from_dlpack_cpu_stream_none_ambiguous():
    """A CPU DLPack source with ``stream_ptr=None`` is rejected as ambiguous."""
    src = np.arange(4, dtype=np.float32)
    with pytest.raises(BufferError, match="stream=None is ambiguous"):
        StridedMemoryView.from_dlpack(src, stream_ptr=None)


class _StreamHandleLike:
    """Stand-in for a third-party stream wrapper such as numba-cuda's ``CUstream``.

    It is int-convertible but has no ``__bool__``/``__len__``, so it is always
    truthy even when it wraps 0.
    """

    def __init__(self, value):
        self._value = value

    def __int__(self):
        return self._value


class _RecordingDLPackSource:
    """CPU DLPack exporter that records the ``stream`` it was asked for."""

    def __init__(self, array):
        self._array = array
        self.streams = []

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()

    def __dlpack__(self, *, stream=None, **kwargs):
        self.streams.append(stream)
        return self._array.__dlpack__(stream=stream, **kwargs)


def _view_via_constructor(src, stream_ptr):
    with pytest.warns(DeprecationWarning, match="Constructing a StridedMemoryView directly"):
        return StridedMemoryView(src, stream_ptr)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize("handle_value", [0, -1], ids=["zero", "opt-out"])
@pytest.mark.parametrize(
    "make_view",
    [
        StridedMemoryView.from_dlpack,
        StridedMemoryView.from_any_interface,
        _view_via_constructor,
    ],
    ids=["from_dlpack", "from_any_interface", "constructor"],
)
def test_cpu_dlpack_accepts_int_convertible_stream_ptr(make_view, handle_value):
    """A truthy int-convertible stream wrapper is coerced before ``__dlpack__``.

    CPU exporters such as NumPy only accept ``stream=None``. A wrapper around
    0 (or the -1 opt-out) must be treated as the integer it wraps, not as an
    opaque truthy object forwarded to ``__dlpack__`` as a stream.
    """
    src = _RecordingDLPackSource(np.arange(4, dtype=np.float32))

    view = make_view(src, _StreamHandleLike(handle_value))

    assert src.streams == [None]
    assert view.shape == (4,)


def test_from_dlpack_unsupported_device_type():
    """``view_as_dlpack`` rejects a DLPack device that is neither CPU, CUDA,
    CUDA-pinned, nor CUDA-managed before ever calling ``__dlpack__``."""

    class _FakeUnsupportedDevice:
        def __dlpack_device__(self):
            return (7, 0)  # e.g. kDLVulkan -- unsupported by cuda.core

        def __dlpack__(self, **kwargs):
            raise AssertionError("__dlpack__ must not be reached")

    with pytest.raises(BufferError, match="device not supported"):
        StridedMemoryView.from_dlpack(_FakeUnsupportedDevice(), stream_ptr=0)


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_from_dlpack_cuda_stream_none_ambiguous():
    """A CUDA DLPack source requires an explicit consumer stream."""

    class _FakeCudaDevice:
        def __dlpack_device__(self):
            return (int(DLDeviceType.kDLCUDA), 0)

        def __dlpack__(self, **kwargs):
            raise AssertionError("__dlpack__ must not be reached")

    with pytest.raises(BufferError, match="stream=None is ambiguous"):
        StridedMemoryView.from_dlpack(_FakeCudaDevice(), stream_ptr=None)


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize(("device_type", "device_id"), [(DLDeviceType.kDLCPU, 1), (DLDeviceType.kDLCUDA, -1)])
def test_from_dlpack_rejects_invalid_device_id(device_type, device_id):
    """A device ordinal the DLPack device type cannot have is rejected."""

    class _FakeInvalidDeviceId:
        def __dlpack_device__(self):
            return (int(device_type), device_id)

        def __dlpack__(self, **kwargs):
            raise AssertionError("__dlpack__ must not be reached")

    with pytest.raises(ValueError, match=f"reported device_id {device_id}"):
        StridedMemoryView.from_dlpack(_FakeInvalidDeviceId(), stream_ptr=-1)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_from_dlpack_rejects_non_capsule():
    """``__dlpack__`` must return an unconsumed DLPack capsule."""

    class _FakeNonCapsule:
        def __dlpack_device__(self):
            return (int(DLDeviceType.kDLCPU), 0)

        def __dlpack__(self, **kwargs):
            return object()

    with pytest.raises(ValueError, match="not an unconsumed DLPack capsule"):
        StridedMemoryView.from_dlpack(_FakeNonCapsule(), stream_ptr=-1)


class _DLPackNoMaxVersion:
    """Wraps a StridedMemoryView but rejects the ``max_version`` kwarg, forcing the
    TypeError fallback in ``view_as_dlpack`` and an *unversioned* capsule import.

    Backed by a StridedMemoryView (not NumPy directly) so the test stays valid
    even if NumPy eventually stops exporting unversioned (0.x) DLPack capsules."""

    def __init__(self, arr):
        self._arr = StridedMemoryView.from_any_interface(arr, stream_ptr=-1)
        self.max_versions = []  # max_version seen on each __dlpack__ call, in order

    def __dlpack_device__(self):
        return self._arr.__dlpack_device__()

    def __dlpack__(self, *, stream=None, max_version=None, **kwargs):
        self.max_versions.append(max_version)
        if max_version is not None:
            raise TypeError("max_version is not supported")
        return self._arr.__dlpack__(stream=stream)


def test_from_dlpack_typeerror_fallback_unversioned_import():
    """When ``__dlpack__(max_version=...)`` raises TypeError, view_as_dlpack
    retries without it and imports the resulting unversioned capsule; the view
    then owns that capsule and frees it on ``__dealloc__``."""
    src = np.arange(6, dtype=np.int32)
    wrapper = _DLPackNoMaxVersion(src)
    view = StridedMemoryView.from_dlpack(wrapper, stream_ptr=-1)
    # Guard the TypeError fallback path: versioned attempt, then legacy retry.
    assert len(wrapper.max_versions) == 2, f"expected versioned attempt + retry, got {wrapper.max_versions}"
    assert isinstance(wrapper.max_versions[0], tuple)  # versioned attempt was made
    assert wrapper.max_versions[1] is None  # fallback retried without max_version
    assert view.ptr == src.ctypes.data
    out = np.from_dlpack(view)
    assert np.array_equal(out, src)
    del view  # exercise __dealloc__ on the imported (used) unversioned capsule


@pytest.fixture(scope="module")
def torch_module():
    # Module scope checks Torch before function-scoped CUDA setup.
    return pytest.importorskip("torch", minversion="2.3")


@pytest.mark.parametrize("entry", ["from_dlpack", "from_any_interface", "from_array_interface"])
@pytest.mark.parametrize("module", ["application_adapter", "torch_adapter", "torch.adapters", "torchvision.adapters"])
@pytest.mark.parametrize("has_data_ptr", [False, True])
@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.torch
def test_protocol_adapter_uses_protocol_on_first_and_cached_import(entry, module, has_data_ptr, torch_module):
    """Non-Tensor adapters retain their protocol routing on repeated imports."""

    def dlpack(self, **kwargs):
        self.calls["dlpack"] += 1
        return self.array.__dlpack__(**kwargs)

    def array_interface(self):
        self.calls["array"] += 1
        return self.array.__array_interface__

    namespace = {
        "__module__": module,
        "__dlpack_device__": lambda self: self.array.__dlpack_device__(),
        "__dlpack__": dlpack,
        "__array_interface__": property(array_interface),
    }
    if has_data_ptr:
        namespace["data_ptr"] = lambda self: self.array.ctypes.data
    adapter_type = type("ProtocolAdapter", (), namespace)
    for _ in range(2):
        adapter = adapter_type()
        adapter.array = np.arange(4, dtype=np.int32)
        adapter.calls = {"dlpack": 0, "array": 0}
        kwargs = {} if entry == "from_array_interface" else {"stream_ptr": -1}
        view = getattr(StridedMemoryView, entry)(adapter, **kwargs)
        assert view.ptr == adapter.array.ctypes.data
        np.testing.assert_array_equal(np.from_dlpack(view), adapter.array)
        assert adapter.calls["array" if entry == "from_array_interface" else "dlpack"] > 0
        assert adapter.calls["dlpack" if entry == "from_array_interface" else "array"] == 0


@pytest.mark.parametrize("entry", ["from_dlpack", "from_any_interface"])
@pytest.mark.parametrize("legacy_dlpack", [False, True])
@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.torch
def test_class_proxy_is_not_a_native_tensor(entry, legacy_dlpack, torch_module):
    """A proxy advertising Tensor through __class__ still uses its DLPack protocol."""
    from cuda_python_test_helpers.subprocess_runner import run_python_snippet
    from helpers.child_processes import child_timeout_sec

    code = f"""import sys,ctypes,numpy as np,torch
from cuda.core.utils import StridedMemoryView
if sys.platform == "win32":
    ctypes.windll.kernel32.SetErrorMode(3)
class Proxy:
    __module__ = "torch_adapter"

    @property
    def __class__(self):
        return torch.Tensor

    def data_ptr(self):
        return self.array.ctypes.data

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        self.calls += 1
        if {legacy_dlpack!r} and "max_version" in kwargs:
            raise TypeError("max_version is not supported")
        return self.array.__dlpack__(**kwargs)

adapter = Proxy()
adapter.array = np.arange(4, dtype=np.int32)
adapter.calls = 0
assert isinstance(adapter, torch.Tensor)
assert not issubclass(type(adapter), torch.Tensor)
view = getattr(StridedMemoryView, {entry!r})(adapter, stream_ptr=-1)
np.testing.assert_array_equal(np.from_dlpack(view), adapter.array)
assert adapter.calls > 0
"""
    run_python_snippet(code, timeout=child_timeout_sec(), extra_env={"PYTHONFAULTHANDLER": "1"})


@pytest.mark.parametrize("entry", ["from_dlpack", "from_any_interface"])
@pytest.mark.parametrize(
    ("module", "legacy_dlpack"),
    [(None, False), ("torch_custom", False), ("application_tensor", False), ("application_tensor", True)],
)
@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.torch
def test_real_tensor_and_subclasses_keep_existing_routes(entry, module, legacy_dlpack, torch_module):
    """Real Tensors and subclasses preserve their data and existing import routes."""
    torch = torch_module
    calls = []

    def dlpack(self, **kwargs):
        calls.append(kwargs)
        if legacy_dlpack and "max_version" in kwargs:
            raise TypeError("max_version is not supported")
        return torch.Tensor.__dlpack__(self, **kwargs)

    array = torch.arange(4, dtype=torch.int32)
    if module is not None:
        tensor_type = type("TensorSubclass", (torch.Tensor,), {"__module__": module, "__dlpack__": dlpack})
        array = array.as_subclass(tensor_type)
    for _ in range(2):
        calls_before = len(calls)
        view = getattr(StridedMemoryView, entry)(array, stream_ptr=-1)
        assert view.ptr == array.data_ptr()
        np.testing.assert_array_equal(np.from_dlpack(view), np.arange(4, dtype=np.int32))
        if module == "application_tensor":
            assert len(calls) > calls_before
        else:
            assert len(calls) == calls_before


@pytest.mark.parametrize("entry", ["from_cuda_array_interface", "from_any_interface"])
@pytest.mark.parametrize("module", ["application_cuda", "torch_cuda_adapter", "torchvision.adapters"])
@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.torch
def test_cuda_adapter_uses_real_device_storage(init_cuda, entry, module, torch_module):
    """Torch-looking CAI adapters import real device storage through their protocol."""
    source = np.arange(4, dtype=np.int32)
    buffer = init_cuda.allocate(source.nbytes, stream=init_cuda.default_stream)
    try:
        init_cuda.sync()
        ptr = int(buffer.handle)
        (status,) = driver.cuMemcpyHtoD(ptr, source.ctypes.data, source.nbytes)
        assert int(status) == 0
        calls = []

        def interface(self):
            calls.append(True)
            return {"shape": (4,), "strides": None, "typestr": source.dtype.str, "data": (ptr, False), "version": 3}

        adapter_type = type(
            "CudaAdapter",
            (),
            {"__module__": module, "data_ptr": lambda _self: ptr, "__cuda_array_interface__": property(interface)},
        )
        for _ in range(2):
            view = getattr(StridedMemoryView, entry)(adapter_type(), stream_ptr=-1)
            assert view.ptr == ptr
            actual = np.empty_like(source)
            (status,) = driver.cuMemcpyDtoH(actual.ctypes.data, view.ptr, actual.nbytes)
            assert int(status) == 0
            np.testing.assert_array_equal(actual, source)
        assert len(calls) > 0
    finally:
        buffer.close()


@pytest.mark.agent_authored(model="gpt-6")
def test_protocol_import_does_not_load_torch():
    """A Torch-looking protocol adapter imports successfully without importing Torch."""
    from cuda_python_test_helpers.subprocess_runner import run_python_snippet
    from helpers.child_processes import child_timeout_sec

    code = """import sys,numpy as np
from cuda.core.utils import StridedMemoryView
assert "torch" not in sys.modules
class Adapter:
 __module__="torch_adapter"
 def __init__(self):self.array=np.arange(4,dtype=np.int32)
 def data_ptr(self):return self.array.ctypes.data
 def __dlpack_device__(self):return self.array.__dlpack_device__()
 def __dlpack__(self,**kwargs):return self.array.__dlpack__(**kwargs)
x=Adapter();v=StridedMemoryView.from_dlpack(x,stream_ptr=-1)
np.testing.assert_array_equal(np.from_dlpack(v),x.array)
assert "torch" not in sys.modules
"""
    run_python_snippet(code, timeout=child_timeout_sec(), extra_env={"PYTHONFAULTHANDLER": "1"})


@pytest.mark.parametrize("entry", ["from_dlpack", "from_any_interface", "from_array_interface"])
@pytest.mark.parametrize(
    ("module", "has_data_ptr"),
    [("application_adapter", False), ("application_adapter", True), ("torch_adapter", False)],
)
@pytest.mark.agent_authored(model="gpt-6")
def test_protocol_import_keeps_unrelated_torch_module_lazy(entry, module, has_data_ptr):
    """Protocol adapters outside the Torch candidate filter do not initialize lazy Torch."""
    from cuda_python_test_helpers.subprocess_runner import run_python_snippet
    from helpers.child_processes import child_timeout_sec

    code = f"""import importlib.abc
import importlib.util
import sys
import numpy as np
from cuda.core.utils import StridedMemoryView

class RaisingTorchLoader(importlib.abc.Loader):
    def __init__(self):
        self.calls = 0
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        self.calls += 1
        raise AssertionError("Unrelated protocol import initialized Torch")

loader = RaisingTorchLoader()
spec = importlib.util.spec_from_loader("torch", importlib.util.LazyLoader(loader))
torch_module = importlib.util.module_from_spec(spec)
sys.modules["torch"] = torch_module
spec.loader.exec_module(torch_module)

class Adapter:
    __module__ = {module!r}
    def __init__(self):
        self.array = np.arange(4, dtype=np.int32)
    def __dlpack_device__(self):
        return self.array.__dlpack_device__()
    def __dlpack__(self, **kwargs):
        return self.array.__dlpack__(**kwargs)
    @property
    def __array_interface__(self):
        return self.array.__array_interface__

if {has_data_ptr!r}:
    Adapter.data_ptr = lambda self: self.array.ctypes.data
adapter = Adapter()
if {entry!r} == "from_array_interface":
    view = StridedMemoryView.from_array_interface(adapter)
else:
    view = getattr(StridedMemoryView, {entry!r})(adapter, stream_ptr=-1)
assert view.ptr == adapter.array.ctypes.data
np.testing.assert_array_equal(np.from_dlpack(view), adapter.array)
assert loader.calls == 0
"""
    run_python_snippet(code, timeout=child_timeout_sec(), extra_env={"PYTHONFAULTHANDLER": "1"})


@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.torch
def test_torch_tensor_type_lookup_is_cached(torch_module):
    """Distinct candidate types reuse Torch metadata after a protocol-only import."""
    from cuda_python_test_helpers.subprocess_runner import run_python_snippet
    from helpers.child_processes import child_timeout_sec

    code = """import sys
import types
import numpy as np
from cuda.core.utils import StridedMemoryView

class Adapter:
    def __init__(self):
        self.array = np.arange(4, dtype=np.int32)
    def data_ptr(self):
        return self.array.ctypes.data
    def __dlpack_device__(self):
        return self.array.__dlpack_device__()
    def __dlpack__(self, **kwargs):
        return self.array.__dlpack__(**kwargs)

def import_adapter():
    adapter = type("Adapter", (Adapter,), {"__module__": "torch_adapter"})()
    view = StridedMemoryView.from_dlpack(adapter, stream_ptr=-1)
    np.testing.assert_array_equal(np.from_dlpack(view), adapter.array)

assert "torch" not in sys.modules
import_adapter()
assert "torch" not in sys.modules
import torch

lookups = {"Tensor": 0, "__version__": 0}
class TrackedTorch(types.ModuleType):
    def __getattribute__(self, name):
        if name in lookups:
            lookups[name] += 1
        return super().__getattribute__(name)

original_type = type(torch)
torch.__class__ = TrackedTorch
try:
    import_adapter()
    assert lookups["Tensor"] == 1
    first_lookups = lookups.copy()
    for _ in range(2):
        import_adapter()
        assert lookups == first_lookups, lookups
finally:
    torch.__class__ = original_type

array = torch.arange(4, dtype=torch.int32)
view = StridedMemoryView.from_dlpack(array, stream_ptr=-1)
assert view.ptr == array.data_ptr()
np.testing.assert_array_equal(np.from_dlpack(view), np.arange(4, dtype=np.int32))
"""
    run_python_snippet(code, timeout=child_timeout_sec(), extra_env={"PYTHONFAULTHANDLER": "1"})


# ---------------------------------------------------------------------------
# DLPack C exchange API (`__dlpack_c_exchange_api__`)
#
# Drive the C function pointers exposed by the capsule the way a native
# consumer would, exercising the StridedMemoryView exchange-API implementation.
# Pointers use PYFUNCTYPE so a failing call raises its real Python exception
# (TypeError/RuntimeError/NotImplementedError).
#
# dlpack.h documents every `*_no_sync` entry point as returning "-1 on failure
# with a Python exception set", so every failure below is asserted with
# `pytest.raises`. A test that settles for `assert rc == -1` would be asserting a
# contract violation, not the contract.
# ---------------------------------------------------------------------------

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = (ctypes.py_object, ctypes.c_char_p)
_PyCapsule_GetPointer.restype = ctypes.c_void_p


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _DLPackExchangeAPIHeader(ctypes.Structure):
    _fields_ = [("version", _DLPackVersion), ("prev_api", ctypes.c_void_p)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class _DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", _DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


# ---------------------------------------------------------------------------
# DLPack capsule validation
# ---------------------------------------------------------------------------

# DLPACK_FLAG_BITMASK_READ_ONLY in dlpack.h.
_FLAG_READ_ONLY = 1 << 0


class _VersionedCapsuleExport:
    def __init__(self, base, capsule):
        self.base = base
        self.capsule = capsule

    def __dlpack_device__(self):
        return self.base.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        return self.capsule


def _retag_capsule_device(capsule, device_type):
    """Retag an unconsumed DLPack capsule as CUDA host or managed memory."""
    # Keep the fake producer self-consistent: DLPack requires the capsule's
    # device type to agree with __dlpack_device__.
    if _PyCapsule_IsValid(capsule, b"dltensor_versioned"):
        name, managed_cls = b"dltensor_versioned", _DLManagedTensorVersioned
    else:
        name, managed_cls = b"dltensor", _DLManagedTensor
    dlm = ctypes.cast(_PyCapsule_GetPointer(capsule, name), ctypes.POINTER(managed_cls))
    dlm.contents.dl_tensor.device.device_type = int(device_type)
    return capsule


@pytest.mark.parametrize(
    "device_type",
    [
        pytest.param(DLDeviceType.kDLCUDAHost, id="cuda-host"),
        pytest.param(DLDeviceType.kDLCUDAManaged, id="cuda-managed"),
    ],
)
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_from_dlpack_cuda_host_or_managed_stream_none_passthrough(device_type):
    """CUDA-host and managed producers receive stream_ptr=None unchanged."""
    src = np.arange(4, dtype=np.float32)
    received_streams = []

    class _Export:
        def __dlpack_device__(self):
            return (int(device_type), 0)

        def __dlpack__(self, stream=None, max_version=None, **kwargs):
            received_streams.append(stream)
            # Host memory retagged as pinned/managed, so the capsule reports the
            # same device as __dlpack_device__ and the view stays importable here.
            base = StridedMemoryView.from_array_interface(src)
            capsule = base.__dlpack__(stream=stream, max_version=max_version, **kwargs)
            return _retag_capsule_device(capsule, device_type)

    view = StridedMemoryView.from_dlpack(_Export(), stream_ptr=None)
    assert received_streams == [None]
    assert view.is_device_accessible is True
    assert view.device_id == 0
    assert view.__dlpack_device__() == (int(device_type), 0)
    assert np.array_equal(np.from_dlpack(view), src)


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_versioned_readonly_export_and_import(init_cuda):
    """The versioned readonly flag survives a StridedMemoryView round-trip."""
    src = np.arange(4, dtype=np.int32)
    src.setflags(write=False)
    base = StridedMemoryView.from_array_interface(src)
    capsule = base.__dlpack__(max_version=(1, 0))
    dlm = ctypes.cast(
        _PyCapsule_GetPointer(capsule, b"dltensor_versioned"),
        ctypes.POINTER(_DLManagedTensorVersioned),
    )
    assert dlm.contents.flags & _FLAG_READ_ONLY

    imported = StridedMemoryView.from_dlpack(
        _VersionedCapsuleExport(base, capsule),
        stream_ptr=-1,
    )
    assert imported.readonly is True


@pytest.mark.parametrize(
    ("code", "bits", "lanes", "exception", "match"),
    [
        pytest.param(0, 32, 2, NotImplementedError, "vector dtypes", id="lanes"),
        pytest.param(1, 24, 1, TypeError, "uint24", id="uint-bits"),
        pytest.param(0, 24, 1, TypeError, "int24", id="int-bits"),
        pytest.param(2, 8, 1, TypeError, "float8", id="float-bits"),
        pytest.param(5, 32, 1, TypeError, "complex32", id="complex-bits"),
        pytest.param(6, 1, 1, TypeError, "1-bit bool", id="bool-bits"),
        pytest.param(255, 8, 1, TypeError, "Unsupported dtype", id="code"),
    ],
)
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_from_dlpack_malformed_dtype_rejected_on_access(code, bits, lanes, exception, match):
    """Accessing ``.dtype`` rejects malformed producer dtype metadata."""
    base = StridedMemoryView.from_any_interface(np.arange(4, dtype=np.int32), stream_ptr=-1)
    capsule = base.__dlpack__(max_version=(1, 0))
    dlm = ctypes.cast(
        _PyCapsule_GetPointer(capsule, b"dltensor_versioned"),
        ctypes.POINTER(_DLManagedTensorVersioned),
    )
    dlm.contents.dl_tensor.dtype = _DLDataType(code, bits, lanes)
    imported = StridedMemoryView.from_dlpack(
        _VersionedCapsuleExport(base, capsule),
        stream_ptr=-1,
    )
    with pytest.raises(exception, match=match):
        _ = imported.dtype


def _assert_bfloat16_without_ml_dtypes():
    from cuda.core import _memoryview

    assert ml_dtypes is None
    assert _memoryview.bfloat16 is None
    base = StridedMemoryView.from_any_interface(np.arange(4, dtype=np.int32), stream_ptr=-1)
    capsule = base.__dlpack__(max_version=(1, 0))
    dlm = ctypes.cast(
        _PyCapsule_GetPointer(capsule, b"dltensor_versioned"),
        ctypes.POINTER(_DLManagedTensorVersioned),
    )
    dlm.contents.dl_tensor.dtype = _DLDataType(4, 16, 1)
    imported = StridedMemoryView.from_dlpack(
        _VersionedCapsuleExport(base, capsule),
        stream_ptr=-1,
    )
    with pytest.raises(NotImplementedError, match=r"requires `ml_dtypes`"):
        _ = imported.dtype


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_from_dlpack_bfloat16_requires_ml_dtypes():
    """kDLBfloat without ml_dtypes raises on ``.dtype`` access."""
    # Import parent-only helpers here; the child loads this file from an empty directory.
    from cuda_python_test_helpers.subprocess_runner import run_python_snippet
    from helpers.child_processes import child_timeout_sec

    check = f"""
import numpy
import runpy
import sys

assert "cuda.core._memoryview" not in sys.modules
sys.modules.pop("ml_dtypes", None)

class _BlockMlDtypes:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "ml_dtypes" or fullname.startswith("ml_dtypes."):
            raise ModuleNotFoundError("No module named 'ml_dtypes'")

sys.meta_path.insert(0, _BlockMlDtypes())
runpy.run_path({str(Path(__file__).resolve())!r})["_assert_bfloat16_without_ml_dtypes"]()
"""
    run_python_snippet(check, timeout=child_timeout_sec())


@pytest.mark.parametrize(
    ("lanes", "expected_shape"),
    [
        pytest.param(1, None, id="non-byte-aligned"),
        pytest.param(2, (4,), id="byte-aligned"),
    ],
)
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_from_dlpack_shape_validates_total_dtype_width(lanes, expected_shape):
    """Shape access validates the total DLPack element width, including lanes."""
    base = StridedMemoryView.from_any_interface(np.arange(4, dtype=np.int32), stream_ptr=-1)
    capsule = base.__dlpack__(max_version=(1, 0))
    dlm = ctypes.cast(
        _PyCapsule_GetPointer(capsule, b"dltensor_versioned"),
        ctypes.POINTER(_DLManagedTensorVersioned),
    )
    dlm.contents.dl_tensor.dtype = _DLDataType(0, 12, lanes)
    imported = StridedMemoryView.from_dlpack(
        _VersionedCapsuleExport(base, capsule),
        stream_ptr=-1,
    )
    if expected_shape is None:
        with pytest.raises(ValueError, match="multiple of 8"):
            _ = imported.shape
    else:
        assert imported.shape == expected_shape
        # Reinterpretation checks the inferred 3-byte width through the public API.
        assert imported.view(dtype=np.dtype("V3")).shape == expected_shape


@pytest.mark.agent_authored(model="cursor-grok-4.5")
@pytest.mark.parametrize(
    "max_version, capsule_name, managed_cls",
    [
        pytest.param(None, b"dltensor", _DLManagedTensor, id="unversioned"),
        pytest.param((1, 0), b"dltensor_versioned", _DLManagedTensorVersioned, id="versioned"),
    ],
)
def test_from_dlpack_null_deleter_dealloc(max_version, capsule_name, managed_cls):
    """``__dealloc__`` must tolerate a capsule whose deleter is NULL."""
    src = np.arange(6, dtype=np.int32)
    base = StridedMemoryView.from_any_interface(src, stream_ptr=-1)
    capsule = base.__dlpack__(max_version=max_version)
    dlm = ctypes.cast(_PyCapsule_GetPointer(capsule, capsule_name), ctypes.POINTER(managed_cls))
    # Steal the producer deleter so __dealloc__ sees NULL, then invoke it ourselves.
    producer_deleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(managed_cls))(dlm.contents.deleter)
    dlm.contents.deleter = None

    class _Export:
        def __dlpack_device__(self):
            return base.__dlpack_device__()

        def __dlpack__(self, stream=None, max_version=None, **kwargs):
            if capsule_name == b"dltensor" and max_version is not None:
                raise TypeError("force unversioned")
            return capsule

    view = StridedMemoryView.from_dlpack(_Export(), stream_ptr=-1)
    del view  # __dealloc__ must not call the NULL deleter
    producer_deleter(dlm)


@pytest.mark.agent_authored(model="claude-opus-5")
@pytest.mark.parametrize(
    "max_version, capsule_name, managed_cls",
    [
        pytest.param(None, b"dltensor", _DLManagedTensor, id="unversioned"),
        pytest.param((1, 0), b"dltensor_versioned", _DLManagedTensorVersioned, id="versioned"),
    ],
)
def test_from_dlpack_honours_byte_offset(max_version, capsule_name, managed_cls):
    """DLPack puts a tensor's first element at ``data + byte_offset``, so a producer
    may report the allocation base in ``data`` and express a slice as an offset.
    ``view.ptr`` must account for it, as the capsule-consuming path already does."""
    src = np.arange(9, dtype=np.int32)
    # View only the first 8 elements, so shifting by one element below stays inside
    # the allocation and a regression fails an assertion instead of reading OOB.
    base = StridedMemoryView.from_any_interface(src[:8], stream_ptr=-1)
    capsule = base.__dlpack__(max_version=max_version)
    dlm = ctypes.cast(_PyCapsule_GetPointer(capsule, capsule_name), ctypes.POINTER(managed_cls))
    assert dlm.contents.dl_tensor.data == src.ctypes.data
    assert dlm.contents.dl_tensor.byte_offset == 0

    # Re-describe the same 8 elements as src[1:9]. byte_offset is the only field
    # written: shape and strides share one producer-owned block, so leave them alone.
    dlm.contents.dl_tensor.byte_offset = src.itemsize

    class _Export:
        def __dlpack_device__(self):
            return base.__dlpack_device__()

        def __dlpack__(self, stream=None, max_version=None, **kwargs):
            if capsule_name == b"dltensor" and max_version is not None:
                raise TypeError("force unversioned")
            return capsule

    view = StridedMemoryView.from_dlpack(_Export(), stream_ptr=-1)
    assert view.ptr == src.ctypes.data + src.itemsize
    assert view.shape == (8,)
    assert np.array_equal(np.from_dlpack(view), src[1:])


_FN_FROM_PY = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
_FN_TO_PY = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
_FN_DLTENSOR_FROM_PY = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_FN_ALLOCATOR = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p
)
_FN_CURRENT_STREAM = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))


class _DLPackExchangeAPI(ctypes.Structure):
    _fields_ = [
        ("header", _DLPackExchangeAPIHeader),
        ("managed_tensor_allocator", _FN_ALLOCATOR),
        ("managed_tensor_from_py_object_no_sync", _FN_FROM_PY),
        ("managed_tensor_to_py_object_no_sync", _FN_TO_PY),
        ("dltensor_from_py_object_no_sync", _FN_DLTENSOR_FROM_PY),
        ("current_work_stream", _FN_CURRENT_STREAM),
    ]


def _get_exchange_api():
    capsule = StridedMemoryView.__dlpack_c_exchange_api__
    ptr = _PyCapsule_GetPointer(capsule, b"dlpack_exchange_api")
    assert ptr
    return ctypes.cast(ptr, ctypes.POINTER(_DLPackExchangeAPI)).contents


def test_dlpack_c_exchange_api_header_version():
    """The exchange-API header advertises a non-zero DLPack version."""
    api = _get_exchange_api()
    assert (api.header.version.major, api.header.version.minor) >= (1, 0)
    assert not api.header.prev_api


def test_dlpack_c_exchange_api_current_work_stream():
    """``current_work_stream`` reports no current stream (cuda.core has none)."""
    api = _get_exchange_api()
    out = ctypes.c_void_p(123)
    rc = api.current_work_stream(int(DLDeviceType.kDLCPU), 0, ctypes.byref(out))
    assert rc == 0
    assert not out.value  # set back to NULL


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_current_work_stream_null_output():
    """``current_work_stream`` rejects a NULL output pointer."""
    api = _get_exchange_api()
    with pytest.raises(RuntimeError, match="out_current_stream cannot be NULL"):
        api.current_work_stream(int(DLDeviceType.kDLCPU), 0, None)


def test_dlpack_c_exchange_api_dltensor_from_py_object():
    """``dltensor_from_py_object_no_sync`` fills a borrowed DLTensor from a view."""
    api = _get_exchange_api()
    src = np.arange(12, dtype=np.int32).reshape(3, 4)
    view = StridedMemoryView.from_any_interface(src, stream_ptr=-1)
    out = _DLTensor()
    rc = api.dltensor_from_py_object_no_sync(id(view), ctypes.byref(out))
    assert rc == 0
    assert out.ndim == 2
    assert out.device.device_type == int(DLDeviceType.kDLCPU)
    assert out.data == src.ctypes.data
    assert [out.shape[i] for i in range(out.ndim)] == [3, 4]


def test_dlpack_c_exchange_api_dltensor_from_py_object_type_error():
    """A non-StridedMemoryView py_object is rejected (TypeError, rc=-1)."""
    api = _get_exchange_api()
    not_a_view = object()
    out = _DLTensor()
    with pytest.raises(TypeError, match="must be a StridedMemoryView"):
        api.dltensor_from_py_object_no_sync(id(not_a_view), ctypes.byref(out))


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_dltensor_from_py_object_null_output():
    """``dltensor_from_py_object_no_sync`` rejects a NULL output pointer."""
    api = _get_exchange_api()
    view = StridedMemoryView.from_any_interface(np.arange(3), stream_ptr=-1)
    with pytest.raises(RuntimeError, match="out cannot be NULL"):
        api.dltensor_from_py_object_no_sync(id(view), None)


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_dltensor_from_py_object_scalar():
    """A borrowed scalar DLTensor has NULL shape and strides pointers."""
    api = _get_exchange_api()
    view = StridedMemoryView.from_any_interface(np.array(7, dtype=np.int16), stream_ptr=-1)
    out = _DLTensor()
    assert api.dltensor_from_py_object_no_sync(id(view), ctypes.byref(out)) == 0
    assert out.ndim == 0
    assert not out.shape
    assert not out.strides


@pytest.mark.parametrize("entry_point", ["managed_tensor_from_py_object_no_sync", "dltensor_from_py_object_no_sync"])
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_dlpack_c_exchange_api_export_failure_sets_exception(init_cuda, entry_point):
    """Exporting a view without dtype information raises BufferError through either C entry point."""
    api = _get_exchange_api()
    with init_cuda.memory_resource.allocate(16, stream=init_cuda.default_stream) as buffer:
        view = StridedMemoryView.from_buffer(buffer, shape=(16,), itemsize=1, dtype=None)
        out = ctypes.c_void_p(123) if entry_point == "managed_tensor_from_py_object_no_sync" else _DLTensor()
        with pytest.raises(BufferError, match="without dtype information"):
            getattr(api, entry_point)(id(view), ctypes.byref(out))
        if entry_point == "managed_tensor_from_py_object_no_sync":
            assert not out.value


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_managed_tensor_export_failure_sets_exception():
    """A view that DLPack cannot describe reports its BufferError through the
    managed-tensor export entry point and leaves the output tensor NULL."""
    api = _get_exchange_api()
    swapped = np.dtype(np.int32).newbyteorder("S")
    view = StridedMemoryView.from_array_interface(np.zeros(3, dtype=swapped))
    out = ctypes.c_void_p(123)

    with pytest.raises(BufferError, match="Non-native-endian"):
        api.managed_tensor_from_py_object_no_sync(id(view), ctypes.byref(out))
    assert not out.value


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_dltensor_export_failure_sets_exception():
    """A view that DLPack cannot describe reports its BufferError through the
    borrowed DLTensor export entry point."""
    api = _get_exchange_api()
    swapped = np.dtype(np.int32).newbyteorder("S")
    view = StridedMemoryView.from_array_interface(np.zeros(3, dtype=swapped))
    out = _DLTensor()

    with pytest.raises(BufferError, match="Non-native-endian"):
        api.dltensor_from_py_object_no_sync(id(view), ctypes.byref(out))


def test_dlpack_c_exchange_api_managed_tensor_roundtrip():
    """``managed_tensor_from_py_object_no_sync`` produces a managed tensor that
    ``managed_tensor_to_py_object_no_sync`` turns back into a StridedMemoryView.

    This exercises the versioned export fill and the capsule-import helper.
    The reconstructed view intentionally keeps a reference (the C side holds one
    via Py_INCREF), so the managed tensor is not freed here -- avoiding any
    double-free across the two calls that share the same tensor.
    """
    api = _get_exchange_api()
    src = np.arange(6, dtype=np.float64).reshape(2, 3)
    view = StridedMemoryView.from_any_interface(src, stream_ptr=-1)

    tensor = ctypes.c_void_p(0)
    rc = api.managed_tensor_from_py_object_no_sync(id(view), ctypes.byref(tensor))
    assert rc == 0
    assert tensor.value  # non-NULL DLManagedTensorVersioned*

    out_obj = ctypes.c_void_p(0)
    rc = api.managed_tensor_to_py_object_no_sync(tensor, ctypes.byref(out_obj))
    assert rc == 0
    assert out_obj.value
    imported = ctypes.cast(ctypes.c_void_p(out_obj.value), ctypes.py_object).value
    assert isinstance(imported, StridedMemoryView)
    assert imported.shape == (2, 3)
    assert imported.ptr == src.ctypes.data


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_managed_tensor_from_py_object_errors():
    """The managed-tensor producer validates both output and object inputs."""
    api = _get_exchange_api()
    view = StridedMemoryView.from_any_interface(np.arange(3), stream_ptr=-1)
    with pytest.raises(RuntimeError, match="out cannot be NULL"):
        api.managed_tensor_from_py_object_no_sync(id(view), None)

    not_a_view = object()
    out = ctypes.c_void_p()
    with pytest.raises(TypeError, match="must be a StridedMemoryView"):
        api.managed_tensor_from_py_object_no_sync(id(not_a_view), ctypes.byref(out))
    assert not out.value


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_to_py_object_null_output():
    """``managed_tensor_to_py_object_no_sync`` rejects a NULL output pointer."""
    api = _get_exchange_api()
    tensor = _DLManagedTensorVersioned()
    with pytest.raises(RuntimeError, match="out_py_object cannot be NULL"):
        api.managed_tensor_to_py_object_no_sync(ctypes.byref(tensor), None)


def test_dlpack_c_exchange_api_to_py_object_null_tensor():
    """``managed_tensor_to_py_object_no_sync`` rejects a NULL tensor (RuntimeError)."""
    api = _get_exchange_api()
    out_obj = ctypes.c_void_p(0)
    with pytest.raises(RuntimeError, match="tensor cannot be NULL"):
        api.managed_tensor_to_py_object_no_sync(None, ctypes.byref(out_obj))
    assert not out_obj.value  # set to NULL before the error


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_import_failure_sets_exception():
    """Rejecting an unsupported DLPack device reports the underlying BufferError."""
    api = _get_exchange_api()
    tensor = _DLManagedTensorVersioned()
    tensor.version = _DLPackVersion(1, 0)
    tensor.dl_tensor.device = _DLDevice(7, 0)  # kDLVulkan is unsupported by cuda.core
    tensor.dl_tensor.dtype = _DLDataType(0, 32, 1)
    out_obj = ctypes.c_void_p(123)

    with pytest.raises(BufferError, match="device not supported"):
        api.managed_tensor_to_py_object_no_sync(ctypes.byref(tensor), ctypes.byref(out_obj))
    assert not out_obj.value


@pytest.mark.parametrize(
    "device_type",
    [
        DLDeviceType.kDLCUDA,
        DLDeviceType.kDLCUDAHost,
        DLDeviceType.kDLCUDAManaged,
    ],
)
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_dlpack_c_exchange_api_to_py_object_device_accessible(device_type):
    """Supported CUDA-family devices produce device-accessible views."""
    api = _get_exchange_api()
    tensor = _DLManagedTensorVersioned()
    tensor.version = _DLPackVersion(1, 0)
    tensor.dl_tensor.device = _DLDevice(int(device_type), 0)
    tensor.dl_tensor.dtype = _DLDataType(0, 32, 1)
    out_obj = ctypes.c_void_p()
    assert api.managed_tensor_to_py_object_no_sync(ctypes.byref(tensor), ctypes.byref(out_obj)) == 0
    assert out_obj.value
    try:
        imported = ctypes.cast(out_obj, ctypes.py_object).value
        assert imported.is_device_accessible is True
        assert imported.device_id == 0
        del imported
    finally:
        # The C API returned a new reference. Release it while the synthetic
        # tensor backing the view is still alive -- __dealloc__ dereferences it.
        _Py_DecRef(out_obj)


def test_dlpack_c_exchange_api_managed_tensor_allocator_not_supported():
    """Covers the ``managed_tensor_allocator`` entry point, which is unsupported
    and only ever raises NotImplementedError (StridedMemoryView never allocates)."""
    api = _get_exchange_api()
    out = ctypes.c_void_p(123)
    with pytest.raises(NotImplementedError, match="not supported"):
        # Currently sets a Python error when `SetError` isn't passed.
        api.managed_tensor_allocator(None, ctypes.byref(out), None, None)
    assert not out.value  # set to NULL before the error


@pytest.mark.parametrize(("dtype_name", "max_itemsize"), [("longdouble", 8), ("clongdouble", 16)])
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_dlpack_export_rejects_extended_numpy_width(dtype_name, max_itemsize):
    """Supported dtype kinds with extended widths cannot be exported as DLPack."""
    dtype = np.dtype(getattr(np, dtype_name))
    if dtype.itemsize <= max_itemsize:
        pytest.skip(f"{dtype_name} has a DLPack-supported width on this platform")
    source = np.zeros(4, dtype=dtype)
    view = StridedMemoryView.from_array_interface(source)
    error_match = "Unsupported floating dtype" if dtype.kind == "f" else "Unsupported complex dtype"
    with pytest.raises(BufferError, match=error_match):
        view.__dlpack__(max_version=(1, 0))
    assert view.dtype == dtype
    assert view.ptr == source.ctypes.data
    assert view.exporting_obj is source
