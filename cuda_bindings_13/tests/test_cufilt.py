# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for cuda.bindings.utils.demangle, the binding to __cu_demangle (libcufilt)."""

import sys

import pytest

if sys.platform == "win32":
    pytest.skip("cuda.bindings.utils.demangle is not built on Windows yet", allow_module_level=True)

from cuda.bindings._v2 import nvrtc
from cuda.bindings.utils import demangle


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize(
    ("mangled", "demangled"),
    [
        ("_Z3addPfS_S_", "add(float *, float *, float *)"),
        ("_Z1fv", "f()"),
        ("_ZN4cuda3std6vectorIiE4sizeEv", "cuda::std::vector<int>::size()"),
        ("_Z6squareIdEvPKT_PS0_i", "void square<double>(const T1 *, T1 *, int)"),
    ],
)
def test_demangle_known_names(mangled, demangled):
    assert demangle(mangled) == demangled


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_demangle_accepts_bytes_and_returns_str():
    result = demangle(b"_Z3addPfS_S_")
    assert isinstance(result, str)
    assert result == demangle("_Z3addPfS_S_")


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize("name", ["", "main", "not_mangled", b"k"])
def test_demangle_rejects_names_that_are_not_mangled(name):
    with pytest.raises(ValueError, match="not a valid mangled name"):
        demangle(name)


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize("name", ["_Z1fv\0", b"\0_Z1fv"])
def test_demangle_rejects_embedded_nul(name):
    with pytest.raises(ValueError, match="must not contain NUL characters"):
        demangle(name)


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize("name", [None, 1, bytearray(b"_Z1fv"), ["_Z1fv"]])
def test_demangle_rejects_other_types(name):
    with pytest.raises(TypeError, match="name must be str or bytes"):
        demangle(name)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_demangle_nvrtc_lowered_name():
    # Demangle what the compiler actually produces rather than a hand-written
    # mangled name: NVRTC lowers a name expression to the kernel's symbol.
    source = b"template <typename T> __global__ void square(const T* x, T* y, int n) { y[0] = x[0] * x[0]; }"
    prog = nvrtc.create_program(source, b"square.cu", [], [])
    try:
        nvrtc.add_name_expression(prog, "square<double>")
        nvrtc.compile_program(prog, [])
        lowered = nvrtc.get_lowered_name(prog, "square<double>")
    finally:
        nvrtc.destroy_program(prog)
    assert lowered.startswith(b"_Z")
    assert demangle(lowered) == "void square<double>(const T1 *, T1 *, int)"
