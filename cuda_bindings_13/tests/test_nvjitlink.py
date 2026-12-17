# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

import pytest

from cuda.bindings import nvjitlink
from cuda.bindings._v2 import nvrtc


@contextmanager
def nvjitlink_session(num_options, options):
    """Create an nvJitLink handle and always destroy it (including on test failure)."""
    handle = nvjitlink.create(num_options, options)
    try:
        yield handle
    finally:
        if handle != 0:
            nvjitlink.destroy(handle)


# Establish a handful of compatible architectures and PTX versions to test with
ARCHITECTURES = ["sm_75", "sm_80", "sm_90", "sm_100"]
PTX_VERSIONS = ["6.4", "7.0", "8.5", "8.8"]


PTX_HEADER = """\
.version {VERSION}
.target {ARCH}
.address_size 64
"""

PTX_KERNEL = """
.visible .entry _Z6kernelPi(
    .param .u64 _Z6kernelPi_param_0
)
{
    .reg .pred  %p<2>;
    .reg .b32   %r<3>;
    .reg .b64   %rd<3>;

    ld.param.u64    %rd1, [_Z6kernelPi_param_0];
    cvta.to.global.u64  %rd2, %rd1;
    mov.u32     %r1, %tid.x;
    st.global.u32   [%rd2+0], %r1;
    ret;
}
"""


def _build_arch_ptx_parametrized_callable():
    av = tuple(zip(ARCHITECTURES, PTX_VERSIONS))
    return pytest.mark.parametrize(
        ("arch", "ptx_bytes"),
        [(a, (PTX_HEADER.format(VERSION=v, ARCH=a) + PTX_KERNEL).encode("utf-8")) for a, v in av],
        ids=[f"{a}_{v}" for a, v in av],
    )


ARCH_PTX_PARAMETRIZED_CALLABLE = _build_arch_ptx_parametrized_callable()


def arch_ptx_parametrized(func):
    return ARCH_PTX_PARAMETRIZED_CALLABLE(func)


def _nvjitlink_exports(symbol_name):
    """Whether the loaded nvJitLink exports *symbol_name*.

    A zero pointer means "loaded, but the symbol is absent". When nvJitLink is
    not installed at all, _inspect_function_pointer() loads it lazily and
    raises instead, which is equally "not usable".
    """
    from cuda.bindings._internal import nvjitlink as inner_nvjitlink
    from cuda.pathfinder import DynamicLibNotFoundError

    try:
        return inner_nvjitlink._inspect_function_pointer(symbol_name) != 0
    except DynamicLibNotFoundError:
        return False


def check_nvjitlink_usable():
    return _nvjitlink_exports("__nvJitLinkVersion")


def check_nvjitlink_get_linked_ltoir_usable():
    return _nvjitlink_exports("__nvJitLinkGetLinkedLTOIR")


pytestmark = pytest.mark.skipif(
    not check_nvjitlink_usable(), reason="nvJitLink not usable, maybe not installed or too old (<12.3)"
)


@pytest.mark.agent_authored(model="claude-opus-5")
def test_check_nvjitlink_usable_without_the_library(monkeypatch):
    """An absent nvJitLink must read as "not usable", not break collection."""
    import sys
    import types

    import cuda.bindings._internal as internal_pkg
    from cuda.pathfinder import DynamicLibNotFoundError

    def raise_not_found(_symbol_name):
        raise DynamicLibNotFoundError("libnvJitLink not found (simulated)")

    fake = types.ModuleType("cuda.bindings._internal.nvjitlink")
    fake._inspect_function_pointer = raise_not_found
    # Cover both routes a `from ... import ...` can take to the submodule.
    monkeypatch.setitem(sys.modules, "cuda.bindings._internal.nvjitlink", fake)
    monkeypatch.setattr(internal_pkg, "nvjitlink", fake, raising=False)

    assert check_nvjitlink_usable() is False
    assert check_nvjitlink_get_linked_ltoir_usable() is False


# create a valid LTOIR input for testing
@pytest.fixture
def get_dummy_ltoir():
    empty_cplusplus_kernel = "__global__ void A() {}"
    program_handle = nvrtc.create_program(empty_cplusplus_kernel.encode(), b"")
    nvrtc.compile_program(program_handle, [b"-dlto"])
    return nvrtc.get_ltoir(program_handle)


def test_unrecognized_option_error():
    with pytest.raises(nvjitlink.nvJitLinkError, match="ERROR_UNRECOGNIZED_OPTION"):
        nvjitlink.create(1, ["-fictitious_option"])


def test_invalid_arch_error():
    with pytest.raises(nvjitlink.nvJitLinkError, match=r"ERROR_UNRECOGNIZED_(OPTION|ARCH)"):
        nvjitlink.create(1, ["-arch=sm_XX"])


@pytest.mark.parametrize("option", ARCHITECTURES)
def test_create_and_destroy(option):
    with nvjitlink_session(1, [f"-arch={option}"]) as handle:
        assert handle != 0


def test_create_and_destroy_bytes_options():
    with nvjitlink_session(1, [b"-arch=sm_80"]) as handle:
        assert handle != 0


@pytest.mark.parametrize("option", ARCHITECTURES)
def test_complete_empty(option):
    with nvjitlink_session(1, [f"-arch={option}"]) as handle:
        nvjitlink.complete(handle)


@arch_ptx_parametrized
def test_add_data(arch, ptx_bytes):
    with nvjitlink_session(1, [f"-arch={arch}"]) as handle:
        nvjitlink.add_data(handle, nvjitlink.InputType.ANY, ptx_bytes, len(ptx_bytes), "test_data")
        nvjitlink.complete(handle)


@arch_ptx_parametrized
def test_add_file(arch, ptx_bytes, tmp_path):
    with nvjitlink_session(1, [f"-arch={arch}"]) as handle:
        file_path = tmp_path / "test_file.cubin"
        file_path.write_bytes(ptx_bytes)
        nvjitlink.add_file(handle, nvjitlink.InputType.ANY, str(file_path))
        nvjitlink.complete(handle)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_get_error_log(arch):
    with nvjitlink_session(1, [f"-arch={arch}"]) as handle:
        nvjitlink.complete(handle)
        log_size = nvjitlink.get_error_log_size(handle)
        log = bytearray(log_size)
        nvjitlink.get_error_log(handle, log)
        assert len(log) == log_size


@arch_ptx_parametrized
def test_get_info_log(arch, ptx_bytes):
    with nvjitlink_session(1, [f"-arch={arch}"]) as handle:
        nvjitlink.add_data(handle, nvjitlink.InputType.ANY, ptx_bytes, len(ptx_bytes), "test_data")
        nvjitlink.complete(handle)
        log_size = nvjitlink.get_info_log_size(handle)
        log = bytearray(log_size)
        nvjitlink.get_info_log(handle, log)
        assert len(log) == log_size


@arch_ptx_parametrized
def test_get_linked_cubin(arch, ptx_bytes):
    with nvjitlink_session(1, [f"-arch={arch}"]) as handle:
        nvjitlink.add_data(handle, nvjitlink.InputType.ANY, ptx_bytes, len(ptx_bytes), "test_data")
        nvjitlink.complete(handle)
        cubin_size = nvjitlink.get_linked_cubin_size(handle)
        cubin = bytearray(cubin_size)
        nvjitlink.get_linked_cubin(handle, cubin)
        assert len(cubin) == cubin_size


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_get_linked_ptx(arch, get_dummy_ltoir):
    with nvjitlink_session(3, [f"-arch={arch}", "-lto", "-ptx"]) as handle:
        nvjitlink.add_data(handle, nvjitlink.InputType.LTOIR, get_dummy_ltoir, len(get_dummy_ltoir), "test_data")
        nvjitlink.complete(handle)
        ptx_size = nvjitlink.get_linked_ptx_size(handle)
        ptx = bytearray(ptx_size)
        nvjitlink.get_linked_ptx(handle, ptx)
        assert len(ptx) == ptx_size


@pytest.mark.parametrize("arch", ARCHITECTURES)
@pytest.mark.skipif(
    not check_nvjitlink_get_linked_ltoir_usable(),
    reason="nvJitLinkGetLinkedLTOIR not available in installed nvJitLink",
)
def test_get_linked_ltoir(arch, get_dummy_ltoir):
    with nvjitlink_session(2, [f"-arch={arch}", "-lto"]) as handle:
        nvjitlink.add_data(handle, nvjitlink.InputType.LTOIR, get_dummy_ltoir, len(get_dummy_ltoir), "test_data")
        nvjitlink.complete(handle)
        ltoir_size = nvjitlink.get_linked_ltoir_size(handle)
        ltoir = bytearray(ltoir_size)
        nvjitlink.get_linked_ltoir(handle, ltoir)
        assert len(ltoir) == ltoir_size


def test_package_version():
    ver = nvjitlink.version()
    assert len(ver) == 2
    assert ver >= (12, 0)
