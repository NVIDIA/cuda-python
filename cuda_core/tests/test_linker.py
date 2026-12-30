# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import warnings

import numpy as np
import pytest

from cuda.core import (
    Device,
    LaunchConfig,
    LegacyPinnedMemoryResource,
    Linker,
    LinkerOptions,
    Program,
    ProgramOptions,
    _linker,
    launch,
)
from cuda.core._module import ObjectCode
from cuda.core._program import _can_load_generated_ptx
from cuda.core._utils.cuda_utils import CUDAError, driver

ARCH = "sm_" + "".join(f"{i}" for i in Device().compute_capability)

kernel_a = """
extern __device__ int B();
extern __device__ int C(int a, int b);
__global__ void A() { int result = C(B(), 1);}
"""
device_function_b = "__device__ int B() { return 0; }"
device_function_c = "__device__ int C(int a, int b) { return a + b; }"

is_culink_backend = _linker._decide_nvjitlink_or_driver()
if not is_culink_backend:
    from cuda.bindings import nvjitlink

    nvJitLinkError = nvjitlink.nvJitLinkError
    nvjitlink_version = nvjitlink.version()
else:
    nvjitlink_version = (0, 0)

    class nvJitLinkError(Exception):
        pass


@pytest.fixture
def culink_backend(monkeypatch, init_cuda):
    """Force the driver (cuLink) linker backend for one test.

    Every CI row has a current nvJitLink, so the driver backend, a supported
    fallback, is otherwise never selected. Only the backend selection is faked:
    linking still calls the real cuLink* APIs.
    """
    # cuLink JIT-compiles NVRTC's PTX, so the driver must accept its PTX version.
    if not _can_load_generated_ptx():
        pytest.skip("PTX version too new for current driver")
    monkeypatch.setattr(_linker, "_use_nvjitlink_backend", False)
    monkeypatch.setattr(_linker, "_driver", driver)
    # Rebuild the driver input-type table on first use; restored on teardown.
    monkeypatch.setattr(_linker, "_inited", False)
    monkeypatch.setattr(_linker, "_driver_input_types", None)
    assert Linker.which_backend() == "driver"


@pytest.fixture
def compile_ptx_functions(init_cuda):
    # Without -rdc (relocatable device code) option, the generated ptx will not included any unreferenced
    # device functions, causing the link to fail
    object_code_a_ptx = Program(kernel_a, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")
    object_code_b_ptx = Program(device_function_b, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")
    object_code_c_ptx = Program(device_function_c, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")

    return object_code_a_ptx, object_code_b_ptx, object_code_c_ptx


@pytest.fixture
def compile_ltoir_functions(init_cuda):
    object_code_a_ltoir = Program(kernel_a, "c++", ProgramOptions(link_time_optimization=True)).compile("ltoir")
    object_code_b_ltoir = Program(device_function_b, "c++", ProgramOptions(link_time_optimization=True)).compile(
        "ltoir"
    )
    object_code_c_ltoir = Program(device_function_c, "c++", ProgramOptions(link_time_optimization=True)).compile(
        "ltoir"
    )

    return object_code_a_ltoir, object_code_b_ltoir, object_code_c_ltoir


options = [
    LinkerOptions(),
    LinkerOptions(arch=ARCH, verbose=True),
    LinkerOptions(arch=ARCH, max_register_count=32),
    LinkerOptions(arch=ARCH, optimization_level=3),
    LinkerOptions(arch=ARCH, debug=True),
    LinkerOptions(arch=ARCH, lineinfo=True),
]
if not is_culink_backend:
    options += [
        LinkerOptions(arch=ARCH, time=True),
        LinkerOptions(arch=ARCH, optimize_unused_variables=True),
        LinkerOptions(arch=ARCH, ptxas_options="-v"),
        LinkerOptions(arch=ARCH, ptxas_options=["-v", "--verbose"]),
        LinkerOptions(arch=ARCH, ptxas_options=("-v", "--verbose")),
        LinkerOptions(arch=ARCH, split_compile=0),
        LinkerOptions(arch=ARCH, split_compile_extended=1),
        # The following options are supported by nvjitlink and deprecated by culink
        LinkerOptions(arch=ARCH, ftz=True),
        LinkerOptions(arch=ARCH, prec_div=True),
        LinkerOptions(arch=ARCH, prec_sqrt=True),
        LinkerOptions(arch=ARCH, fma=True),
        LinkerOptions(arch=ARCH, kernels_used="A"),
        LinkerOptions(arch=ARCH, kernels_used=["C", "B"]),
        LinkerOptions(arch=ARCH, kernels_used=("C", "B")),
        LinkerOptions(arch=ARCH, variables_used="var1"),
        LinkerOptions(arch=ARCH, variables_used=["var1", "var2"]),
        LinkerOptions(arch=ARCH, variables_used=("var1", "var2")),
    ]
    if nvjitlink_version >= (12, 5):
        options.append(LinkerOptions(arch=ARCH, no_cache=True))


@pytest.mark.parametrize("options", options)
def test_linker_init(compile_ptx_functions, options):
    linker = Linker(*compile_ptx_functions, options=options)
    object_code = linker.link("cubin")
    assert isinstance(object_code, ObjectCode)
    assert Linker.which_backend() == ("driver" if is_culink_backend else "nvJitLink")


def test_linker_init_invalid_arch(compile_ptx_functions):
    err = AttributeError if is_culink_backend else nvjitlink.nvJitLinkError
    with pytest.raises(err):
        options = LinkerOptions(arch="99", ptx=True)
        Linker(*compile_ptx_functions, options=options)


@pytest.mark.skipif(is_culink_backend, reason="culink does not support ptx option")
def test_linker_link_ptx_nvjitlink(compile_ltoir_functions):
    options = LinkerOptions(arch=ARCH, link_time_optimization=True, ptx=True)
    linker = Linker(*compile_ltoir_functions, options=options)
    linked_code = linker.link("ptx")
    assert isinstance(linked_code, ObjectCode)
    assert linked_code.name == options.name


def test_linker_link_ptx_culink(culink_backend, compile_ptx_functions):
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*compile_ptx_functions, options=options)
    linked_code = linker.link("ptx")
    assert isinstance(linked_code, ObjectCode)
    assert linked_code.name == options.name


def test_linker_link_cubin(compile_ptx_functions):
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*compile_ptx_functions, options=options)
    linked_code = linker.link("cubin")
    assert isinstance(linked_code, ObjectCode)
    assert linked_code.name == options.name


def test_linker_link_ptx_multiple(compile_ptx_functions):
    ptxes = tuple(ObjectCode.from_ptx(obj.code) for obj in compile_ptx_functions)
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*ptxes, options=options)
    linked_code = linker.link("cubin")
    assert isinstance(linked_code, ObjectCode)
    assert linked_code.name == options.name


def test_linker_link_invalid_target_type(compile_ptx_functions):
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*compile_ptx_functions, options=options)
    with pytest.raises(ValueError):
        linker.link("invalid_target")


def test_linker_get_error_log(compile_ptx_functions):
    options = LinkerOptions(name="ABC", arch=ARCH)

    replacement_kernel = """
extern __device__ int Z();
extern __device__ int C(int a, int b);
__global__ void A() { int result = C(Z(), 1);}
"""
    dummy_program = Program(
        replacement_kernel, "c++", ProgramOptions(name="CBA", relocatable_device_code=True)
    ).compile("ptx")
    linker = Linker(dummy_program, *(compile_ptx_functions[1:]), options=options)
    try:
        linker.link("cubin")

    except (nvJitLinkError, CUDAError):
        log = linker.get_error_log()
        assert isinstance(log, str)
        # TODO when 4902246 is addressed, we can update this to cover nvjitlink as well
        # The error is coming from the input object that's being linked (CBA), not the output object (ABC).
        if is_culink_backend:
            assert log.rstrip("\x00") == "error   : Undefined reference to '_Z1Zv' in 'CBA'"


def test_linker_get_info_log(compile_ptx_functions):
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*compile_ptx_functions, options=options)
    linker.link("cubin")
    log = linker.get_info_log()
    assert isinstance(log, str)


@pytest.mark.skipif(is_culink_backend, reason="as_bytes() only supported for nvjitlink backend")
def test_linker_options_as_bytes_nvjitlink():
    """Test LinkerOptions.as_bytes() for nvJitLink backend"""
    options = LinkerOptions(arch="sm_80", debug=True, ftz=True, max_register_count=32)
    nvjitlink_options = options.as_bytes("nvjitlink")

    # Should return list of bytes
    assert isinstance(nvjitlink_options, list)
    assert all(isinstance(opt, bytes) for opt in nvjitlink_options)

    # Decode to check content
    options_str = [opt.decode() for opt in nvjitlink_options]
    assert "-arch=sm_80" in options_str
    assert "-g" in options_str
    assert "-ftz=1" in options_str
    assert "-maxrregcount=32" in options_str


@pytest.mark.agent_authored(model="claude-sonnet-5")
@pytest.mark.skipif(is_culink_backend, reason="ftz/prec_div/prec_sqrt/fma are nvjitlink-only options")
def test_linker_lto_enabled_runtime_accepts_bool_options(compile_ltoir_functions):
    """Regression test for nvbug 6621758: actual LTO-enabled link, not just option setter.

    With ``link_time_optimization=True``, ``-ftz``/``-prec-div``/``-prec-sqrt``/``-fma``
    are forwarded to libnvvm and actually validated at link time, unlike in a non-LTO
    link where legacy ``true``/``false`` values are silently ignored. Only ``0``/``1``
    reliably takes effect here on any CUDA version.

    The test checks that Python ``True``/``False`` values are correctly
    mapped to ``1``/``0`` and accepted by the nvJitLink backend during an LTO-enabled link.
    """
    options = LinkerOptions(
        arch=ARCH,
        link_time_optimization=True,
        ftz=True,
        prec_div=True,
        prec_sqrt=True,
        fma=True,
    )
    linker = Linker(*compile_ltoir_functions, options=options)
    linked_code = linker.link("cubin")
    assert isinstance(linked_code, ObjectCode)


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(is_culink_backend, reason="as_bytes() only supported for nvjitlink backend")
@pytest.mark.parametrize("value,expected_count", [(None, 0), (False, 0), (True, 1)])
def test_linker_options_incremental_as_bytes(value, expected_count):
    options = LinkerOptions(arch="sm_80", incremental=value)
    assert options.as_bytes().count(b"-r") == expected_count


@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.skipif(is_culink_backend, reason="as_bytes() only supported for nvjitlink backend")
@pytest.mark.parametrize(
    "version,needs_workaround", [((13, 4), True), ((13, 5), True), ((13, 6), False), ((14, 0), False)]
)
@pytest.mark.parametrize(
    "incremental,link_time_optimization", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("no_cache", [None, False, True])
def test_linker_options_incremental_lto_disables_cache(
    monkeypatch, version, needs_workaround, incremental, link_time_optimization, no_cache
):
    options = LinkerOptions(
        arch="sm_80", incremental=incremental, link_time_optimization=link_time_optimization, no_cache=no_cache
    )
    monkeypatch.setattr(_linker, "_nvjitlink_version", version)
    expected = no_cache is True or (needs_workaround and incremental and link_time_optimization)
    assert options.as_bytes().count(b"-no-cache") == int(expected)


@pytest.mark.parametrize("backend", ("invalid", "driver"))
def test_linker_options_as_bytes_invalid_backend(backend):
    """Test LinkerOptions.as_bytes() with invalid backend"""
    options = LinkerOptions(arch="sm_80")
    with pytest.raises(ValueError, match="only supports 'nvjitlink' backend"):
        options.as_bytes(backend)


def test_linker_logs_cached_after_link(compile_ptx_functions):
    """After a successful link(), get_error_log/get_info_log should return cached strings."""
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*compile_ptx_functions, options=options)
    linker.link("cubin")
    err_log = linker.get_error_log()
    info_log = linker.get_info_log()
    assert isinstance(err_log, str)
    assert isinstance(info_log, str)
    # Calling again should return the same observable values.
    assert linker.get_error_log() == err_log
    assert linker.get_info_log() == info_log


@pytest.mark.agent_authored(model="gpt-5.6")
def test_closed_linker_rejects_link_but_preserves_cached_logs(compile_ptx_functions):
    linker = Linker(*compile_ptx_functions, options=LinkerOptions(arch=ARCH))
    linker.link("cubin")
    error_log = linker.get_error_log()
    info_log = linker.get_info_log()
    linker.close()

    assert linker.is_closed
    assert bool(linker) is True  # Preserve backward-compatible truthiness after close.
    assert linker.get_error_log() == error_log
    assert linker.get_info_log() == info_log
    with pytest.raises(RuntimeError, match="Linker has been closed"):
        linker.link("cubin")


def test_linker_handle(compile_ptx_functions):
    """Linker.handle returns a non-null handle object."""
    options = LinkerOptions(arch=ARCH)
    linker = Linker(*compile_ptx_functions, options=options)
    handle = linker.handle
    assert handle is not None
    assert int(handle) != 0


@pytest.mark.agent_authored(model="gpt-5")
def test_driver_linker_lifetime_no_heap_corruption(culink_backend, compile_ptx_functions):
    linker = Linker(*compile_ptx_functions, options=LinkerOptions(arch=ARCH))
    linker.link("cubin")
    linker.close()
    del linker

    obj_a = Program(kernel_a, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")
    obj_b = Program(device_function_b, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")
    obj_c = Program(device_function_c, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")
    linker = Linker(obj_a, obj_b, obj_c, options=LinkerOptions(arch=ARCH))
    linker.link("cubin")
    linker.close()


@pytest.mark.agent_authored(model="gpt-5")
def test_driver_linker_preserves_error_log_after_close(culink_backend):
    bad_kernel = """
extern __device__ int Z();
__global__ void A() { int r = Z(); }
"""
    bad_obj = Program(bad_kernel, "c++", ProgramOptions(relocatable_device_code=True)).compile("ptx")
    linker = Linker(bad_obj, options=LinkerOptions(arch=ARCH))
    with pytest.raises(CUDAError):
        linker.link("cubin")

    error_log = linker.get_error_log()
    assert error_log
    linker.close()
    assert linker.get_error_log() == error_log
    assert isinstance(linker.get_info_log(), str)


@pytest.mark.skipif(is_culink_backend, reason="nvjitlink options only tested with nvjitlink backend")
def test_linker_options_nvjitlink_options_as_str():
    """_prepare_nvjitlink_options(as_bytes=False) returns plain strings."""
    opts = LinkerOptions(arch=ARCH, debug=True, lineinfo=True)
    options = opts._prepare_nvjitlink_options(as_bytes=False)
    assert isinstance(options, list)
    assert all(isinstance(o, str) for o in options)
    assert f"-arch={ARCH}" in options
    assert "-g" in options
    assert "-lineinfo" in options


class TestWhichBackendClassmethod:
    def test_which_backend_returns_nvjitlink(self, monkeypatch):
        monkeypatch.setattr(_linker, "_use_nvjitlink_backend", True)
        assert Linker.which_backend() == "nvJitLink"

    def test_which_backend_returns_driver(self, monkeypatch):
        monkeypatch.setattr(_linker, "_use_nvjitlink_backend", False)
        assert Linker.which_backend() == "driver"

    def test_which_backend_invokes_probe_when_not_memoised(self, monkeypatch):
        monkeypatch.setattr(_linker, "_use_nvjitlink_backend", None)
        called = []

        def fake_decide():
            called.append(True)
            return False  # False = not falling back to driver = nvJitLink

        monkeypatch.setattr(_linker, "_decide_nvjitlink_or_driver", fake_decide)
        result = Linker.which_backend()
        assert result == "nvJitLink"
        assert called, "_decide_nvjitlink_or_driver was not called"

    @pytest.mark.agent_authored(model="gpt-5.6")
    def test_which_backend_caches_nvjitlink_version(self, monkeypatch):
        class NvJitLink:
            version_calls = 0

            @classmethod
            def version(cls):
                cls.version_calls += 1
                return (13, 4)

        monkeypatch.setattr(_linker, "_use_nvjitlink_backend", None)
        monkeypatch.setattr(_linker, "_nvjitlink_version", None)
        monkeypatch.setattr(_linker, "_nvjitlink_bindings", NvJitLink)
        monkeypatch.setattr(_linker, "_nvjitlink_has_version_symbol", lambda _nvjitlink: True)

        assert Linker.which_backend() == "nvJitLink"
        assert _linker._nvjitlink_version == (13, 4)
        assert NvJitLink.version_calls == 1

        assert Linker.which_backend() == "nvJitLink"
        assert NvJitLink.version_calls == 1

    @pytest.mark.agent_authored(model="grok-4.5")
    def test_which_backend_falls_back_when_nvjitlink_too_old(self, monkeypatch):
        """Regression test for #2408: old nvJitLink must not crash which_backend()."""
        monkeypatch.setattr(_linker, "_use_nvjitlink_backend", None)
        monkeypatch.setattr(_linker, "_driver", None)
        monkeypatch.setattr(_linker, "_nvjitlink_version", None)

        monkeypatch.setattr(_linker, "_nvjitlink_has_version_symbol", lambda _nvjitlink: False)

        with pytest.warns(RuntimeWarning, match="too old \\(<12.3\\)"):
            assert Linker.which_backend() == "driver"

        assert _linker._use_nvjitlink_backend is False

    @pytest.mark.agent_authored(model="grok-4.5")
    def test_which_backend_falls_back_when_dylib_missing(self, monkeypatch):
        """Missing nvJitLink dylib must fall back without raising."""
        from cuda.pathfinder import DynamicLibNotFoundError

        monkeypatch.setattr(_linker, "_use_nvjitlink_backend", None)
        monkeypatch.setattr(_linker, "_driver", None)
        monkeypatch.setattr(_linker, "_nvjitlink_version", None)

        def raise_missing(_nvjitlink):
            raise DynamicLibNotFoundError("missing")

        monkeypatch.setattr(_linker, "_nvjitlink_has_version_symbol", raise_missing)

        with pytest.warns(RuntimeWarning, match="cuda.bindings.nvjitlink is not available"):
            assert Linker.which_backend() == "driver"

        assert _linker._use_nvjitlink_backend is False

    def test_which_backend_is_classmethod(self):
        attr = inspect.getattr_static(Linker, "which_backend")
        assert isinstance(attr, classmethod)

    def test_which_backend_is_not_property(self):
        """which_backend is a classmethod, not a property.

        This is an intentional breaking change from the prior ``backend`` property API.
        All call sites must use parens: ``Linker.which_backend()``.
        """
        attr = inspect.getattr_static(Linker, "which_backend")
        assert not isinstance(attr, property)


@pytest.fixture
def driver_binding(monkeypatch):
    """Pin _linker._driver to the real driver module so driver-backend tests run under any backend."""
    from cuda.bindings import driver

    monkeypatch.setattr(_linker, "_driver", driver)
    return driver


def test_prepare_driver_options_all_supported(driver_binding):
    """Exercise every supported branch of _prepare_driver_options."""
    driver = driver_binding
    opts = LinkerOptions(
        arch="sm_80",
        max_register_count=32,
        verbose=True,
        link_time_optimization=True,
        optimization_level=2,
        debug=True,
        lineinfo=True,
    )
    formatted, keys = opts._prepare_driver_options()
    assert len(formatted) == len(keys)
    assert len(keys) == 4 + 7  # 4 fixed log-buffer entries + 7 options set above

    # Skip log-buffer entries; verify key-to-value mapping (catches swap/dup/wrong-value).
    payload_keys = keys[4:]
    assert len(set(payload_keys)) == len(payload_keys), f"duplicate option keys: {payload_keys}"
    option_to_value = dict(zip(payload_keys, formatted[4:]))
    assert option_to_value[driver.CUjit_option.CU_JIT_TARGET] == driver.CUjit_target.CU_TARGET_COMPUTE_80
    assert option_to_value[driver.CUjit_option.CU_JIT_MAX_REGISTERS] == 32
    assert option_to_value[driver.CUjit_option.CU_JIT_LOG_VERBOSE] == 1
    assert option_to_value[driver.CUjit_option.CU_JIT_LTO] == 1
    assert option_to_value[driver.CUjit_option.CU_JIT_OPTIMIZATION_LEVEL] == 2
    assert option_to_value[driver.CUjit_option.CU_JIT_GENERATE_DEBUG_INFO] == 1
    assert option_to_value[driver.CUjit_option.CU_JIT_GENERATE_LINE_INFO] == 1


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"ftz": True}, "ftz option is deprecated"),
        ({"prec_div": True}, "prec_div option is deprecated"),
        ({"prec_sqrt": True}, "prec_sqrt option is deprecated"),
        ({"fma": True}, "fma options is deprecated"),
        ({"kernels_used": "my_kernel"}, "kernels_used is deprecated"),
        ({"variables_used": "my_var"}, "variables_used is deprecated"),
        ({"optimize_unused_variables": True}, "optimize_unused_variables is deprecated"),
    ],
)
def test_prepare_driver_options_deprecated_warnings(driver_binding, kwargs, match):
    """Each driver-deprecated option emits a DeprecationWarning."""
    opts = LinkerOptions(**kwargs)
    with pytest.warns(DeprecationWarning, match=match):
        opts._prepare_driver_options()


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"time": True}, "time option is not supported by the driver API"),
        ({"ptx": True}, "ptx option is not supported by the driver API"),
        ({"ptxas_options": ["-v"]}, "ptxas_options option is not supported by the driver API"),
        ({"split_compile": 0}, "split_compile option is not supported by the driver API"),
        ({"split_compile_extended": 1}, "split_compile_extended option is not supported by the driver API"),
        ({"ofast_compile": "min"}, "ofast_compile option is not supported by the driver API"),
        ({"nvvm_latest": True}, "nvvm_latest option is not supported by the driver API"),
        ({"no_cache": True}, "no_cache option is not supported by the driver API"),
    ],
)
def test_prepare_driver_options_unsupported_raises(driver_binding, kwargs, match):
    """Each nvjitlink-only option raises ValueError on the driver backend."""
    opts = LinkerOptions(**kwargs)
    with pytest.raises(ValueError, match=match):
        opts._prepare_driver_options()


@pytest.mark.agent_authored(model="gpt-5.6")
def test_prepare_driver_options_rejects_incremental(driver_binding):
    options = LinkerOptions(incremental=True)
    with pytest.raises(ValueError, match="incremental option is not supported by the driver API"):
        options._prepare_driver_options()


@pytest.mark.agent_authored(model="claude-opus-5")
@pytest.mark.parametrize("value", [True, False])
def test_numba_debug_warns_and_is_ignored(value):
    """No linking backend reads ``numba_debug``, so it is ignored -- but not
    silently, which was the bug in #2640.

    The gate is ``is not None``, not truthiness: it is the field itself that is
    deprecated, so ``numba_debug=False`` earns the notice too even though it
    asks for nothing.
    """
    with pytest.warns(DeprecationWarning, match="numba_debug is not supported by any linking backend"):
        opts = LinkerOptions(arch="sm_80", debug=True, numba_debug=value)
    # Warned, not rejected, and the rest of the option set is untouched.
    assert opts._prepare_nvjitlink_options(as_bytes=True) == [b"-arch=sm_80", b"-g"]


@pytest.mark.agent_authored(model="claude-opus-5")
def test_numba_debug_unset_does_not_warn():
    """The deprecation notice fires only when the field is explicitly set."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        options = LinkerOptions(arch="sm_80", debug=True)._prepare_nvjitlink_options(as_bytes=True)
    assert options == [b"-arch=sm_80", b"-g"]


@pytest.mark.agent_authored(model="claude-opus-5")
def test_numba_debug_ignored_by_driver_backend_too(driver_binding):
    """The cuLink driver API has no CUjit_option for numba_debug either, so it
    is ignored there as well rather than reaching the driver."""
    with pytest.warns(DeprecationWarning, match="numba_debug"):
        opts = LinkerOptions(arch="sm_80", numba_debug=True)
    formatted_options, option_keys = opts._prepare_driver_options()
    assert not any("NUMBA" in str(key) for key in option_keys)


@pytest.mark.agent_authored(model="claude-opus-5")
@pytest.mark.parametrize(
    ("field", "flag"),
    [("time", "-time"), ("optimize_unused_variables", "-optimize-unused-variables")],
)
def test_valueless_flags_are_gated_on_truthiness(field, flag):
    """A valueless nvJitLink switch must not be emitted for ``False``.

    Both were gated on ``is not None``, which is only correct for the flags
    that emit an explicit value (``-ftz=true|false`` and friends). So
    ``time=False`` turned timing *on*, and ``optimize_unused_variables=False``
    turned the optimization *on* -- silently changing the linked binary by
    dropping device variables the caller asked to keep.
    """
    assert flag in LinkerOptions(arch=ARCH, **{field: True})._prepare_nvjitlink_options()
    assert flag not in LinkerOptions(arch=ARCH, **{field: False})._prepare_nvjitlink_options()
    assert flag not in LinkerOptions(arch=ARCH)._prepare_nvjitlink_options()


@pytest.mark.agent_authored(model="claude-opus-5")
@pytest.mark.parametrize(
    ("field", "flag"),
    [("kernels_used", "-kernels-used"), ("variables_used", "-variables-used")],
)
@pytest.mark.parametrize("factory", [list, tuple], ids=["list", "tuple"])
def test_sequence_options_accept_tuples(field, flag, factory):
    """``str | tuple[str] | list[str]`` must all reach the linker.

    The dispatch tested ``isinstance(..., list)``, so the documented tuple form
    matched neither branch: no option was emitted and nothing was raised, and
    the link silently kept every kernel/variable the caller meant to filter.
    """
    emitted = LinkerOptions(arch=ARCH, **{field: factory(("A", "B"))})._prepare_nvjitlink_options()
    assert f"{flag}=A" in emitted
    assert f"{flag}=B" in emitted


@pytest.mark.agent_authored(model="claude-opus-5")
def test_linker_options_accepts_name_none():
    """``name`` is annotated ``str | None``; ``None`` must fall back to the
    documented default instead of raising ``AttributeError`` from ``.encode()``.
    Same fix as ProgramOptions received in #2517."""
    assert LinkerOptions(arch=ARCH, name=None).name == "<default linker>"


@pytest.mark.agent_authored(model="claude-opus-5")
@pytest.mark.parametrize("field", ["time", "optimize_unused_variables"])
def test_prepare_driver_options_ignores_disabled_flags(driver_binding, field):
    """An option the caller turned OFF is not an option the driver must support.

    ``time=False`` raised "time option is not supported by the driver API" and
    ``optimize_unused_variables=False`` emitted a DeprecationWarning, both for
    a flag that would never have been sent.
    """
    opts = LinkerOptions(arch="sm_80", **{field: False})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opts._prepare_driver_options()


def test_linker_empty_object_codes_raises():
    """Linker with no ObjectCode raises ValueError."""
    with pytest.raises(ValueError, match="At least one ObjectCode object must be provided"):
        Linker()


def test_as_bytes_nvjitlink_unavailable(monkeypatch):
    """as_bytes('nvjitlink') raises RuntimeError when the backend is unavailable."""
    monkeypatch.setattr(_linker, "_use_nvjitlink_backend", False)
    opts = LinkerOptions(arch="sm_80")
    with pytest.raises(RuntimeError, match="nvJitLink backend is not available"):
        opts.as_bytes("nvjitlink")


@pytest.mark.agent_authored(model="gpt-5.6")
def test_require_nvjitlink_version_reports_required_and_detected_versions(monkeypatch):
    monkeypatch.setattr(_linker, "_nvjitlink_version", (13, 1))

    with pytest.raises(RuntimeError, match=r"requires nvJitLink 13\.2 or newer; found 13\.1"):
        _linker._require_nvjitlink_version((13, 2), "incremental linking")


@pytest.mark.agent_authored(model="gpt-5.6")
def test_require_nvjitlink_version_accepts_boundary_version(monkeypatch):
    monkeypatch.setattr(_linker, "_nvjitlink_version", (13, 2))

    _linker._require_nvjitlink_version((13, 2), "incremental linking")


incremental_caller = r"""
extern "C" __device__ int incremental_helper();
extern "C" __global__ void incremental_kernel(int* result) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *result = incremental_helper();
    }
}
"""

incremental_helper = r"""
extern "C" __device__ int incremental_helper() { return 42; }
"""


def _compile_incremental_inputs(target_type):
    if target_type == "ptx":
        options = ProgramOptions(relocatable_device_code=True)
    else:
        options = ProgramOptions(link_time_optimization=True)
    caller = Program(incremental_caller, "c++", options).compile(target_type)
    helper = Program(incremental_helper, "c++", options).compile(target_type)
    return caller, helper


def _launch_incrementally_linked_kernel(device, linked_code):
    kernel = linked_code.get_kernel("incremental_kernel")
    stream = device.create_stream()
    try:
        with LegacyPinnedMemoryResource().allocate(4) as host_buffer:
            result = np.from_dlpack(host_buffer).view(np.int32)
            try:
                with device.memory_resource.allocate(4, stream=stream) as device_buffer:
                    result[:] = 0

                    launch(stream, LaunchConfig(grid=1, block=1), kernel, device_buffer)
                    device_buffer.copy_to(host_buffer, stream=stream)
                    stream.sync()
                    actual = int(result[0])
            finally:
                # Drop the DLPack view before releasing its pinned allocation.
                result = None

        assert actual == 42
    finally:
        try:
            stream.sync()
        finally:
            stream.close()


@pytest.mark.human_reviewed
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 2),
    reason="incremental linking requires nvJitLink 13.2 or newer",
)
def test_incremental_cubin_round_trip(init_cuda):
    caller, helper = _compile_incremental_inputs("ptx")

    partial = Linker(caller, options=LinkerOptions(arch=ARCH, incremental=True)).link("cubin")
    assert partial.code_type == "cubin"

    resolved_partial = Linker(
        partial,
        helper,
        options=LinkerOptions(arch=ARCH, incremental=True),
    ).link("cubin")
    assert resolved_partial.code_type == "cubin"
    _launch_incrementally_linked_kernel(init_cuda, resolved_partial)

    final = Linker(resolved_partial, options=LinkerOptions(arch=ARCH)).link("cubin")
    _launch_incrementally_linked_kernel(init_cuda, final)


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 3),
    reason="linked LTOIR output requires nvJitLink 13.3 or newer and matching cuda-bindings",
)
def test_incremental_ltoir_round_trip(init_cuda):
    caller, helper = _compile_incremental_inputs("ltoir")
    incremental_options = LinkerOptions(
        arch=ARCH,
        incremental=True,
        link_time_optimization=True,
    )

    partial = Linker(caller, options=incremental_options).link("ltoir")
    assert partial.code_type == "ltoir"

    resolved_partial = Linker(partial, helper, options=incremental_options).link("ltoir")
    assert resolved_partial.code_type == "ltoir"

    final = Linker(
        resolved_partial,
        options=LinkerOptions(arch=ARCH, link_time_optimization=True),
    ).link("cubin")
    _launch_incrementally_linked_kernel(init_cuda, final)


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 3),
    reason="linked LTOIR output requires nvJitLink 13.3 or newer and matching cuda-bindings",
)
def test_complete_ltoir_round_trip_matches_direct_cubin(init_cuda):
    caller, helper = _compile_incremental_inputs("ltoir")
    options = LinkerOptions(arch=ARCH, link_time_optimization=True)

    linked_ltoir = Linker(caller, helper, options=options).link("ltoir")
    direct_cubin = Linker(caller, helper, options=options).link("cubin")
    round_trip_cubin = Linker(linked_ltoir, options=options).link("cubin")

    assert linked_ltoir.code_type == "ltoir"
    assert round_trip_cubin.code == direct_cubin.code
    _launch_incrementally_linked_kernel(init_cuda, round_trip_cubin)


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 2),
    reason="incremental linking requires nvJitLink 13.2 or newer",
)
def test_incremental_lto_cubin_round_trip(init_cuda):
    caller, helper = _compile_incremental_inputs("ltoir")
    partial = Linker(
        caller,
        options=LinkerOptions(
            arch=ARCH,
            incremental=True,
            link_time_optimization=True,
        ),
    ).link("cubin")

    assert partial.code_type == "cubin"
    assert partial.code.startswith(b"\x7fELF")
    assert int.from_bytes(partial.code[16:18], "little") == 1  # ET_REL

    final = Linker(
        partial,
        helper,
        options=LinkerOptions(arch=ARCH, link_time_optimization=True),
    ).link("cubin")
    _launch_incrementally_linked_kernel(init_cuda, final)


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 3),
    reason="linked LTOIR output requires nvJitLink 13.3 or newer and matching cuda-bindings",
)
@pytest.mark.parametrize("non_ltoir_type", ("ptx", "cubin"))
def test_ltoir_output_rejects_inputs_without_ltoir(init_cuda, non_ltoir_type):
    caller, _ = _compile_incremental_inputs("ltoir")
    other_kernel = 'extern "C" __global__ void other_kernel() {}'
    non_ltoir_input = Program(
        other_kernel,
        "c++",
        ProgramOptions(relocatable_device_code=True),
    ).compile(non_ltoir_type)
    linker = Linker(
        caller,
        non_ltoir_input,
        options=LinkerOptions(
            arch=ARCH,
            incremental=True,
            link_time_optimization=True,
        ),
    )

    with pytest.raises(ValueError, match='LTOIR output is not supported with "ptx" or "cubin" inputs'):
        linker.link("ltoir")


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 2),
    reason="incremental linking requires nvJitLink 13.2 or newer",
)
def test_incremental_link_rejects_ptx_output(compile_ptx_functions):
    linker = Linker(
        *compile_ptx_functions,
        options=LinkerOptions(arch=ARCH, incremental=True),
    )
    with pytest.raises(ValueError, match="PTX output is not supported for incremental linking"):
        linker.link("ptx")


@pytest.mark.agent_authored(model="gpt-5.6")
def test_incremental_link_rejects_ptx_option(compile_ptx_functions):
    with pytest.raises(ValueError, match="incremental and ptx output options cannot be used together"):
        Linker(
            *compile_ptx_functions,
            options=LinkerOptions(
                arch=ARCH,
                incremental=True,
                link_time_optimization=True,
                ptx=True,
            ),
        )


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.skipif(is_culink_backend, reason="LTOIR output requires nvJitLink")
def test_ltoir_output_requires_lto(compile_ptx_functions):
    linker = Linker(*compile_ptx_functions, options=LinkerOptions(arch=ARCH))
    with pytest.raises(ValueError, match="LTOIR output requires link_time_optimization=True"):
        linker.link("ltoir")


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_backend_version_classmethod(monkeypatch):
    attr = inspect.getattr_static(Linker, "backend_version")
    assert isinstance(attr, classmethod)

    monkeypatch.setattr(_linker, "_use_nvjitlink_backend", True)
    monkeypatch.setattr(_linker, "_nvjitlink_version", (13, 5))
    assert Linker.backend_version() == (13, 5)

    monkeypatch.setattr(_linker, "_use_nvjitlink_backend", False)
    monkeypatch.setattr(_linker, "driver_version", lambda: (13, 2, 0))
    assert Linker.backend_version() == (13, 2)


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_backend_version_live():
    ver = Linker.backend_version()
    assert isinstance(ver, tuple) and len(ver) == 2
    assert all(isinstance(v, int) for v in ver)
    if not is_culink_backend:
        assert ver == nvjitlink_version


@pytest.mark.agent_authored(model="gemini-4-neon")
@pytest.mark.skipif(is_culink_backend, reason="as_bytes requires nvJitLink")
def test_linker_options_nvvm_latest_and_ofast_compile_as_bytes():
    opts = LinkerOptions(arch="sm_89", nvvm_latest=True, ofast_compile="min")
    flags = opts.as_bytes("nvjitlink")
    assert b"-nvvm-latest" in flags
    assert b"-Ofc=min" in flags

    opts_off = LinkerOptions(arch="sm_89", nvvm_latest=False)
    assert b"-nvvm-latest" not in opts_off.as_bytes("nvjitlink")


@pytest.mark.agent_authored(model="gemini-4-neon")
@pytest.mark.skipif(is_culink_backend, reason="nvJitLink version gates require nvJitLink")
@pytest.mark.parametrize(
    ("fake_ver", "opts_kwargs", "match"),
    [
        ((13, 4), {"nvvm_latest": True}, r"nvvm_latest requires nvJitLink 13\.5"),
        ((12, 5), {"ofast_compile": "max"}, r"ofast_compile='max' requires nvJitLink 12\.6"),
        ((12, 9), {"ofast_compile": "min"}, r"ofast_compile='min' requires nvJitLink 13\.0"),
    ],
)
def test_linker_option_version_gates(monkeypatch, compile_ptx_functions, fake_ver, opts_kwargs, match):
    monkeypatch.setattr(_linker, "_nvjitlink_version", fake_ver)
    with pytest.raises(RuntimeError, match=match):
        Linker(*compile_ptx_functions, options=LinkerOptions(arch=ARCH, **opts_kwargs))


@pytest.mark.agent_authored(model="gemini-4-neon")
@pytest.mark.skipif(is_culink_backend, reason="nvJitLink version gates require nvJitLink")
def test_linker_any_input_version_gate(monkeypatch, compile_ptx_functions):
    monkeypatch.setattr(_linker, "_nvjitlink_version", (12, 3))
    any_code = ObjectCode.from_any(compile_ptx_functions[0].code)
    with pytest.raises(RuntimeError, match=r'code_type="any" requires nvJitLink 12\.4'):
        Linker(any_code, options=LinkerOptions(arch=ARCH))


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_linker_any_input_rejected_on_driver_backend(monkeypatch, init_cuda):
    monkeypatch.setattr(_linker, "_use_nvjitlink_backend", False)
    monkeypatch.setattr(_linker, "_driver", driver)
    monkeypatch.setattr(_linker, "_inited", False)
    monkeypatch.setattr(_linker, "_driver_input_types", None)
    any_code = ObjectCode.from_any(b".version 7.0\n.target sm_80\n.address_size 64\n")
    with pytest.raises(ValueError, match=r'code_type="any" is not supported by the driver API'):
        Linker(any_code, options=LinkerOptions(arch=f"sm_{init_cuda.arch}"))


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_prepare_driver_options_rejects_no_cache_true_and_allows_false(driver_binding):
    with pytest.raises(ValueError, match="no_cache option is not supported by the driver API"):
        LinkerOptions(no_cache=True)._prepare_driver_options()
    formatted, keys = LinkerOptions(no_cache=False)._prepare_driver_options()
    assert driver_binding.CUjit_option.CU_JIT_CACHE_MODE not in keys


@pytest.mark.agent_authored(model="gemini-4-neon")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (12, 4),
    reason='code_type="any" requires nvJitLink 12.4 or newer',
)
def test_linker_any_input_round_trip(init_cuda, tmp_path):
    caller, helper = _compile_incremental_inputs("ptx")
    helper_path = tmp_path / "helper.ptx"
    helper_path.write_bytes(helper.code)

    linked = Linker(
        ObjectCode.from_any(caller.code),
        ObjectCode.from_any(helper_path),
        options=LinkerOptions(arch=ARCH),
    ).link("cubin")
    _launch_incrementally_linked_kernel(init_cuda, linked)


@pytest.mark.agent_authored(model="gemini-4-neon")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 0),
    reason="ofast_compile='min' requires nvJitLink 13.0 or newer",
)
def test_linker_ofast_compile_round_trip(init_cuda):
    caller, helper = _compile_incremental_inputs("ptx")
    linked = Linker(
        caller,
        helper,
        options=LinkerOptions(arch=ARCH, ofast_compile="min"),
    ).link("cubin")
    _launch_incrementally_linked_kernel(init_cuda, linked)


@pytest.mark.agent_authored(model="gemini-4-neon")
@pytest.mark.skipif(
    is_culink_backend or nvjitlink_version < (13, 5),
    reason="nvvm_latest requires nvJitLink 13.5 or newer",
)
def test_nvvm_latest_lto_end_to_end(init_cuda):
    try:
        from cuda.bindings import nvvm as nvvm_bindings

        major, minor, dmajor, dminor = nvvm_bindings.ir_version()
    except Exception:
        pytest.skip("libNVVM not available")

    arch = f"sm_{init_cuda.arch}"
    helper_ir = f"""target triple = "nvptx64-unknown-cuda"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
define i32 @incremental_helper() {{
  ret i32 42
}}
!nvvmir.version = !{{!0}}
!0 = !{{i32 {major}, i32 {minor}, i32 {dmajor}, i32 {dminor}}}
"""
    prog_helper = Program(helper_ir, "nvvm", ProgramOptions(arch=arch, nvvm_latest=True))
    try:
        helper_ltoir = prog_helper.compile("ltoir")
    finally:
        prog_helper.close()

    prog_caller = Program(
        incremental_caller,
        "c++",
        ProgramOptions(arch=arch, relocatable_device_code=True, link_time_optimization=True),
    )
    try:
        caller_ltoir = prog_caller.compile("ltoir")
    finally:
        prog_caller.close()

    if init_cuda.compute_capability < (10, 0) and nvjitlink_version < (13, 6):
        bad_linker = Linker(
            caller_ltoir,
            helper_ltoir,
            options=LinkerOptions(arch=arch, link_time_optimization=True),
        )
        try:
            with pytest.raises(nvJitLinkError):
                bad_linker.link("cubin")
        finally:
            bad_linker.close()

    linker = Linker(
        caller_ltoir,
        helper_ltoir,
        options=LinkerOptions(arch=arch, link_time_optimization=True, nvvm_latest=True),
    )
    try:
        cubin = linker.link("cubin")
    finally:
        linker.close()
    _launch_incrementally_linked_kernel(init_cuda, cubin)
