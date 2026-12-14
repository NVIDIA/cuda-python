# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes

import helpers
from cuda_python_test_helpers.marks import requires_module, skipif_need_cuda_headers
from helpers.misc import StreamWrapper

try:
    import cupy as cp
except ImportError:
    cp = None
import numpy as np
import pytest

from cuda.core import (
    Device,
    DeviceMemoryResource,
    LaunchConfig,
    LegacyPinnedMemoryResource,
    Program,
    ProgramOptions,
    StreamOptions,
    launch,
)
from cuda.core._memory._synchronous_memory_resource import _SynchronousMemoryResource
from cuda.core._utils.cuda_utils import CUDAError
from cuda.core.typing import ObjectCodeFormatType, SourceCodeType


def test_launch_config_init(init_cuda):
    config = LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1), shmem_size=0)
    assert config.grid == (1, 1, 1)
    assert config.block == (1, 1, 1)
    assert config.shmem_size == 0

    config = LaunchConfig(grid=(2, 2, 2), block=(2, 2, 2), shmem_size=1024)
    assert config.grid == (2, 2, 2)
    assert config.block == (2, 2, 2)
    assert config.shmem_size == 1024


def test_launch_config_invalid_values():
    with pytest.raises(ValueError):
        LaunchConfig(grid=0, block=1)

    with pytest.raises(ValueError):
        LaunchConfig(grid=(0, 1), block=1)

    with pytest.raises(ValueError):
        LaunchConfig(grid=(1, 1, 1), block=0)

    with pytest.raises(ValueError):
        LaunchConfig(grid=(1, 1, 1), block=(0, 1))


def test_launch_config_shmem_size():
    config = LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1), shmem_size=2048)
    assert config.shmem_size == 2048

    config = LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))
    assert config.shmem_size == 0


def test_launch_config_cluster_grid_conversion(init_cuda):
    """Test that LaunchConfig preserves original grid values and conversion happens in native config."""
    try:
        # Test case 1: 1D - Issue #867 example
        config = LaunchConfig(grid=4, cluster=2, block=32)
        assert config.grid == (4, 1, 1), f"Expected (4, 1, 1), got {config.grid}"
        assert config.cluster == (2, 1, 1), f"Expected (2, 1, 1), got {config.cluster}"
        assert config.block == (32, 1, 1), f"Expected (32, 1, 1), got {config.block}"

        # Test case 2: 2D grid and cluster
        config = LaunchConfig(grid=(2, 3), cluster=(2, 2), block=32)
        assert config.grid == (2, 3, 1), f"Expected (2, 3, 1), got {config.grid}"
        assert config.cluster == (2, 2, 1), f"Expected (2, 2, 1), got {config.cluster}"

        # Test case 3: 3D full specification
        config = LaunchConfig(grid=(2, 2, 2), cluster=(3, 3, 3), block=(8, 8, 8))
        assert config.grid == (2, 2, 2), f"Expected (2, 2, 2), got {config.grid}"
        assert config.cluster == (3, 3, 3), f"Expected (3, 3, 3), got {config.cluster}"

        # Test case 4: Identity case
        config = LaunchConfig(grid=1, cluster=1, block=32)
        assert config.grid == (1, 1, 1), f"Expected (1, 1, 1), got {config.grid}"

        # Test case 5: No cluster (should not convert grid)
        config = LaunchConfig(grid=4, block=32)
        assert config.grid == (4, 1, 1), f"Expected (4, 1, 1), got {config.grid}"
        assert config.cluster is None

    except CUDAError:
        pytest.skip("Driver or GPU not new enough for thread block clusters")


def test_launch_config_native_conversion(init_cuda):
    """Test that _to_native_launch_config correctly converts grid from cluster units to block units."""
    from cuda.core._launch_config import _to_native_launch_config

    try:
        # Test case 1: 1D - Issue #867 example
        config = LaunchConfig(grid=4, cluster=2, block=32)
        native_config = _to_native_launch_config(config)
        assert native_config.gridDimX == 8, f"Expected gridDimX=8, got {native_config.gridDimX}"
        assert native_config.gridDimY == 1, f"Expected gridDimY=1, got {native_config.gridDimY}"
        assert native_config.gridDimZ == 1, f"Expected gridDimZ=1, got {native_config.gridDimZ}"

        # Test case 2: 2D grid and cluster
        config = LaunchConfig(grid=(2, 3), cluster=(2, 2), block=32)
        native_config = _to_native_launch_config(config)
        assert native_config.gridDimX == 4, f"Expected gridDimX=4, got {native_config.gridDimX}"
        assert native_config.gridDimY == 6, f"Expected gridDimY=6, got {native_config.gridDimY}"
        assert native_config.gridDimZ == 1, f"Expected gridDimZ=1, got {native_config.gridDimZ}"

        # Test case 3: No cluster (should not convert grid)
        config = LaunchConfig(grid=4, block=32)
        native_config = _to_native_launch_config(config)
        assert native_config.gridDimX == 4, f"Expected gridDimX=4, got {native_config.gridDimX}"
        assert native_config.gridDimY == 1, f"Expected gridDimY=1, got {native_config.gridDimY}"
        assert native_config.gridDimZ == 1, f"Expected gridDimZ=1, got {native_config.gridDimZ}"

    except CUDAError:
        pytest.skip("Driver or GPU not new enough for thread block clusters")


def test_to_native_launch_config_no_cluster():
    """Covers the no-cluster path of _to_native_launch_config; no Hopper+ required."""
    from cuda.core._launch_config import _to_native_launch_config

    config = LaunchConfig(grid=(4, 5, 6), block=(7, 8, 9), shmem_size=128)
    native = _to_native_launch_config(config)
    assert native.gridDimX == 4, f"Expected gridDimX=4, got {native.gridDimX}"
    assert native.gridDimY == 5, f"Expected gridDimY=5, got {native.gridDimY}"
    assert native.gridDimZ == 6, f"Expected gridDimZ=6, got {native.gridDimZ}"
    assert native.blockDimX == 7, f"Expected blockDimX=7, got {native.blockDimX}"
    assert native.blockDimY == 8, f"Expected blockDimY=8, got {native.blockDimY}"
    assert native.blockDimZ == 9, f"Expected blockDimZ=9, got {native.blockDimZ}"
    assert native.sharedMemBytes == 128, f"Expected sharedMemBytes=128, got {native.sharedMemBytes}"
    assert native.numAttrs == 0, f"Expected numAttrs=0, got {native.numAttrs}"
    assert list(native.attrs) == [], f"Expected empty attrs, got {list(native.attrs)}"


def test_launch_config_cooperative_unsupported(monkeypatch):
    """LaunchConfig(is_cooperative=True) raises when device does not support it."""
    from cuda.core import _launch_config as _lc_mod

    class _FakeProps:
        cooperative_launch = False

    class _FakeDev:
        properties = _FakeProps()

    monkeypatch.setattr(_lc_mod, "Device", lambda: _FakeDev())
    with pytest.raises(CUDAError, match="cooperative kernels are not supported"):
        LaunchConfig(grid=1, block=1, is_cooperative=True)


def test_to_native_launch_config_cooperative(monkeypatch):
    """Covers the is_cooperative branch of _to_native_launch_config; Device is mocked so it runs on any GPU."""
    from cuda.bindings import driver
    from cuda.core import _launch_config as _lc_mod
    from cuda.core._launch_config import _to_native_launch_config

    class _FakeProps:
        cooperative_launch = True

    class _FakeDev:
        properties = _FakeProps()

    monkeypatch.setattr(_lc_mod, "Device", lambda: _FakeDev())

    config = LaunchConfig(grid=2, block=4, is_cooperative=True)
    native = _to_native_launch_config(config)
    assert native.gridDimX == 2
    assert native.blockDimX == 4
    assert native.numAttrs == 1
    attr = native.attrs[0]
    assert attr.id == driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE, (
        f"Expected CU_LAUNCH_ATTRIBUTE_COOPERATIVE, got {attr.id}"
    )
    assert attr.value.cooperative == 1, f"Expected cooperative=1, got {attr.value.cooperative}"


def test_to_native_launch_config_pdl():
    """LaunchConfig(programmatic_stream_serialization=True) maps to the PDL launch attribute."""
    from cuda.bindings import driver
    from cuda.core._launch_config import _to_native_launch_config

    config = LaunchConfig(grid=2, block=4, programmatic_stream_serialization=True)
    native = _to_native_launch_config(config)
    assert native.gridDimX == 2
    assert native.blockDimX == 4
    assert native.numAttrs == 1
    attr = native.attrs[0]
    assert attr.id == driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, (
        f"Expected CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, got {attr.id}"
    )
    assert attr.value.programmaticStreamSerializationAllowed == 1, (
        f"Expected programmaticStreamSerializationAllowed=1, got {attr.value.programmaticStreamSerializationAllowed}"
    )


@pytest.mark.parametrize(
    ("initial_priority", "updated_priority"),
    ((-1, 0), (0, -1), (0, 5)),
)
def test_launch_config_priority_getter_setter(init_cuda, initial_priority, updated_priority):
    """Direct attribute assignment (unlike __init__) is not range-checked."""
    config = LaunchConfig(grid=1, block=1, priority=initial_priority)

    assert config.priority == initial_priority
    config.priority = updated_priority
    assert config.priority == updated_priority


@pytest.mark.parametrize(
    ("priority", "expected_num_attrs"),
    ((None, 0), (0, 0), (-1, 1)),
)
def test_to_native_launch_config_priority(init_cuda, priority, expected_num_attrs):
    """LaunchConfig priority maps to the native attribute for nonzero values.

    priority=0 (and the None default, which is stored as 0) is treated the
    same as unset (numAttrs=0), matching the truthy check used both here and
    in the bound LaunchConfig._to_native_launch_config method.
    """
    from cuda.bindings import driver
    from cuda.core._launch_config import _to_native_launch_config

    config = LaunchConfig(grid=2, block=4, priority=priority)
    native = _to_native_launch_config(config)

    assert config.priority == (priority or 0)
    assert native.numAttrs == expected_num_attrs
    if expected_num_attrs == 0:
        assert list(native.attrs) == []
        return

    attr = native.attrs[0]
    assert attr.id == driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PRIORITY
    assert attr.value.priority == priority


@pytest.mark.parametrize("bound", ["below", "above"])
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_launch_config_rejects_priority_outside_device_range(init_cuda, bound):
    """Priorities outside either device limit are rejected without changing context."""
    from helpers.contexts import current_context_handle

    from cuda.core._utils.cuda_utils import driver, handle_return

    least, greatest = handle_return(driver.cuCtxGetStreamPriorityRange())
    priority = greatest - 1 if bound == "below" else least + 1
    previous = current_context_handle()
    with pytest.raises(ValueError):
        LaunchConfig(grid=1, block=1, priority=priority)
    assert current_context_handle() == previous


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_launch_config_priority_requires_current_context(init_cuda):
    """Priority validation fails clearly when no CUDA context is current."""
    from helpers.contexts import current_context_handle, no_current_context

    previous = current_context_handle()
    with no_current_context():
        with pytest.raises(RuntimeError):
            LaunchConfig(grid=1, block=1, priority=-1)
        assert current_context_handle() == 0
    assert current_context_handle() == previous


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_launch_priority_is_preserved_in_captured_kernel(init_cuda):
    """A nonzero launch priority reaches the captured kernel node and the graph executes."""
    from contextlib import closing

    from cuda.core._utils.cuda_utils import driver, handle_return
    from cuda.core.graph import GraphCompleteOptions, KernelNode

    least, greatest = handle_return(driver.cuCtxGetStreamPriorityRange())
    priority = greatest if greatest else least
    stream_priority = least if priority != least else greatest
    if not priority or priority == stream_priority:
        pytest.skip("device lacks a nonzero priority distinct from the stream priority")
    arch = "sm_" + "".join(str(part) for part in init_cuda.compute_capability)
    code = 'extern "C" __global__ void write_priority(int* out) { *out = 37; }'
    with (
        closing(init_cuda.create_stream(options=StreamOptions(priority=stream_priority))) as stream,
        LegacyPinnedMemoryResource().allocate(4) as buffer,
        closing(Program(code, "c++", ProgramOptions(arch=arch))) as program,
        closing(stream.create_graph_builder()) as builder,
    ):
        result = np.from_dlpack(buffer).view(np.int32)
        result[0] = 0
        kernel = program.compile("cubin").get_kernel("write_priority")
        builder.begin_building()
        try:
            launch(builder, LaunchConfig(grid=1, block=1, priority=priority), kernel, buffer)
        finally:
            builder.end_building()
        nodes = [node for node in builder.graph_definition.nodes() if isinstance(node, KernelNode)]
        assert len(nodes) == 1
        attrs = handle_return(
            driver.cuGraphKernelNodeGetAttribute(
                nodes[0].handle, driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PRIORITY
            )
        )
        assert attrs.priority == priority
        with closing(builder.complete(GraphCompleteOptions(use_node_priority=True))) as graph:
            graph.launch(stream)
            stream.sync()
            assert result[0] == 37


@skipif_need_cuda_headers
def test_pdl_primary_secondary_overlap_same_stream(init_cuda):
    """Primary + secondary PDL launch on one stream can overlap on Hopper+.

    Secondary is launched with ``programmatic_stream_serialization=True``. After
    the primary triggers completion, it spins until it observes a flag written by
    the secondary's independent preamble — proving both grids were resident at
    once. Without PDL, the secondary cannot start until the primary exits.

    Note concurrency is opportunistic, so a missing overlap execution is reported as
    an expected failure.
    """
    dev = init_cuda
    if dev.compute_capability < (9, 0):
        pytest.skip("Programmatic Dependent Launch requires compute capability >= 9.0")
    stream = dev.create_stream(options=StreamOptions(nonblocking=True))

    # clock64 budgets are in GPU cycles; keep the post-trigger window long enough
    # for the secondary to boot, but short enough for a unit test.
    code = r"""
    #include <cuda_device_runtime_api.h>

    extern "C" __global__ void primary_kernel(int* secondary_started, int* overlapped) {
        cudaTriggerProgrammaticLaunchCompletion();

        const long long deadline = clock64() + 100000000LL;  // ~50ms @ ~2GHz
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            while (clock64() < deadline) {
                if (atomicAdd(secondary_started, 0) != 0) {
                    atomicExch(overlapped, 1);
                    return;
                }
                __nanosleep(1000);
            }
        }
    }

    extern "C" __global__ void secondary_kernel(int* secondary_started) {
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            atomicExch(secondary_started, 1);
        }
    }
    """

    arch = "".join(f"{i}" for i in dev.compute_capability)
    pro_opts = ProgramOptions(std="c++17", arch=f"sm_{arch}", include_path=helpers.CUDA_INCLUDE_PATH)
    prog = Program(code, code_type="c++", options=pro_opts)
    mod = prog.compile("cubin")
    primary = mod.get_kernel("primary_kernel")
    secondary = mod.get_kernel("secondary_kernel")

    mr = LegacyPinnedMemoryResource()
    secondary_started = np.from_dlpack(mr.allocate(4)).view(np.int32)
    overlapped = np.from_dlpack(mr.allocate(4)).view(np.int32)

    primary_cfg = LaunchConfig(grid=1, block=1)
    secondary_cfg = LaunchConfig(grid=1, block=1, programmatic_stream_serialization=True)
    secondary_serial_cfg = LaunchConfig(grid=1, block=1)

    def _run(secondary_launch_cfg: LaunchConfig) -> int:
        secondary_started[0] = 0
        overlapped[0] = 0
        launch(stream, primary_cfg, primary, secondary_started.ctypes.data, overlapped.ctypes.data)
        launch(stream, secondary_launch_cfg, secondary, secondary_started.ctypes.data)
        stream.sync()
        return int(overlapped[0])

    # Without the PDL attribute, same-stream kernels stay serialized.
    assert _run(secondary_serial_cfg) == 0, "Expected no overlap when programmatic_stream_serialization is False"

    # PDL overlap is opportunistic; retry a few times on a quiet GPU.
    saw_overlap = False
    for _ in range(5):
        if _run(secondary_cfg) == 1:
            saw_overlap = True
            break

    if not saw_overlap:
        # Overlap is never guaranteed by the driver, so a miss is reported as an
        # expected failure rather than turning a busy GPU into a red CI run.
        pytest.xfail(
            "PDL (Programmatic Dependent Launch) overlap was not observed. "
            "If this keeps xfailing in CI, manually re-check on a quiet Hopper+ GPU."
        )

    print(
        f"PDL (Programmatic Dependent Launch) overlap verified on {dev.name} compute capability {dev.compute_capability}",
        flush=True,
    )


def test_launch_config_cluster_accepts_hopper_cc(monkeypatch):
    """LaunchConfig accepts ``cluster`` when the device reports compute
    capability >= 9.0. Device is mocked so the cluster-cast branch runs on any
    GPU (real cluster support otherwise requires Hopper+)."""
    from cuda.core import _launch_config as _lc_mod

    class _FakeDev:
        compute_capability = (9, 0)

    # looked_up confirms the mock took effect.
    looked_up = []
    monkeypatch.setattr(_lc_mod, "Device", lambda: looked_up.append(1) or _FakeDev())

    config = LaunchConfig(grid=(2, 3), cluster=(2, 2), block=32)
    assert looked_up, "Device was not looked up via the module global; mock did not take effect"
    assert config.cluster == (2, 2, 1)
    assert config.grid == (2, 3, 1)


def test_launch_config_cluster_rejects_pre_hopper_cc(monkeypatch):
    """LaunchConfig(cluster=...) raises on a device with compute capability < 9.0."""
    from cuda.core import _launch_config as _lc_mod

    class _FakeDev:
        compute_capability = (8, 6)

    # looked_up confirms the mock took effect.
    looked_up = []
    monkeypatch.setattr(_lc_mod, "Device", lambda: looked_up.append(1) or _FakeDev())

    with pytest.raises(CUDAError, match="thread block clusters are not supported"):
        LaunchConfig(grid=2, cluster=2, block=32)
    assert looked_up, "Device was not looked up via the module global; mock did not take effect"


def test_to_native_launch_config_cluster_branch():
    """Covers the cluster branch of ``_to_native_launch_config`` (grid is
    converted from cluster units to block units, plus the cluster-dimension
    attribute) without requiring Hopper.

    The cc gate lives in ``LaunchConfig.__init__``; ``cluster`` itself is a
    public attribute, so setting it on a cluster-free config yields the exact
    object ``__init__`` would build on Hopper and lets the conversion run on
    any GPU.

    Note: this exercises the standalone ``cpdef _to_native_launch_config``
    function (a duplicate of the ``LaunchConfig._to_native_launch_config``
    cdef method, slated for removal once all modules are cythonized), not the
    cdef method that ``launch`` / ``Module`` actually call in production.
    """
    from cuda.bindings import driver
    from cuda.core._launch_config import _to_native_launch_config

    config = LaunchConfig(grid=(2, 3, 4), block=(5, 6, 7))
    config.cluster = (2, 2, 2)
    native = _to_native_launch_config(config)

    # grid (in cluster units) * cluster -> block units
    assert native.gridDimX == 4
    assert native.gridDimY == 6
    assert native.gridDimZ == 8
    assert native.blockDimX == 5
    assert native.blockDimY == 6
    assert native.blockDimZ == 7
    assert native.numAttrs == 1
    attr = native.attrs[0]
    assert attr.id == driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    assert (attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z) == (2, 2, 2)


@pytest.mark.agent_authored(model="cursor-grok-4.6")
def test_launch_config_cluster_scheduling_policy(monkeypatch):
    """Ctor, getter/setter, and native attrs for all policy strings."""
    from cuda.bindings import driver
    from cuda.core import _launch_config as _lc_mod
    from cuda.core._launch_config import _to_native_launch_config

    class _FakeDev:
        compute_capability = (9, 0)

    monkeypatch.setattr(_lc_mod, "Device", lambda: _FakeDev())
    pref = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE

    for policy in LaunchConfig._CLUSTER_SCHED_POLICY_TO_DRIVER:
        cfg = LaunchConfig(grid=1, block=1)
        assert cfg.cluster_scheduling_policy_preference is None
        cfg.cluster_scheduling_policy_preference = policy
        assert cfg.cluster_scheduling_policy_preference is policy

        cfg = LaunchConfig(grid=2, block=4, cluster_scheduling_policy_preference=policy)
        assert cfg.cluster_scheduling_policy_preference is policy
        native = _to_native_launch_config(cfg)
        assert native.numAttrs == 1
        assert native.attrs[0].id == pref
        assert int(native.attrs[0].value.clusterSchedulingPolicyPreference) == int(
            getattr(driver.CUclusterSchedulingPolicy, f"CU_CLUSTER_SCHEDULING_POLICY_{policy}")
        )
        cfg.cluster_scheduling_policy_preference = None
        assert cfg.cluster_scheduling_policy_preference is None

    cfg = LaunchConfig(
        grid=(2, 1, 1),
        block=32,
        cluster=(2, 1, 1),
        cluster_scheduling_policy_preference="SPREAD",
    )
    native = _to_native_launch_config(cfg)
    assert native.numAttrs == 2
    attr_ids = {attr.id for attr in native.attrs}
    assert driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION in attr_ids
    assert pref in attr_ids


@pytest.mark.agent_authored(model="cursor-grok-4.6")
def test_launch_config_cluster_scheduling_policy_rejected(monkeypatch):
    """Invalid values and pre-Hopper devices are rejected."""
    from cuda.core import _launch_config as _lc_mod

    with pytest.raises(ValueError, match="not a valid cluster_scheduling_policy_preference"):
        LaunchConfig(grid=1, block=1, cluster_scheduling_policy_preference="NOT_A_POLICY")

    class _FakeDev:
        compute_capability = (8, 6)

    looked_up = []
    monkeypatch.setattr(_lc_mod, "Device", lambda: looked_up.append(1) or _FakeDev())
    with pytest.raises(CUDAError, match="cluster launch attributes are not supported"):
        LaunchConfig(
            grid=2,
            block=32,
            cluster_scheduling_policy_preference="SPREAD",
        )
    assert looked_up, "Device was not looked up via the module global; mock did not take effect"


@pytest.mark.agent_authored(model="cursor-grok-4.6")
def test_launch_cluster_scheduling_policy_smoke(init_cuda):
    """launch() accepts each policy on Hopper+ (skip on CC < 9.0)."""
    dev = Device()
    if dev.compute_capability < (9, 0):
        pytest.skip("Cluster scheduling policy requires compute capability >= 9.0")

    prog = Program('extern "C" __global__ void noop() {}', SourceCodeType.CXX)
    kernel = prog.compile(ObjectCodeFormatType.CUBIN).get_kernel("noop")
    stream = dev.default_stream
    for policy in LaunchConfig._CLUSTER_SCHED_POLICY_TO_DRIVER:
        launch(
            stream,
            LaunchConfig(
                grid=1,
                block=32,
                cluster=(2, 1, 1),
                cluster_scheduling_policy_preference=policy,
            ),
            kernel,
        )
    stream.sync()


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize("none_arg", ["config", "kernel"])
def test_launch_rejects_none(init_cuda, none_arg):
    """None for a cdef-class argument raises TypeError instead of reaching C."""
    program = Program('extern "C" __global__ void my_kernel() {}', SourceCodeType.CXX)
    ker = program.compile(ObjectCodeFormatType.CUBIN).get_kernel("my_kernel")
    config = LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))
    args = {"config": config, "kernel": ker}
    args[none_arg] = None

    with pytest.raises(TypeError):
        launch(Device().create_stream(), args["config"], args["kernel"])


def test_launch_invalid_values(init_cuda):
    code = 'extern "C" __global__ void my_kernel() {}'
    program = Program(code, SourceCodeType.CXX)
    mod = program.compile(ObjectCodeFormatType.CUBIN)

    stream = Device().create_stream()
    ker = mod.get_kernel("my_kernel")
    config = LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1), shmem_size=0)

    with pytest.raises(TypeError):
        launch(None, ker, config)

    with pytest.raises(TypeError):
        launch(stream, None, config)

    with pytest.raises(TypeError):
        launch(stream, ker, None)

    msg = (
        r"Passing foreign stream objects to this function via the stream "
        r"protocol is deprecated\. Convert the object explicitly using "
        r"Stream\(obj\) instead\."
    )
    with pytest.warns(DeprecationWarning, match=msg):
        launch(StreamWrapper(stream), config, ker)

    launch(stream, config, ker)
    stream.sync()  # TODO(#1539)


# Parametrize: (python_type, cpp_type, init_value)
PARAMS = (
    (bool, "bool", True),
    (float, "double", 2.718),
    (np.bool, "bool", True),
    (np.int8, "signed char", -42),
    (np.int16, "signed short", -1234),
    (np.int32, "signed int", -123456),
    (np.int64, "signed long long", -123456789),
    (np.uint8, "unsigned char", 42),
    (np.uint16, "unsigned short", 1234),
    (np.uint32, "unsigned int", 123456),
    (np.uint64, "unsigned long long", 123456789),
    (np.float32, "float", 3.14),
    (np.float64, "double", 2.718),
    (ctypes.c_bool, "bool", True),
    (ctypes.c_int8, "signed char", -42),
    (ctypes.c_int16, "signed short", -1234),
    (ctypes.c_int32, "signed int", -123456),
    (ctypes.c_int64, "signed long long", -123456789),
    (ctypes.c_uint8, "unsigned char", 42),
    (ctypes.c_uint16, "unsigned short", 1234),
    (ctypes.c_uint32, "unsigned int", 123456),
    (ctypes.c_uint64, "unsigned long long", 123456789),
    (ctypes.c_float, "float", 3.14),
    (ctypes.c_double, "double", 2.718),
)
if helpers.CCCL_INCLUDE_PATHS is not None:
    PARAMS += (
        (np.float16, "half", 0.78),
        (np.complex64, "cuda::std::complex<float>", 1 + 2j),
        (np.complex128, "cuda::std::complex<double>", -3 - 4j),
        (complex, "cuda::std::complex<double>", 5 - 7j),
    )

# Kernel source shared by test_launch_scalar_argument and
# test_launch_numpy_scalar_subclass_fallback. The write_scalar_module fixture
# below compiles it once per module.
_WRITE_SCALAR_SRC = r"""
template <typename T>
__global__ void write_scalar(T* arr, T val) {
    arr[0] = val;
}
"""
_CCCL_HEADERS = r"""
#include <cuda_fp16.h>
#include <cuda/std/complex>
"""


@pytest.fixture(scope="module")
def write_scalar_module():
    # One compile for the header-bearing scalar items; each item still launches
    # its own instantiation, so the per-type argument paths stay covered.
    dev = Device(0)
    arch = "".join(f"{i}" for i in dev.compute_capability)
    code = _WRITE_SCALAR_SRC
    if helpers.CCCL_INCLUDE_PATHS is not None:
        code = _CCCL_HEADERS + code
    names = {f"write_scalar<{cpp_type}>" for _, cpp_type, _ in PARAMS}
    names |= {f"write_scalar<{cpp_type}>" for _, _, cpp_type, _ in _NUMPY_SUBCLASS_FALLBACK_PARAMS}
    pro_opts = ProgramOptions(std="c++17", arch=f"sm_{arch}", include_path=helpers.CCCL_INCLUDE_PATHS)
    prog = Program(code, code_type="c++", options=pro_opts)
    return prog.compile("cubin", name_expressions=tuple(sorted(names)))


@pytest.mark.parametrize("python_type, cpp_type, init_value", PARAMS)
@requires_module(np, "2.2.5", reason="need numpy 2.2.5+ (numpy GH #28632)")
def test_launch_scalar_argument(init_cuda, write_scalar_module, python_type, cpp_type, init_value):
    dev = init_cuda

    # Prepare pinned host array
    mr = LegacyPinnedMemoryResource()
    b = mr.allocate(np.dtype(python_type).itemsize)
    arr = np.from_dlpack(b).view(python_type)
    arr[:] = 0

    # Prepare scalar argument in Python
    scalar = python_type(init_value)

    # The kernel is compiled once per module; fetch this type's instantiation.
    ker = write_scalar_module.get_kernel(f"write_scalar<{cpp_type}>")

    # Launch with 1 thread
    stream = dev.default_stream
    config = LaunchConfig(grid=1, block=1)
    launch(stream, config, ker, arr.ctypes.data, scalar)
    stream.sync()

    # Check result
    assert arr[0] == init_value, f"Expected {init_value}, got {arr[0]}"


@skipif_need_cuda_headers  # cg
def test_cooperative_launch():
    dev = Device()
    dev.set_current()
    s = dev.create_stream(options=StreamOptions(nonblocking=True))

    # CUDA kernel templated on type T
    code = r"""
    #include <cooperative_groups.h>

    extern "C" __global__ void test_grid_sync() {
        namespace cg = cooperative_groups;
        auto grid = cg::this_grid();
        grid.sync();
    }
    """

    # Compile and force instantiation for this type
    arch = "".join(f"{i}" for i in dev.compute_capability)
    pro_opts = ProgramOptions(std="c++17", arch=f"sm_{arch}", include_path=helpers.CCCL_INCLUDE_PATHS)
    prog = Program(code, code_type="c++", options=pro_opts)
    ker = prog.compile("cubin").get_kernel("test_grid_sync")

    # # Launch without setting is_cooperative
    # # Commented out as this seems to be a sticky error...
    # config = LaunchConfig(grid=1, block=1)
    # launch(s, config, ker)
    # from cuda.core._utils.cuda_utils import CUDAError
    # with pytest.raises(CUDAError) as e:
    #     s.sync()
    # assert "CUDA_ERROR_LAUNCH_FAILED" in str(e)

    # Crazy grid sizes would not work
    block = 128
    config = LaunchConfig(grid=dev.properties.max_grid_dim_x // block + 1, block=block, is_cooperative=True)
    with pytest.raises(ValueError):
        launch(s, config, ker)

    # This works just fine
    config = LaunchConfig(grid=1, block=1, is_cooperative=True)
    launch(s, config, ker)
    s.sync()


@pytest.mark.skipif(cp is None, reason="cupy not installed")
@pytest.mark.parametrize(
    "memory_resource_class",
    [
        "device_memory_resource",  # kludgy, but can go away after #726 is resolved
        pytest.param(
            LegacyPinnedMemoryResource,
            marks=requires_module(np, "2.2.5", reason="need numpy 2.2.5+ (numpy GH #28632)"),
        ),
    ],
)
def test_launch_with_buffers_allocated_by_memory_resource(init_cuda, memory_resource_class):
    """Test that kernels can access memory allocated by memory resources."""
    dev = Device()
    dev.set_current()
    stream = dev.create_stream()
    # tell CuPy to use our stream as the current stream:
    cp.cuda.ExternalStream(int(stream.handle)).use()

    # Kernel that operates on memory
    code = """
    extern "C"
    __global__ void memory_ops(float* data, size_t N) {
        const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid < N) {
            // Access memory (device or pinned)
            data[tid] = data[tid] * 3.0f;
        }
    }
    """

    # Compile kernel
    arch = "".join(f"{i}" for i in dev.compute_capability)
    program_options = ProgramOptions(std="c++17", arch=f"sm_{arch}")
    prog = Program(code, code_type="c++", options=program_options)
    mod = prog.compile("cubin")
    kernel = mod.get_kernel("memory_ops")

    # Create memory resource
    if memory_resource_class == "device_memory_resource":
        if dev.properties.memory_pools_supported:
            mr = DeviceMemoryResource(dev.device_id)
        else:
            mr = _SynchronousMemoryResource(dev.device_id)
        name = memory_resource_class
    else:
        mr = memory_resource_class()
        name = str(mr)

    # Allocate memory
    size = 1024
    dtype = np.float32
    element_size = dtype().itemsize
    total_size = size * element_size

    buffer = mr.allocate(total_size, stream=stream)

    # Create array view based on memory type
    if mr.is_host_accessible:
        # For pinned memory, use numpy
        array = np.from_dlpack(buffer).view(dtype=dtype)
    else:
        array = cp.from_dlpack(buffer).view(dtype=dtype)

    # Initialize data with random values
    if mr.is_host_accessible:
        rng = np.random.default_rng()
        array[:] = rng.random(size, dtype=dtype)
    else:
        rng = cp.random.default_rng()
        array[:] = rng.random(size, dtype=dtype)

    # Store original values for verification
    original = array.copy()

    # Sync before kernel launch
    stream.sync()

    # Launch kernel
    block = 256
    grid = (size + block - 1) // block
    config = LaunchConfig(grid=grid, block=block)

    launch(stream, config, kernel, buffer, np.uint64(size))
    stream.sync()

    # Verify kernel operations
    assert cp.allclose(array, original * 3.0), f"{name} operation failed"

    # Clean up
    buffer.close(stream)
    stream.close()

    cp.cuda.Stream.null.use()  # reset CuPy's current stream to the null stream

    # Verify buffer is properly closed
    assert buffer.handle == 0, f"{name} buffer should be closed"


def test_kernel_arg_unsupported_type():
    from cuda.core._kernel_arg_handler import ParamHolder

    with pytest.raises(TypeError, match="unsupported type"):
        ParamHolder(["not_a_valid_kernel_arg"])


def test_kernel_arg_ctypes_subclass_isinstance_fallback():
    """Subclassed ctypes types hit the isinstance fallback in prepare_ctypes_arg."""
    from cuda.core._kernel_arg_handler import ParamHolder

    class MyInt32(ctypes.c_int32):
        pass

    class MyFloat(ctypes.c_float):
        pass

    class MyBool(ctypes.c_bool):
        pass

    # These should NOT raise; they should be handled via isinstance fallback
    holder = ParamHolder([MyInt32(42), MyFloat(3.14), MyBool(True)])
    assert holder.ptr != 0


@pytest.mark.agent_authored(model="claude-opus-4.8")
@requires_module(np, "2.2.5", reason="need numpy 2.2.5+ (numpy GH #28632)")
@pytest.mark.parametrize(
    ("base_type", "np_dtype", "cpp_type", "raw_value"),
    [
        # ctypes scalar subclasses — one per prepare_ctypes_arg isinstance-fallback
        # branch. Values are chosen to expose a wrong width/sign: unsigned values
        # exceed the same-width signed max, and c_uint64 exceeds uint32 max so a
        # uint64 branch misrouted to prepare_arg[uint32_t] truncates 0x1_0000_0001
        # to 1 and fails the readback.
        (ctypes.c_bool, np.bool_, "bool", True),
        (ctypes.c_int8, np.int8, "signed char", -42),
        (ctypes.c_int16, np.int16, "signed short", -1234),
        (ctypes.c_int32, np.int32, "signed int", -123456),
        (ctypes.c_int64, np.int64, "signed long long", -123456789),
        (ctypes.c_uint8, np.uint8, "unsigned char", 200),
        (ctypes.c_uint16, np.uint16, "unsigned short", 60000),
        (ctypes.c_uint32, np.uint32, "unsigned int", 4000000000),
        (ctypes.c_uint64, np.uint64, "unsigned long long", 0x1_0000_0001),
        (ctypes.c_float, np.float32, "float", 3.14),
        (ctypes.c_double, np.float64, "double", 2.718281828),
        # numpy scalar subclass — prepare_numpy_arg fallback
        (np.float32, np.float32, "float", 3.14),
    ],
    ids=[
        "ctypes_bool",
        "ctypes_int8",
        "ctypes_int16",
        "ctypes_int32",
        "ctypes_int64",
        "ctypes_uint8",
        "ctypes_uint16",
        "ctypes_uint32",
        "ctypes_uint64",
        "ctypes_float",
        "ctypes_double",
        "numpy_float32",
    ],
)
def test_launch_scalar_argument_subclass_fallback(init_cuda, base_type, np_dtype, cpp_type, raw_value):
    """Subclassed scalar arguments survive fallback handling and reach the kernel
    with the correct width/sign. The readback value (not just ptr != 0) guards each
    fallback branch against marshalling the wrong C type, e.g. uint64 -> uint32_t."""

    class Subclassed(base_type):
        pass

    scalar = Subclassed(raw_value)
    expected = np_dtype(raw_value)

    dev = init_cuda

    mr = LegacyPinnedMemoryResource()
    b = mr.allocate(np.dtype(np_dtype).itemsize)
    arr = np.from_dlpack(b).view(np_dtype)
    arr[:] = 0

    code = r"""
    template <typename T>
    __global__ void write_scalar(T* arr, T val) {
        arr[0] = val;
    }
    """

    arch = "".join(f"{i}" for i in dev.compute_capability)
    pro_opts = ProgramOptions(std="c++17", arch=f"sm_{arch}")
    prog = Program(code, code_type="c++", options=pro_opts)
    ker_name = f"write_scalar<{cpp_type}>"
    mod = prog.compile("cubin", name_expressions=(ker_name,))
    ker = mod.get_kernel(ker_name)

    stream = dev.default_stream
    config = LaunchConfig(grid=1, block=1)
    launch(stream, config, ker, arr.ctypes.data, scalar)
    stream.sync()

    assert arr[0] == expected


def test_kernel_arg_numpy_subclass_isinstance_fallback():
    """Subclassed numpy scalars hit the isinstance fallback in prepare_numpy_arg."""
    from cuda.core._kernel_arg_handler import ParamHolder

    class MyInt32(np.int32):
        pass

    class MyFloat32(np.float32):
        pass

    holder = ParamHolder([MyInt32(7), MyFloat32(2.5)])
    assert holder.ptr != 0


def test_kernel_arg_python_isinstance_fallbacks():
    """Subclassed Python builtins hit the isinstance fallback in ParamHolder."""
    from cuda.core._kernel_arg_handler import ParamHolder

    class MyBool(int):
        """type(x) is not int, so fast path skips; isinstance(x, int) catches it."""

    class MyFloat(float):
        pass

    class MyComplex(complex):
        pass

    holder = ParamHolder([MyBool(1), MyFloat(1.5), MyComplex(1 + 2j)])
    assert holder.ptr != 0


_NUMPY_SUBCLASS_FALLBACK_PARAMS = [
    # One case per prepare_numpy_arg isinstance-fallback branch (exact type is
    # skipped because type(arg) is the subclass). Values catch width/sign mixups.
    (np.bool_, np.bool_, "bool", True),
    (np.int8, np.int8, "signed char", -42),
    (np.int16, np.int16, "signed short", -1234),
    (np.int32, np.int32, "signed int", -123456),
    (np.int64, np.int64, "signed long long", -123456789),
    (np.uint8, np.uint8, "unsigned char", 200),
    (np.uint16, np.uint16, "unsigned short", 60000),
    (np.uint32, np.uint32, "unsigned int", 4000000000),
    (np.uint64, np.uint64, "unsigned long long", 0x1_0000_0001),
    (np.float64, np.float64, "double", 2.718281828),
]
_NUMPY_SUBCLASS_FALLBACK_IDS = [
    "numpy_bool",
    "numpy_int8",
    "numpy_int16",
    "numpy_int32",
    "numpy_int64",
    "numpy_uint8",
    "numpy_uint16",
    "numpy_uint32",
    "numpy_uint64",
    "numpy_float64",
]
if helpers.CCCL_INCLUDE_PATHS is not None:
    _NUMPY_SUBCLASS_FALLBACK_PARAMS += [
        (np.float16, np.float16, "half", 0.78),
        (np.complex64, np.complex64, "cuda::std::complex<float>", 1 + 2j),
        (np.complex128, np.complex128, "cuda::std::complex<double>", -3 - 4j),
    ]
    _NUMPY_SUBCLASS_FALLBACK_IDS += ["numpy_float16", "numpy_complex64", "numpy_complex128"]


@requires_module(np, "2.2.5", reason="need numpy 2.2.5+ (numpy GH #28632)")
@pytest.mark.parametrize(
    ("base_type", "np_dtype", "cpp_type", "raw_value"),
    _NUMPY_SUBCLASS_FALLBACK_PARAMS,
    ids=_NUMPY_SUBCLASS_FALLBACK_IDS,
)
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_launch_numpy_scalar_subclass_fallback(
    init_cuda, write_scalar_module, base_type, np_dtype, cpp_type, raw_value
):
    """Subclassed numpy scalars take prepare_numpy_arg's isinstance fallback and reach the kernel (readback)."""

    class Subclassed(base_type):
        pass

    scalar = Subclassed(raw_value)
    expected = np_dtype(raw_value)

    dev = init_cuda

    mr = LegacyPinnedMemoryResource()
    b = mr.allocate(np.dtype(np_dtype).itemsize)
    arr = np.from_dlpack(b).view(np_dtype)
    arr[:] = 0

    # The kernel is compiled once per module; fetch this type's instantiation.
    ker = write_scalar_module.get_kernel(f"write_scalar<{cpp_type}>")

    stream = dev.default_stream
    config = LaunchConfig(grid=1, block=1)
    launch(stream, config, ker, arr.ctypes.data, scalar)
    stream.sync()

    assert arr[0] == expected


# Truncates to 1 if the launcher packs the handle as uint32 instead of uint64.
_UINT64_HANDLE_VALUE = 0x1_0000_0001


def _compile_write_ull_kernel(dev):
    code = r"""
    extern "C" __global__ void write_ull(unsigned long long *out, unsigned long long val) {
        *out = val;
    }
    """
    arch = "".join(f"{i}" for i in dev.compute_capability)
    prog = Program(code, code_type="c++", options=ProgramOptions(std="c++17", arch=f"sm_{arch}"))
    return prog.compile("cubin", name_expressions=("write_ull",)).get_kernel("write_ull")


def _assert_kernel_sees_ull(dev, kernel_arg, expected):
    mr = LegacyPinnedMemoryResource()
    buf = mr.allocate(np.dtype(np.uint64).itemsize)
    try:
        arr = np.from_dlpack(buf).view(np.uint64)
        arr[:] = 0
        ker = _compile_write_ull_kernel(dev)
        stream = dev.default_stream
        launch(stream, LaunchConfig(grid=1, block=1), ker, arr.ctypes.data, kernel_arg)
        stream.sync()
        assert int(arr[0]) == int(expected)
    finally:
        buf.close()


@pytest.mark.parametrize("use_subclass", [False, True], ids=["exact_type", "subclass_fallback"])
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_launch_graph_conditional_handle_as_kernel_arg(init_cuda, use_subclass):
    """CUgraphConditionalHandle is packed as its uint64 value (readback)."""
    from cuda.bindings import driver

    class SubclassedHandle(driver.CUgraphConditionalHandle):
        pass

    handle_cls = SubclassedHandle if use_subclass else driver.CUgraphConditionalHandle
    handle = handle_cls(_UINT64_HANDLE_VALUE)

    dev = Device()
    dev.set_current()
    _assert_kernel_sees_ull(dev, handle, _UINT64_HANDLE_VALUE)


@pytest.mark.parametrize("allocation", ["managed", "virtual"])
@pytest.mark.agent_authored(model="gpt-6-sol")
def test_launch_buffer_subclasses_preserve_kernel_arguments(init_cuda, allocation):
    """Managed and virtual buffers marshal their device pointers into kernels."""
    from contextlib import ExitStack

    from cuda.bindings import driver
    from cuda.core import ManagedBuffer
    from cuda.core._utils.cuda_utils import handle_return

    device = init_cuda
    if allocation == "managed" and not device.properties.managed_memory:
        pytest.skip("Device does not support managed memory")
    if allocation == "virtual" and not device.properties.virtual_memory_management_supported:
        pytest.skip("Device does not support CUDA virtual memory")
    source = np.arange(16, dtype=np.int32)
    actual = np.empty_like(source)
    stream = device.create_stream()
    buffer = program = managed_pointer = None
    try:
        if allocation == "managed":
            managed_pointer = handle_return(
                driver.cuMemAllocManaged(source.nbytes, driver.CUmemAttach_flags.CU_MEM_ATTACH_GLOBAL)
            )
            buffer = ManagedBuffer.from_handle(managed_pointer, source.nbytes)
            assert isinstance(buffer, ManagedBuffer)
        else:
            from cuda.core import VirtualMemoryBuffer, VirtualMemoryResource, VirtualMemoryResourceOptions

            resource = VirtualMemoryResource(device, VirtualMemoryResourceOptions(handle_type=None))
            buffer = resource.allocate(source.nbytes, stream=stream)
            assert isinstance(buffer, VirtualMemoryBuffer)
        handle_return(driver.cuMemcpyHtoDAsync(buffer.handle, source.ctypes.data, source.nbytes, stream.handle))
        program = Program(
            'extern "C" __global__ void update(int* data, int offset) { '
            "int i = threadIdx.x; data[i] = data[i] * 3 + offset; }",
            "c++",
        )
        module = program.compile("cubin")
        kernel = module.get_kernel("update")
        launch(stream, LaunchConfig(grid=1, block=16), kernel, buffer, np.int32(7))
        stream.sync()
        handle_return(driver.cuMemcpyDtoH(actual.ctypes.data, buffer.handle, actual.nbytes))
        np.testing.assert_array_equal(actual, source * 3 + 7)
        buffer.close()
        assert buffer.is_closed
        with pytest.raises(RuntimeError, match="Buffer has been closed"):
            launch(stream, LaunchConfig(grid=1, block=16), kernel, buffer, np.int32(7))
    finally:
        # Attempt every cleanup even if synchronization or another cleanup fails.
        with ExitStack() as cleanup:
            cleanup.callback(stream.close)
            if program is not None:
                cleanup.callback(program.close)
            if managed_pointer is not None:
                cleanup.callback(lambda: handle_return(driver.cuMemFree(managed_pointer)))
            if buffer is not None:
                cleanup.callback(buffer.close)
            stream.sync()


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_param_holder_instances_own_independent_storage():
    """Simultaneously live ParamHolder objects do not alias each other's argument slots."""
    from cuda.core._kernel_arg_handler import ParamHolder

    h1 = ParamHolder([11, 22, 33])
    h2 = ParamHolder([44, 55, 66])
    assert h1.ptr != 0
    assert h2.ptr != 0
    assert h1.ptr != h2.ptr

    ptrs1 = (ctypes.c_void_p * 3).from_address(h1.ptr)
    ptrs2 = (ctypes.c_void_p * 3).from_address(h2.ptr)
    vals1 = [ctypes.c_int64.from_address(ptrs1[i]).value for i in range(3)]
    vals2 = [ctypes.c_int64.from_address(ptrs2[i]).value for i in range(3)]
    assert vals1 == [11, 22, 33]
    assert vals2 == [44, 55, 66]


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_launch_mixed_types_and_overflow_arg_count(init_cuda):
    """Mixed exact/non-primitive args use the inline buffers, and >512 args grow and reuse overflow buffers."""
    from contextlib import ExitStack

    dev = init_cuda
    arch = "".join(str(x) for x in dev.compute_capability)
    with ExitStack() as cleanup:
        stream = dev.create_stream()
        cleanup.callback(stream.close)
        mr = LegacyPinnedMemoryResource()
        cleanup.callback(stream.sync)

        # Part 1: interleaved Buffer, int, float, bool, numpy, ctypes, complex.
        code_mixed = r"""
        extern "C" __global__ void check_mixed(
            double *out, long long i_val, double f_val, bool b_val,
            float np_f32, unsigned int ct_u32, long long i_tail
        ) {
            out[0] = (double)i_val + f_val + (b_val ? 1.0 : 0.0) + (double)np_f32 + (double)ct_u32 + (double)i_tail;
        }
        """
        prog1 = Program(code_mixed, code_type="c++", options=ProgramOptions(arch=f"sm_{arch}"))
        cleanup.callback(prog1.close)
        ker1 = prog1.compile("cubin").get_kernel("check_mixed")
        out1 = mr.allocate(8)
        cleanup.callback(out1.close)
        view1 = np.from_dlpack(out1).view(np.float64)
        view1[0] = 0.0
        launch(
            stream,
            LaunchConfig(grid=1, block=1),
            ker1,
            out1,
            10,
            2.5,
            True,
            np.float32(3.25),
            ctypes.c_uint32(7),
            100,
        )
        stream.sync()
        assert view1[0] == pytest.approx(123.75)

        # Part 2: >512 arguments (grows and reuses thread-local overflow vectors).
        n_extra = 520
        params = ", ".join(f"int a{i}" for i in range(n_extra))
        sum_expr = " + ".join(f"a{i}" for i in range(n_extra))
        code_wide = f'extern "C" __global__ void sum_wide(int *out, {params}) {{ out[0] = {sum_expr}; }}\n'
        prog2 = Program(code_wide, code_type="c++", options=ProgramOptions(arch=f"sm_{arch}"))
        cleanup.callback(prog2.close)
        ker2 = prog2.compile("cubin").get_kernel("sum_wide")
        out2 = mr.allocate(4)
        cleanup.callback(out2.close)
        view2 = np.from_dlpack(out2).view(np.int32)
        for offset in (0, 3):
            view2[0] = 0
            args_wide = [np.int32(i + offset) for i in range(n_extra)]
            launch(stream, LaunchConfig(grid=1, block=1), ker2, out2, *args_wide)
            stream.sync()
            assert int(view2[0]) == sum(i + offset for i in range(n_extra))


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_launch_param_buffers_recover_after_errors_and_reentrancy(init_cuda):
    """Packing errors release the thread-local param buffers, and a reentrant launch does not clobber them."""
    from contextlib import ExitStack

    dev = init_cuda
    arch = "".join(str(x) for x in dev.compute_capability)
    code = r"""
    extern "C" __global__ void store_pair(long long *out, long long a, long long b) {
        out[0] = a;
        out[1] = b;
    }
    """
    with ExitStack() as cleanup:
        stream = dev.create_stream()
        cleanup.callback(stream.close)
        mr = LegacyPinnedMemoryResource()
        prog = Program(code, code_type="c++", options=ProgramOptions(arch=f"sm_{arch}"))
        cleanup.callback(prog.close)
        out_outer = mr.allocate(16)
        cleanup.callback(out_outer.close)
        out_inner = mr.allocate(16)
        cleanup.callback(out_inner.close)
        cleanup.callback(stream.sync)

        ker = prog.compile("cubin").get_kernel("store_pair")
        cfg = LaunchConfig(grid=1, block=1)

        # Errors during argument packing must release the thread-local buffer guard.
        with pytest.raises(OverflowError):
            launch(stream, cfg, ker, out_outer, 1 << 80, 1)
        with pytest.raises(TypeError, match="unsupported type"):
            launch(stream, cfg, ker, out_outer, "invalid", 1)

        closed_buf = mr.allocate(8)
        closed_buf.close()
        with pytest.raises(RuntimeError, match="Buffer has been closed"):
            launch(stream, cfg, ker, closed_buf, 1, 2)

        # Reentrant launch at slot 1 after slot 0 (out_outer) is already packed
        # into the thread-local buffers: inner launch must fall back to ParamHolder
        # without clobbering out_outer in slot 0.
        fired = []

        class _ReentrantInt64(ctypes.c_int64):
            @property
            def value(self):
                fired.append(True)
                launch(stream, cfg, ker, out_inner, 777, 888)
                return ctypes.c_int64.value.__get__(self)

        np.from_dlpack(out_outer).view(np.int64)[:] = 0
        np.from_dlpack(out_inner).view(np.int64)[:] = 0
        launch(stream, cfg, ker, out_outer, _ReentrantInt64(111), 222)
        stream.sync()
        got_inner = np.from_dlpack(out_inner).view(np.int64).tolist()
        got_outer = np.from_dlpack(out_outer).view(np.int64).tolist()
        assert fired == [True]
        assert got_inner == [777, 888]
        assert got_outer == [111, 222]


@pytest.mark.agent_authored(model="gemini-4-neon")
def test_launch_param_buffers_multithreaded_isolation(init_cuda):
    """Concurrent threads launching simultaneously use independent thread-local param buffers."""
    from contextlib import ExitStack

    from helpers.misc import run_in_threads

    dev = init_cuda
    arch = "".join(str(x) for x in dev.compute_capability)
    code = r"""
    extern "C" __global__ void write_tag(long long *out, long long a, long long b, double c) {
        out[0] = a;
        out[1] = b;
        out[2] = (long long)c;
    }
    """
    n_threads = 8
    with ExitStack() as cleanup:
        mr = LegacyPinnedMemoryResource()
        prog = Program(code, code_type="c++", options=ProgramOptions(arch=f"sm_{arch}"))
        cleanup.callback(prog.close)
        ker = prog.compile("cubin").get_kernel("write_tag")
        cfg = LaunchConfig(grid=1, block=1)

        streams = []
        buffers = []
        for _ in range(n_threads):
            s = dev.create_stream()
            cleanup.callback(s.close)
            b = mr.allocate(24)
            cleanup.callback(b.close)
            cleanup.callback(s.sync)
            streams.append(s)
            buffers.append(b)

        def worker(tid):
            dev.set_current()
            s = streams[tid]
            b = buffers[tid]
            view = np.from_dlpack(b).view(np.int64)
            for step in range(40):
                a = tid * 1000 + step
                b_val = tid * 2000 + step
                c_val = float(tid * 3000 + step)
                launch(s, cfg, ker, b, a, b_val, c_val)
                s.sync()
                assert (int(view[0]), int(view[1]), int(view[2])) == (a, b_val, int(c_val))

        run_in_threads([lambda t=t: worker(t) for t in range(n_threads)])
