# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import textwrap

import numpy as np
import pytest
from cuda_python_test_helpers.subprocess_runner import run_python_snippet
from helpers.contexts import assert_device_operations_use_bound_context, current_context_handle, use_context
from helpers.misc import run_in_threads

from cuda.core import (
    ContextOptions,
    DeviceResources,
    LaunchConfig,
    LegacyPinnedMemoryResource,
    Program,
    ProgramOptions,
    SMResource,
    SMResourceOptions,
    WorkqueueResource,
    WorkqueueResourceOptions,
    launch,
)
from cuda.core._utils.cuda_utils import CUDAError, driver, handle_return
from cuda.core._utils.version import BUILD_CUDA_MAJOR, driver_version
from cuda.core.graph import GraphDefinition
from cuda.core.typing import WorkqueueSharingScopeType
from cuda_python_test_helpers import IS_WINDOWS, under_compute_sanitizer

# ---------------------------------------------------------------------------
# Kernel source
# ---------------------------------------------------------------------------

_FILL_KERNEL = r"""
extern "C" __global__ void fill(int* out, int value, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        out[tid] = value;
    }
}
"""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
# Note that the following fixtures (except fill_kernel) require per-thread setup
# and are currently special cased to work with pytest-run-parallel in conftest.


# Resource queries (dev.resources.sm, dev.resources.workqueue) can fail in
# three orthogonal ways when the resource type isn't supported here:
#   * RuntimeError — cuda.core was built against CUDA bindings that don't
#                    expose the resource (e.g. WorkqueueResource on 12.x).
#   * ValueError   — the runtime driver version is too old to support the
#                    resource (green-context / workqueue support gates).
#   * CUDAError    — the driver rejected the specific device-level query.
# Skip on any of them.
_RESOURCE_UNAVAILABLE_ERRORS = (RuntimeError, ValueError, CUDAError)


@pytest.fixture
def sm_resource(init_cuda):
    """Query SM resources from the device, skip if unsupported."""
    try:
        return init_cuda.resources.sm
    except _RESOURCE_UNAVAILABLE_ERRORS as exc:
        pytest.skip(str(exc))


@pytest.fixture
def wq_resource(init_cuda):
    """Query workqueue resources from the device, skip if unsupported."""
    try:
        return init_cuda.resources.workqueue
    except _RESOURCE_UNAVAILABLE_ERRORS as exc:
        pytest.skip(str(exc))


@pytest.fixture
def green_ctx(init_cuda, sm_resource):
    """Create a single-group green context with proper teardown."""
    groups, _ = sm_resource.split(SMResourceOptions(count=None))
    try:
        ctx = init_cuda.create_context(ContextOptions(resources=[groups[0]]))
    except CUDAError as exc:
        pytest.skip(str(exc))
    yield ctx
    ctx.close()


@pytest.fixture
def fill_kernel(init_cuda):
    """Compile the fill kernel for the current device."""
    dev = init_cuda
    opts = ProgramOptions(std="c++17", arch=f"sm_{dev.arch}")
    prog = Program(_FILL_KERNEL, code_type="c++", options=opts)
    mod = prog.compile("cubin")
    return mod.get_kernel("fill")


def _is_invalid_resource_configuration(exc):
    return "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION" in str(exc)


def _iter_requested_sm_counts(sm, n_groups=1, *, descending=False):
    """Yield even per-group SM counts worth probing on this device."""
    start = max(2, sm.min_partition_size)
    if start % 2:
        start += 1
    stop = sm.sm_count // n_groups
    counts = range(start, stop + 1, 2)
    return reversed(counts) if descending else counts


def _try_sm_split(sm, *, count, backfill=False):
    try:
        return sm.split(SMResourceOptions(count=count, backfill=backfill))
    except CUDAError as exc:
        if _is_invalid_resource_configuration(exc):
            return None
        raise


def _find_supported_split(sm, *, n_groups=1, backfill=False, descending=False):
    """Return a supported explicit split request for this device, if any."""
    for count in _iter_requested_sm_counts(sm, n_groups=n_groups, descending=descending):
        request = count if n_groups == 1 else (count,) * n_groups
        split = _try_sm_split(sm, count=request, backfill=backfill)
        if split is not None:
            groups, rem = split
            return count, groups, rem
    return None


def _find_any_two_group_split(sm):
    split = _find_supported_split(sm, n_groups=2)
    if split is not None:
        return split
    return _find_supported_split(sm, n_groups=2, backfill=True)


def _find_backfill_only_two_group_split(sm):
    """Return a 2-group split size that needs backfill, if the device has one."""
    for count in _iter_requested_sm_counts(sm, n_groups=2, descending=True):
        request = (count, count)
        if _try_sm_split(sm, count=request) is not None:
            continue
        split = _try_sm_split(sm, count=request, backfill=True)
        if split is not None:
            groups, rem = split
            return count, groups, rem
    return None


@pytest.mark.agent_authored(model="gpt-5.6")
def test_memory_node_updates_preserve_green_context(
    init_cuda,
    green_ctx,
):
    if BUILD_CUDA_MAJOR < 13 or driver_version() < (13, 2, 0):
        pytest.skip("cuGraphNodeGetParams requires the CUDA 13 build and driver 13.2+")

    memory_resource = LegacyPinnedMemoryResource()
    src = memory_resource.allocate(4)
    dst = memory_resource.allocate(4)
    with use_context(init_cuda, green_ctx):
        graph_def = GraphDefinition()
        memset_node = graph_def.memset(dst, 0, 4)
        memcpy_node = graph_def.memcpy(dst, src, 4)
        original_memset = handle_return(driver.cuGraphNodeGetParams(memset_node.handle))
        original_memcpy = handle_return(driver.cuGraphNodeGetParams(memcpy_node.handle))

    memset_node.update(value=1)
    memcpy_node.update(size=2)
    updated_memset = handle_return(driver.cuGraphNodeGetParams(memset_node.handle))
    updated_memcpy = handle_return(driver.cuGraphNodeGetParams(memcpy_node.handle))

    assert int(updated_memset.memset.ctx) == int(original_memset.memset.ctx)
    assert int(updated_memcpy.memcpy.copyCtx) == int(original_memcpy.memcpy.copyCtx)

    memset_node.destroy()
    memcpy_node.destroy()
    src.close()
    dst.close()
    # Drop the pinned MR so it frees by refcount now rather than lingering
    # for gc (see "Release resources at test boundaries" in tests/AGENTS.md).
    del memory_resource


# ---------------------------------------------------------------------------
# Construction / type tests
# ---------------------------------------------------------------------------


def test_not_user_constructible():
    with pytest.raises(RuntimeError):
        DeviceResources()
    with pytest.raises(RuntimeError):
        SMResource()
    with pytest.raises(RuntimeError):
        WorkqueueResource()


def test_create_context_requires_resources(init_cuda):
    with pytest.raises(ValueError, match="resources must be provided"):
        init_cuda.create_context()
    with pytest.raises(ValueError, match="resources must be provided"):
        init_cuda.create_context(ContextOptions(resources=None))
    with pytest.raises(TypeError):
        init_cuda.create_context(object())


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_create_context_rejects_empty_resources(init_cuda):
    """An empty resource list cannot create a green context."""
    original_context = current_context_handle()
    with pytest.raises(ValueError):
        init_cuda.create_context(ContextOptions(resources=[]))
    assert current_context_handle() == original_context


@pytest.mark.agent_authored(model="gpt-6-sol")
def test_create_context_rejects_unsupported_resource(init_cuda):
    """A resource of an unsupported type leaves the current context unchanged."""
    original_context = current_context_handle()
    with pytest.raises(TypeError):
        init_cuda.create_context(ContextOptions(resources=[object()]))
    assert current_context_handle() == original_context


@pytest.mark.skipif(not IS_WINDOWS, reason="the primary-context probe is Windows-only")
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_create_context_preserves_blocking_stream_capture(sm_resource):
    code = textwrap.dedent(
        """
        from cuda.core import ContextOptions, Device, SMResourceOptions
        from cuda.core._utils.cuda_utils import driver, handle_return

        dev = Device(0)
        dev.set_current()
        groups, _ = dev.resources.sm.split(SMResourceOptions(count=None))
        options = ContextOptions(resources=[groups[0]])
        stream = handle_return(driver.cuStreamCreate(driver.CUstream_flags.CU_STREAM_DEFAULT))
        try:
            handle_return(driver.cuStreamBeginCapture(stream, driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_GLOBAL))
            try:
                dev.create_context(options).close()
            finally:
                status, graph = driver.cuStreamEndCapture(stream)
                if graph is not None:
                    handle_return(driver.cuGraphDestroy(graph))
            handle_return((status,))
        finally:
            handle_return(driver.cuStreamDestroy(stream))
        """
    )
    # Make the test exercise the legacy default-stream behavior regardless of
    # how the parent test process configured cuda-bindings.
    run_python_snippet(code, timeout=120, unset_env=("CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM",))


@pytest.mark.skipif(not IS_WINDOWS, reason="the primary-context probe is Windows-only")
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_create_context_does_not_keep_primary_context_active(sm_resource):
    code = textwrap.dedent(
        """
        from contextlib import closing

        from cuda.core import ContextOptions, Device, SMResourceOptions
        from cuda.core._utils.cuda_utils import driver, handle_return

        dev = Device(0)
        groups, _ = dev.resources.sm.split(SMResourceOptions(count=None))
        options = ContextOptions(resources=[groups[0]])
        assert not handle_return(driver.cuDevicePrimaryCtxGetState(0))[1]
        with closing(dev.create_context(options)):
            # The first green context activates the primary context, so the
            # second creation probes it even though nothing is current.
            assert handle_return(driver.cuDevicePrimaryCtxGetState(0))[1]
            dev.create_context(options).close()
            assert not int(handle_return(driver.cuCtxGetCurrent()))
        assert not handle_return(driver.cuDevicePrimaryCtxGetState(0))[1]
        """
    )
    run_python_snippet(code, timeout=120)


@pytest.mark.skipif(not IS_WINDOWS, reason="the primary-context probe is Windows-only")
@pytest.mark.skipif(under_compute_sanitizer(), reason="the child deliberately faults the device")
@pytest.mark.parametrize("keep_primary_current", [True, False], ids=["primary-current", "no-current"])
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_create_context_after_sticky_error_raises(sm_resource, keep_primary_current):
    """create_context() raises the sticky error of a poisoned primary context instead of crashing (#3888)."""
    code = textwrap.dedent(
        f"""
        from cuda.core import ContextOptions, Device, LaunchConfig, Program, ProgramOptions, SMResourceOptions, launch
        from cuda.core._utils.cuda_utils import CUDAError, driver, handle_return

        dev = Device(0)
        dev.set_current()
        groups, _ = dev.resources.sm.split(SMResourceOptions(count=None))
        prog = Program(
            'extern "C" __global__ void boom() {{ *(volatile int*)0x1234 = 1; }}',
            code_type="c++",
            options=ProgramOptions(arch=f"sm_{{dev.arch}}"),
        )
        kernel = prog.compile("cubin").get_kernel("boom")
        launch(dev.default_stream, LaunchConfig(grid=1, block=1), kernel)
        try:
            dev.sync()
        except CUDAError as exc:
            assert "CUDA_ERROR_ILLEGAL_ADDRESS" in str(exc), exc
        else:
            raise AssertionError("the faulting kernel did not poison the context")

        if not {keep_primary_current!r}:
            # The child exits after the check; do not restore the poisoned context.
            handle_return(driver.cuCtxPopCurrent())
            assert not int(handle_return(driver.cuCtxGetCurrent()))

        try:
            dev.create_context(ContextOptions(resources=[groups[0]]))
        except CUDAError as exc:
            assert "CUDA_ERROR_ILLEGAL_ADDRESS" in str(exc), exc
        else:
            raise AssertionError("create_context() succeeded on a poisoned device")
        if not {keep_primary_current!r}:
            assert not int(handle_return(driver.cuCtxGetCurrent()))
        """
    )
    run_python_snippet(code, timeout=120)


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_context_handle_alias_and_closed_queries(init_cuda, sm_resource):
    """``Context._handle`` mirrors ``.handle``; after a (non-current) green
    context is closed its handle-backed queries degrade gracefully: ``handle`` is
    ``None``, ``is_green`` is ``False``, and ``resources`` raises."""
    groups, _ = sm_resource.split(SMResourceOptions(count=None))
    ctx = init_cuda.create_context(ContextOptions(resources=[groups[0]]))
    # `_handle` is a thin alias of the public `handle` property.
    assert ctx._handle == ctx.handle
    assert ctx.handle is not None

    ctx.close()
    assert ctx.handle is None
    assert ctx.is_green is False
    with pytest.raises(RuntimeError, match="Context has been closed"):
        _ = ctx.resources


@pytest.mark.agent_authored(model="gpt-5.6")
def test_set_current_rejects_closed_context(init_cuda, sm_resource):
    groups, _ = sm_resource.split(SMResourceOptions(count=None))
    ctx = init_cuda.create_context(ContextOptions(resources=[groups[0]]))
    ctx.close()

    assert ctx.is_closed
    assert bool(ctx) is True  # Preserve backward-compatible truthiness after close.
    with pytest.raises(RuntimeError, match="Context has been closed"):
        init_cuda.set_current(ctx)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_close_on_other_thread_keeps_current_green_context_alive(init_cuda, sm_resource):
    """close() on another thread does not destroy a green context that is still current here (#3534)."""
    dev = init_cuda
    primary = dev.context
    groups, _ = sm_resource.split(SMResourceOptions(count=None))
    ctx = dev.create_context(ContextOptions(resources=[groups[0]]))
    dev.set_current(ctx)
    try:
        run_in_threads([ctx.close], timeout=60)
        assert ctx.is_closed
        # The context is still alive and current on this thread.
        assert dev.context.is_green
        dev.create_stream().sync()
    finally:
        previous = dev.set_current(primary)
    assert previous.is_green
    assert not previous.is_closed


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_create_context_at_reused_address_is_green(init_cuda, sm_resource):
    """create_context() returns a live green context when the driver reuses the
    address of a destroyed context that cuda.core saw only as a plain Context (#3533)."""
    dev = init_cuda
    primary = dev.context
    groups, _ = sm_resource.split(SMResourceOptions(count=None))
    opts = ContextOptions(resources=[groups[0]])
    res = handle_return(driver.cuDeviceGetDevResource(dev.device_id, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
    desc = handle_return(driver.cuDevResourceGenerateDesc([res], 1))
    flags = driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM

    # The plain Context must belong to a context that cuda.core did not
    # create and that is then destroyed. Retry until the driver reuses its
    # CUcontext address for the next green context.
    for _ in range(20):
        foreign = handle_return(driver.cuGreenCtxCreate(desc, dev.device_id, flags))
        try:
            handle_return(driver.cuCtxSetCurrent(handle_return(driver.cuCtxFromGreenCtx(foreign))))
            # cuda.core did not create this context, so set_current() returns
            # a plain, non-owning Context for it.
            stale = dev.set_current(primary)
        finally:
            handle_return(driver.cuGreenCtxDestroy(foreign))
        assert not stale.is_green
        green = dev.create_context(opts)
        if int(green.handle) == int(stale.handle):
            break
        green.close()
    else:
        pytest.skip("driver did not reuse the destroyed context's CUcontext address")

    # Do not compare green with stale: Context equality compares raw CUcontext
    # values, so they are equal with or without the fix.
    try:
        assert green.is_green
        stream = green.create_stream()
        stream.sync()
        stream.close()
    finally:
        green.close()


# ---------------------------------------------------------------------------
# SM resource query
# ---------------------------------------------------------------------------


class TestSMResourceQuery:
    def test_properties(self, sm_resource):
        assert sm_resource.handle != 0
        assert sm_resource.sm_count > 0
        assert sm_resource.min_partition_size > 0
        assert sm_resource.coscheduled_alignment > 0
        assert isinstance(sm_resource.flags, int)

    def test_no_memory_node_id_in_v1(self, sm_resource):
        """memory_node_id is deferred to v1.1 (CUDA 13.4)."""
        assert not hasattr(sm_resource, "memory_node_id")

    def test_arch_constraints_pre_hopper(self, init_cuda, sm_resource):
        if init_cuda.compute_capability >= (9, 0):
            pytest.skip("Test is for pre-Hopper architectures")
        assert sm_resource.min_partition_size >= 2
        assert sm_resource.coscheduled_alignment >= 2

    def test_arch_constraints_hopper_plus(self, init_cuda, sm_resource):
        if init_cuda.compute_capability < (9, 0):
            pytest.skip("Test is for Hopper+ architectures")
        assert sm_resource.min_partition_size >= 2
        assert sm_resource.coscheduled_alignment >= 2
        assert sm_resource.min_partition_size % 2 == 0
        assert sm_resource.coscheduled_alignment % 2 == 0


# ---------------------------------------------------------------------------
# Workqueue resource
# ---------------------------------------------------------------------------


class TestWorkqueueResource:
    def test_query(self, init_cuda, wq_resource):
        assert wq_resource.handle != 0
        assert isinstance(wq_resource.sharing_scope, WorkqueueSharingScopeType)
        assert wq_resource.concurrency_limit >= 1
        assert wq_resource.device.device_id == init_cuda.device_id

    def test_configure_none_is_noop(self, wq_resource):
        assert wq_resource.configure(WorkqueueResourceOptions(sharing_scope=None)) is None

    def test_configure_valid_scope(self, wq_resource):
        wq_resource.configure(WorkqueueResourceOptions(sharing_scope="green_ctx_balanced"))

    @pytest.mark.parametrize("scope", list(WorkqueueSharingScopeType))
    def test_configure_scope_with_enum(self, wq_resource, scope):
        wq_resource.configure(WorkqueueResourceOptions(sharing_scope=scope))
        assert wq_resource.sharing_scope is scope

    def test_device_id_matches_source_multi_gpu(self):
        from cuda.core import Device

        devices = Device.get_all_devices()
        if len(devices) < 2:
            pytest.skip("requires 2+ GPUs")
        dev0, dev1 = devices[:2]
        try:
            wq0 = dev0.resources.workqueue
            wq1 = dev1.resources.workqueue
        except _RESOURCE_UNAVAILABLE_ERRORS as exc:
            pytest.skip(str(exc))
        assert wq0.device.device_id == 0
        assert wq1.device.device_id == 1

    def test_invalid_scope_raises_at_construction(self):
        with pytest.raises(ValueError, match="'bogus' is not a valid WorkqueueSharingScopeType. Must be "):
            WorkqueueResourceOptions(sharing_scope="bogus")

    def test_configure_concurrency_limit(self, wq_resource):
        wq_resource.configure(WorkqueueResourceOptions(concurrency_limit=4))
        assert wq_resource.concurrency_limit == 4

    def test_configure_concurrency_and_scope(self, wq_resource):
        wq_resource.configure(
            WorkqueueResourceOptions(
                sharing_scope="green_ctx_balanced",
                concurrency_limit=2,
            )
        )

    def test_concurrency_limit_zero_raises_at_construction(self):
        with pytest.raises(ValueError, match="concurrency_limit must be >= 1"):
            WorkqueueResourceOptions(concurrency_limit=0)

    def test_concurrency_limit_negative_raises_at_construction(self):
        with pytest.raises(ValueError, match="concurrency_limit must be >= 1"):
            WorkqueueResourceOptions(concurrency_limit=-3)


# ---------------------------------------------------------------------------
# SM resource split — validation
# ---------------------------------------------------------------------------


class TestSMResourceSplitValidation:
    def test_scalar_count_with_sequence_field_raises(self, sm_resource):
        count = sm_resource.min_partition_size
        with pytest.raises(ValueError, match="count is scalar"):
            sm_resource.split(
                SMResourceOptions(
                    count=count,
                    coscheduled_sm_count=(count, count),
                )
            )

    def test_sequence_length_mismatch_raises(self, sm_resource):
        count = sm_resource.min_partition_size
        with pytest.raises(ValueError, match="expected 2"):
            sm_resource.split(
                SMResourceOptions(
                    count=(count, count),
                    coscheduled_sm_count=(count, count, count),
                )
            )

    def test_negative_count_raises(self, sm_resource):
        with pytest.raises(ValueError, match="count must be non-negative"):
            sm_resource.split(SMResourceOptions(count=-1))

    @pytest.mark.agent_authored(model="claude-opus-4.8")
    def test_empty_count_sequence_raises(self, sm_resource):
        """An empty ``count`` sequence has no groups to split into."""
        with pytest.raises(ValueError, match="count sequence must not be empty"):
            sm_resource.split(SMResourceOptions(count=[]))

    @pytest.mark.agent_authored(model="claude-opus-4.8")
    @pytest.mark.parametrize("bad_count", [3.5, object()])
    def test_count_wrong_type_raises(self, sm_resource, bad_count):
        """``count`` that is neither int, Sequence, nor None is rejected before
        any driver call."""
        with pytest.raises(TypeError, match="count must be int, Sequence, or None"):
            sm_resource.split(SMResourceOptions(count=bad_count))

    @pytest.mark.agent_authored(model="gpt-6-sol")
    @pytest.mark.skipif(BUILD_CUDA_MAJOR != 12, reason="requires the CUDA 12 SplitByCount path")
    @pytest.mark.parametrize(
        ("field", "message"),
        [
            pytest.param("count", "only supports homogeneous count values", id="heterogeneous-counts"),
            pytest.param(
                "coscheduled_sm_count",
                r"SMResourceOptions\.coscheduled_sm_count requires the CUDA 13\.1",
                id="coscheduled-count",
            ),
            pytest.param(
                "preferred_coscheduled_sm_count",
                r"SMResourceOptions\.preferred_coscheduled_sm_count requires the CUDA 13\.1",
                id="preferred-coscheduled-count",
            ),
        ],
    )
    def test_by_count_rejects_structured_options_without_consuming_resources(self, sm_resource, field, message):
        """Rejected structured-split options leave a CUDA 12 SM resource usable."""
        count = sm_resource.min_partition_size
        original_count = sm_resource.sm_count
        options = {"count": (count, 2 * count)} if field == "count" else {field: count}
        with pytest.raises(RuntimeError, match=message):
            sm_resource.split(SMResourceOptions(**options))

        assert sm_resource.sm_count == original_count
        groups, remainder = sm_resource.split(SMResourceOptions(count=None))
        assert len(groups) == 1
        assert groups[0].sm_count >= count
        assert groups[0].sm_count + remainder.sm_count <= original_count

    def test_dry_run_cannot_create_context(self, init_cuda, sm_resource):
        groups, _ = sm_resource.split(SMResourceOptions(count=None), dry_run=True)
        assert len(groups) == 1
        with pytest.raises(ValueError, match="dry-run SMResource"):
            init_cuda.create_context(ContextOptions(resources=[groups[0]]))


# ---------------------------------------------------------------------------
# SM resource split — functional
# ---------------------------------------------------------------------------


class TestSMResourceSplit:
    def test_single_group_counts(self, sm_resource):
        """Single-group split: group gets at least a supported requested size."""
        split = _find_supported_split(sm_resource)
        if split is None:
            pytest.skip("Device does not expose a valid explicit single-group split")
        requested, groups, rem = split

        assert len(groups) == 1
        assert groups[0].sm_count >= requested
        assert groups[0].sm_count + rem.sm_count <= sm_resource.sm_count

    def test_discovery_mode(self, sm_resource):
        """count=None auto-detects a valid SM count."""
        groups, _ = sm_resource.split(SMResourceOptions(count=None))

        assert len(groups) == 1
        assert groups[0].sm_count >= sm_resource.min_partition_size

    @pytest.mark.agent_authored(model="gpt-5.6-sol")
    def test_by_count_discovery_respects_alignment(self, sm_resource):
        """CUDA 12 SplitByCount discovery returns an aligned SM count."""
        if BUILD_CUDA_MAJOR != 12:
            pytest.skip("test covers the CUDA 12 SplitByCount path")

        groups, _ = sm_resource.split(SMResourceOptions(count=None))

        assert groups[0].sm_count % sm_resource.coscheduled_alignment == 0

    def test_discovery_respects_explicit_coscheduled_sm_count(self, sm_resource):
        """Constrain discovery explicitly because unconstrained discovery may use all SMs."""
        if driver_version() < (13, 1, 0):
            pytest.skip("explicit co-scheduled SM discovery requires CUDA 13.1+")

        alignment = sm_resource.coscheduled_alignment
        try:
            groups, _ = sm_resource.split(
                SMResourceOptions(
                    count=None,
                    coscheduled_sm_count=alignment,
                )
            )
        except RuntimeError as exc:
            pytest.skip(str(exc))
        except CUDAError as exc:
            if _is_invalid_resource_configuration(exc):
                pytest.skip(str(exc))
            raise

        assert groups[0].sm_count % alignment == 0

    @pytest.mark.agent_authored(model="gpt-6-sol")
    def test_discovery_accepts_preferred_coscheduled_sm_count(self, init_cuda):
        """Discovery with a preferred co-scheduling hint matches native-driver metadata."""
        if BUILD_CUDA_MAJOR < 13 or driver_version() < (13, 1, 0):
            pytest.skip("preferred co-scheduled SM split requires CUDA 13.1+")
        if init_cuda.compute_capability < (10, 0):
            pytest.skip("distinct preferred co-scheduling requires Blackwell+")

        sm_resource = init_cuda.resources.sm
        alignment = sm_resource.coscheduled_alignment
        preferred = 2 * alignment
        if preferred > min(32, sm_resource.sm_count):
            pytest.skip("device cannot support a distinct preferred count")

        # Probe the same request independently. Once the native API accepts it,
        # any cuda.core failure must propagate instead of becoming a skip.
        native_input = driver.CUdevResource(_ptr=sm_resource.handle)
        params = driver.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
        params.smCount = 0
        params.coscheduledSmCount = alignment
        params.preferredCoscheduledSmCount = preferred
        status, expected_groups, expected_remaining = driver.cuDevSmResourceSplit(1, native_input, 0, [params])
        if status == driver.CUresult.CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION:
            pytest.skip("native driver cannot satisfy the preferred co-scheduling request")
        handle_return((status,))

        groups, remaining = sm_resource.split(
            SMResourceOptions(
                count=None,
                coscheduled_sm_count=alignment,
                preferred_coscheduled_sm_count=preferred,
            )
        )
        assert len(groups) == len(expected_groups) == 1
        assert groups[0].sm_count == expected_groups[0].sm.smCount
        if expected_groups[0].sm.smCoscheduledAlignment:
            assert groups[0].coscheduled_alignment == expected_groups[0].sm.smCoscheduledAlignment
        assert groups[0].sm_count % groups[0].coscheduled_alignment == 0
        if expected_remaining.type == driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM:
            assert remaining.sm_count == expected_remaining.sm.smCount

    def test_two_groups(self, sm_resource):
        """Two-group split succeeds for a supported explicit request."""
        split = _find_supported_split(sm_resource, n_groups=2)
        if split is None:
            pytest.skip("Device does not expose a valid 2-group split without backfill")
        count, groups, rem = split

        assert len(groups) == 2
        assert groups[0].sm_count >= count
        assert groups[1].sm_count >= count
        total = groups[0].sm_count + groups[1].sm_count + rem.sm_count
        assert total <= sm_resource.sm_count

    def test_two_groups_backfill(self, sm_resource):
        """Backfill unlocks a 2-group split size that default placement rejects."""
        split = _find_backfill_only_two_group_split(sm_resource)
        if split is None:
            pytest.skip("Device does not expose a backfill-only 2-group split")
        requested, groups, rem = split

        assert len(groups) == 2
        assert groups[0].sm_count >= requested
        assert groups[1].sm_count >= requested
        assert groups[0].sm_count + groups[1].sm_count + rem.sm_count <= sm_resource.sm_count

    def test_dry_run_matches_real(self, sm_resource):
        """Dry-run reports the same SM counts as a real split."""
        opts = SMResourceOptions(count=None)

        dry_groups, _ = sm_resource.split(opts, dry_run=True)
        real_groups, _ = sm_resource.split(opts, dry_run=False)

        assert len(dry_groups) == len(real_groups)
        for dg, rg in zip(dry_groups, real_groups):
            assert dg.sm_count == rg.sm_count


# ---------------------------------------------------------------------------
# Green context lifecycle
# ---------------------------------------------------------------------------


class TestGreenContextLifecycle:
    def test_is_green(self, green_ctx):
        assert green_ctx.is_green
        assert green_ctx.handle is not None

    def test_create_stream_on_primary_raises(self, init_cuda):
        """create_stream is only for green contexts."""
        # The init_cuda fixture sets the primary context
        # Get the primary context via device internals
        ctx = init_cuda._context
        with pytest.raises(RuntimeError, match="only supported on green contexts"):
            ctx.create_stream()

    def test_create_stream_blocking_raises(self, green_ctx):
        """Green context streams must be non-blocking."""
        from cuda.core import StreamOptions

        with pytest.raises(ValueError, match="must be non-blocking"):
            green_ctx.create_stream(StreamOptions(nonblocking=False))

    def test_create_stream_explicit(self, green_ctx):
        """Create a stream directly from the green context (no set_current)."""
        stream = green_ctx.create_stream()
        assert stream is not None
        assert stream.context.is_green
        assert stream.context == green_ctx

    def test_stream_and_event_track_green_context(self, green_ctx):
        stream = green_ctx.create_stream()
        event = stream.record()
        assert stream.context.is_green
        assert stream.context == green_ctx
        assert event.context.is_green
        assert event.context == green_ctx
        stream.sync()
        event.sync()

    @pytest.mark.agent_authored(model="gpt-5.6")
    def test_device_receiver_targets_stored_green_context(self, init_cuda, green_ctx):
        primary_ctx = init_cuda.context

        with use_context(init_cuda, green_ctx):
            handle_return(driver.cuCtxSetCurrent(primary_ctx.handle))
            assert_device_operations_use_bound_context(init_cuda)

    @pytest.mark.agent_authored(model="gpt-5.6")
    def test_texture_rejects_resource_from_other_context(self, init_cuda, green_ctx):
        from cuda.core.texture import (
            OpaqueArrayOptions,
            ResourceDescriptor,
        )
        from cuda.core.typing import ArrayFormatType

        with (
            init_cuda.create_opaque_array(
                OpaqueArrayOptions(
                    shape=(8, 8),
                    format=ArrayFormatType.UINT8,
                    num_channels=4,
                )
            ) as array,
            use_context(init_cuda, green_ctx),
            pytest.raises(ValueError, match="resource is not compatible with this Device object"),
        ):
            init_cuda.create_texture_object(resource=ResourceDescriptor.from_opaque_array(array))

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_close_while_current_keeps_context_alive(self, init_cuda, green_ctx):
        """close() on the thread where set_current made the context current keeps it usable there."""
        dev = init_cuda
        with use_context(dev, green_ctx):
            green_ctx.close()
            assert green_ctx.is_closed
            assert dev.context.is_green
            dev.create_stream().sync()

    def test_set_current_swap_regression(self, init_cuda, green_ctx):
        """set_current still works (backward compat) and round-trips the context."""
        dev = init_cuda
        with use_context(dev, green_ctx):
            pass  # just verify push/pop works
        # Swap again and check the context round-trips
        prev = dev.set_current(green_ctx)
        try:
            assert prev is not None
        finally:
            restored = dev.set_current(prev)
        assert restored == green_ctx
        assert restored.is_green


# ---------------------------------------------------------------------------
# Context.resources
# ---------------------------------------------------------------------------


class TestContextResources:
    def test_green_ctx_sm_resources(self, green_ctx, sm_resource):
        """Green context's SM resources should be a subset of device SMs."""
        ctx_sm = green_ctx.resources.sm
        assert ctx_sm.sm_count > 0
        assert ctx_sm.sm_count <= sm_resource.sm_count

    def test_green_ctx_resources_reflect_partition(self, init_cuda, sm_resource):
        """Two green contexts should have disjoint SM partitions."""
        split = _find_any_two_group_split(sm_resource)
        if split is None:
            pytest.skip("Device does not expose a valid 2-group split")
        _, groups, _ = split

        ctx_a = ctx_b = None
        try:
            ctx_a = init_cuda.create_context(ContextOptions(resources=[groups[0]]))
            ctx_b = init_cuda.create_context(ContextOptions(resources=[groups[1]]))

            sm_a = ctx_a.resources.sm.sm_count
            sm_b = ctx_b.resources.sm.sm_count
            assert sm_a > 0
            assert sm_b > 0
            assert sm_a + sm_b <= sm_resource.sm_count
        finally:
            if ctx_b is not None:
                ctx_b.close()
            if ctx_a is not None:
                ctx_a.close()

    def test_stream_resources_match_context(self, green_ctx, sm_resource):
        """stream.resources should return the same as ctx.resources."""
        stream = green_ctx.create_stream()

        stream_sm = stream.resources.sm
        ctx_sm = green_ctx.resources.sm
        assert stream_sm.sm_count == ctx_sm.sm_count
        assert stream_sm.sm_count > 0
        assert stream_sm.sm_count <= sm_resource.sm_count

        try:
            stream_wq = stream.resources.workqueue
            ctx_wq = green_ctx.resources.workqueue
            assert stream_wq.handle != 0
            assert ctx_wq.handle != 0
        except (RuntimeError, ValueError, CUDAError):
            pass  # workqueue not available on this driver/build

    @pytest.mark.agent_authored(model="claude-opus-4.8")
    def test_primary_context_stream_sm_resources(self, init_cuda, sm_resource):
        """A stream on the *primary* (non-green) context queries SM resources via
        the plain ``cuCtxGetDevResource`` path (distinct from the green-context
        path exercised elsewhere): the stream carries a context handle but it is
        not a green context, so the whole device is reported."""
        stream = init_cuda.create_stream()
        try:
            stream_sm = stream.resources.sm
            assert stream_sm.sm_count == sm_resource.sm_count
        finally:
            stream.close()

    @pytest.mark.agent_authored(model="gpt-6-sol")
    def test_primary_context_stream_workqueue_resources(self, init_cuda, wq_resource):
        """A primary-context stream reports the full device workqueue resources."""
        stream = init_cuda.create_stream()
        try:
            stream_wq = stream.resources.workqueue
            assert stream_wq.handle != 0
            assert stream_wq.sharing_scope is wq_resource.sharing_scope
            assert stream_wq.concurrency_limit == wq_resource.concurrency_limit
            assert stream_wq.device.device_id == init_cuda.device_id
        finally:
            stream.close()


# ---------------------------------------------------------------------------
# Kernel launch in green context (explicit model)
# ---------------------------------------------------------------------------


def _launch_fill_and_verify(dev, stream, kernel, n, value):
    """Launch the fill kernel and verify results on host."""
    dev_buf = dev.allocate(n * np.dtype(np.int32).itemsize, stream=stream)
    host_mr = LegacyPinnedMemoryResource()
    host_buf = host_mr.allocate(n * np.dtype(np.int32).itemsize)
    host_arr = None
    try:
        config = LaunchConfig(grid=(n + 31) // 32, block=32)
        launch(stream, config, kernel, dev_buf, np.int32(value), np.int32(n))

        host_arr = np.from_dlpack(host_buf).view(np.int32)
        host_arr[:] = 0

        dev_buf.copy_to(host_buf, stream=stream)
        stream.sync()

        np.testing.assert_array_equal(host_arr, np.full(n, value, dtype=np.int32))
    finally:
        # Release the DLPack view and close both buffers so the pinned MR
        # frees by refcount at return instead of lingering in a cycle for gc
        # (see "Release resources at test boundaries" in tests/AGENTS.md).
        del host_arr
        host_buf.close(stream)
        dev_buf.close(stream)
        del host_mr


class TestGreenContextKernelLaunch:
    def test_launch_and_verify(self, init_cuda, green_ctx, fill_kernel):
        """Launch kernel via ctx.create_stream (explicit model, no set_current)."""
        stream = green_ctx.create_stream()
        _launch_fill_and_verify(init_cuda, stream, fill_kernel, n=64, value=42)

    def test_two_green_contexts_independent(self, init_cuda, sm_resource, fill_kernel):
        """Two SM groups -> two green contexts -> two independent kernels."""
        dev = init_cuda
        split = _find_any_two_group_split(sm_resource)
        if split is None:
            pytest.skip("Device does not expose a valid 2-group split")
        _, groups, _ = split
        assert len(groups) == 2

        ctx_a = ctx_b = None
        try:
            ctx_a = dev.create_context(ContextOptions(resources=[groups[0]]))
            ctx_b = dev.create_context(ContextOptions(resources=[groups[1]]))

            for ctx, value in [(ctx_a, 10), (ctx_b, 20)]:
                stream = ctx.create_stream()
                _launch_fill_and_verify(dev, stream, fill_kernel, n=64, value=value)
        finally:
            if ctx_b is not None:
                ctx_b.close()
            if ctx_a is not None:
                ctx_a.close()

    def test_with_workqueue_resource(self, init_cuda, sm_resource, wq_resource, fill_kernel):
        """Green context with SM + configured workqueue can launch a kernel."""
        dev = init_cuda
        groups, _ = sm_resource.split(SMResourceOptions(count=None))
        wq_resource.configure(
            WorkqueueResourceOptions(
                sharing_scope="green_ctx_balanced",
                concurrency_limit=4,
            )
        )

        try:
            ctx = dev.create_context(ContextOptions(resources=[groups[0], wq_resource]))
        except CUDAError as exc:
            pytest.skip(str(exc))

        assert ctx.is_green

        try:
            stream = ctx.create_stream()
            _launch_fill_and_verify(dev, stream, fill_kernel, n=32, value=99)
        finally:
            ctx.close()
