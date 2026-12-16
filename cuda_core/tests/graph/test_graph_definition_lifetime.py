# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for GraphDefinition resource lifetime management and RAII correctness."""

import ctypes
import gc
import textwrap
import threading
import time
import weakref
from contextlib import closing

import pytest
from cuda_python_test_helpers.subprocess_runner import run_python_snippet
from helpers.graph_kernels import compile_common_kernels
from helpers.latch import HostCallbackLatch, released_on_exit
from helpers.memory import VMM_HANDLE_TYPE, skip_if_managed_mempool_unsupported, skip_if_mempool_unsupported
from helpers.misc import try_create_condition

from cuda_python_test_helpers import under_compute_sanitizer

# Resource finalization triggered by graph destruction is not synchronous. A
# CUDA user-object callback transfers each node attachment bundle to a
# pending-call cleanup queue, which releases each owner from Python's main
# thread. Release is deterministic at the reference-count level, so the
# predicate normally flips within milliseconds; this budget only bounds a
# slow/loaded runner. It stays a hard failure rather than a warning so a real
# leak still fails the suite.
# Compute-sanitizer slows everything down, hence the larger ceiling there.
_FINALIZE_TIMEOUT = 30.0 if under_compute_sanitizer() else 5.0


class _Sentinel:
    """Weak-referenceable stand-in for a graph-node attachment owner.

    Bare ``object()`` instances do not support weak references, so tests that
    observe owner release through a :class:`weakref.ref` use this trivial
    subclass instead.
    """


class _ThreadRecordingCallback:
    def __init__(self, finalized_threads):
        self.finalized_threads = finalized_threads

    def __call__(self):
        pass

    def __del__(self):
        self.finalized_threads.append(threading.get_ident())


def _wait_until(predicate, timeout=None, interval=0.02):
    """Poll ``predicate()`` until true, or raise AssertionError on timeout.

    Each iteration drives ``gc.collect()`` and reaches bytecode boundaries so
    pending cleanup can run. Used for resource cleanup that lags graph
    destruction; see ``_FINALIZE_TIMEOUT``.
    """
    if timeout is None:
        timeout = _FINALIZE_TIMEOUT
    deadline = time.monotonic() + timeout
    while True:
        gc.collect()
        if predicate():
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0)  # yield the GIL to the driver's finalizer thread
        time.sleep(interval)
    # Final attempt after one more yield and collection.
    time.sleep(0)
    gc.collect()
    if predicate():
        return
    raise AssertionError(f"condition not satisfied within {timeout}s")


from cuda.core import (
    Device,
    DeviceMemoryResource,
    EventOptions,
    Kernel,
    LaunchConfig,
    LegacyPinnedMemoryResource,
    VirtualMemoryResource,
    VirtualMemoryResourceOptions,
)
from cuda.core._utils.cuda_utils import CUDAError
from cuda.core._utils.version import BUILD_CUDA_MAJOR, driver_version
from cuda.core.graph import (
    AllocNode,
    ChildGraphNode,
    ConditionalNode,
    EventRecordNode,
    EventWaitNode,
    FreeNode,
    GraphDefinition,
    HostCallbackNode,
    KernelNode,
    MemcpyNode,
)
from cuda.core.typing import GraphMemoryType


def _device_memory_resource(dev):
    skip_if_mempool_unsupported()
    return DeviceMemoryResource(dev)


def _virtual_memory_resource(dev):
    if not dev.properties.virtual_memory_management_supported:
        pytest.skip("Device does not support virtual memory management")
    return VirtualMemoryResource(dev, config=VirtualMemoryResourceOptions(handle_type=VMM_HANDLE_TYPE))


# Memory resources whose buffers a graph node can retain through its
# attachment. Each factory skips when the device lacks the feature.
_MEMORY_RESOURCES = [
    pytest.param(_device_memory_resource, id="device_mr"),
    pytest.param(_virtual_memory_resource, id="vmm"),
]


# =============================================================================
# Conditional body graph lifetime
# =============================================================================


def _make_if(g, cond):
    node = g.if_then(cond)
    return [node.then]


def _make_if_else(g, cond):
    node = g.if_else(cond)
    return [node.then, node.else_]


def _make_while(g, cond):
    node = g.while_loop(cond)
    return [node.body]


def _make_switch(g, cond):
    node = g.switch(cond, 4)
    return list(node.branches)


_COND_BUILDERS = [
    pytest.param(_make_if, 1, id="if"),
    pytest.param(_make_if_else, 2, id="if_else"),
    pytest.param(_make_while, 1, id="while"),
    pytest.param(_make_switch, 4, id="switch"),
]


@pytest.mark.parametrize("builder, expected_count", _COND_BUILDERS)
def test_branches_survive_parent_deletion(init_cuda, builder, expected_count):
    """All branch graphs remain valid after parent GraphDefinition is deleted."""
    g = GraphDefinition()
    condition = try_create_condition(g)
    branches = builder(g, condition)
    assert len(branches) == expected_count

    del g, condition
    gc.collect()

    for branch in branches:
        assert branch.nodes() == set()


@pytest.mark.parametrize("builder, expected_count", _COND_BUILDERS)
def test_branches_usable_after_parent_deletion(init_cuda, builder, expected_count):
    """Nodes can be added to branch graphs after parent GraphDefinition is deleted."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    g = GraphDefinition()
    condition = try_create_condition(g)
    branches = builder(g, condition)

    del g, condition
    gc.collect()

    for branch in branches:
        branch.launch(config, kernel)
        assert len(branch.nodes()) == 1


def test_reconstructed_body_survives_parent_deletion(init_cuda):
    """Body graph obtained via nodes() reconstruction survives parent deletion."""
    g = GraphDefinition()
    condition = try_create_condition(g)
    g.while_loop(condition)

    all_nodes = g.nodes()
    cond_nodes = [n for n in all_nodes if isinstance(n, ConditionalNode)]
    assert len(cond_nodes) == 1

    branches = cond_nodes[0].branches
    if not branches:
        pytest.skip("Body reconstruction requires CUDA 13.2+")
    body = branches[0]

    del g, condition, all_nodes, cond_nodes, branches
    gc.collect()

    assert body.nodes() == set()


@pytest.mark.parametrize("builder, expected_count", _COND_BUILDERS)
@pytest.mark.agent_authored(model="gpt-5.6")
def test_destroying_conditional_node_releases_branch_attachments(init_cuda, builder, expected_count):
    """Destroying a conditional owner releases every branch attachment."""
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    with dev.allocate(4, stream=stream) as buf:
        stream.sync()
        dptr = int(buf.handle)
        graph_def = GraphDefinition()
        condition = try_create_condition(graph_def)
        branches = builder(graph_def, condition)
        owner_refs = []

        # Conditional bodies do not permit host callbacks; memset can retain an owner.
        for branch in branches:
            attachment_owner = _Sentinel()
            owner_refs.append(weakref.ref(attachment_owner))
            branch.memset(dptr, 0, 4, dst_owner=attachment_owner)

        del attachment_owner, branches
        gc.collect()
        assert len(owner_refs) == expected_count
        assert all(ref() is not None for ref in owner_refs)

        owner = next(node for node in graph_def.nodes() if isinstance(node, ConditionalNode))
        owner.destroy()
        del owner

        _wait_until(lambda: all(ref() is None for ref in owner_refs))


@pytest.mark.parametrize("builder, expected_count", _COND_BUILDERS)
@pytest.mark.agent_authored(model="gpt-5.6")
def test_destroying_conditional_node_invalidates_branch_handles(init_cuda, builder, expected_count):
    """Destroying a conditional owner invalidates every branch graph and node."""
    graph_def = GraphDefinition()
    condition = try_create_condition(graph_def)
    branches = builder(graph_def, condition)
    branch_nodes = [branch.empty() for branch in branches]

    owner = next(node for node in graph_def.nodes() if isinstance(node, ConditionalNode))
    owner.destroy()

    assert len(branches) == expected_count
    assert all(int(branch.handle) == 0 for branch in branches)
    assert all(not node.is_valid for node in branch_nodes)


# =============================================================================
# Child graph (embed) lifetime
# =============================================================================


def test_child_graph_survives_parent_deletion(init_cuda):
    """Embedded child graph remains valid after parent GraphDefinition is deleted."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    child_def = GraphDefinition()
    child_def.launch(config, kernel)
    child_def.launch(config, kernel)

    g = GraphDefinition()
    node = g.embed(child_def)
    child_ref = node.child_graph

    del g, node, child_def
    gc.collect()

    assert len(child_ref.nodes()) == 2


@pytest.mark.agent_authored(model="gpt-5.6")
def test_destroyed_child_graph_preserves_python_identity(init_cuda):
    """Tombstoning does not change graph equality or hashing."""
    parent = GraphDefinition()
    first_owner = parent.embed(GraphDefinition())
    second_owner = parent.embed(GraphDefinition())
    first = first_owner.child_graph
    second = second_owner.child_graph
    first_hash = hash(first)
    second_hash = hash(second)
    values = {first: "first", second: "second"}

    first_owner.destroy()
    second_owner.destroy()

    assert hash(first) == first_hash
    assert hash(second) == second_hash
    assert first != second
    assert values[first] == "first"
    assert values[second] == "second"


def test_nested_child_graph_lifetime(init_cuda):
    """Grandchild graph keeps entire ancestor chain alive."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    inner = GraphDefinition()
    inner.launch(config, kernel)

    middle = GraphDefinition()
    middle.embed(inner)

    outer = GraphDefinition()
    outer_node = outer.embed(middle)

    middle_ref = outer_node.child_graph
    middle_nodes = middle_ref.nodes()
    child_node = next(n for n in middle_nodes if isinstance(n, ChildGraphNode))
    grandchild = child_node.child_graph

    del outer, outer_node, middle, inner, middle_ref, middle_nodes, child_node
    gc.collect()

    assert len(grandchild.nodes()) == 1


@pytest.mark.agent_authored(model="gpt-5.6")
def test_reconstructed_child_view_releases_node_attachment(init_cuda):
    """Equivalent child-graph handles share attachment metadata."""
    parent = GraphDefinition()
    child_node = parent.embed(GraphDefinition())
    child_view = child_node.child_graph

    def callback():
        pass

    callback_weak = weakref.ref(callback)
    callback_node = child_view.callback(callback)
    del callback, callback_node, child_view, child_node
    gc.collect()
    assert callback_weak() is not None

    reconstructed_child_node = next(node for node in parent.nodes() if isinstance(node, ChildGraphNode))
    reconstructed_child = reconstructed_child_node.child_graph
    reconstructed_callback = next(node for node in reconstructed_child.nodes() if isinstance(node, HostCallbackNode))
    reconstructed_callback.destroy()

    del reconstructed_callback, reconstructed_child, reconstructed_child_node
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_populated_child_clone_releases_attachment_on_node_destroy(init_cuda):
    """An embedded clone imports metadata for attachments created before embed."""

    def callback():
        pass

    callback_weak = weakref.ref(callback)
    child = GraphDefinition()
    source_callback = child.callback(callback)
    parent = GraphDefinition()
    child_node = parent.embed(child)
    embedded_child = child_node.child_graph
    embedded_callback = next(node for node in embedded_child.nodes() if isinstance(node, HostCallbackNode))

    del callback, source_callback, child
    gc.collect()
    assert callback_weak() is not None

    embedded_callback.destroy()
    del embedded_callback, embedded_child
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_nested_child_clone_releases_attachment_on_node_destroy(init_cuda):
    """Attachment metadata is imported recursively through nested child clones."""

    def callback():
        pass

    callback_weak = weakref.ref(callback)
    inner = GraphDefinition()
    inner_callback = inner.callback(callback)
    middle = GraphDefinition()
    middle_child = middle.embed(inner)
    outer = GraphDefinition()
    outer_child = outer.embed(middle)

    embedded_middle = outer_child.child_graph
    embedded_child_node = next(node for node in embedded_middle.nodes() if isinstance(node, ChildGraphNode))
    embedded_inner = embedded_child_node.child_graph
    embedded_callback = next(node for node in embedded_inner.nodes() if isinstance(node, HostCallbackNode))

    del callback, inner_callback, inner, middle_child, middle
    gc.collect()
    assert callback_weak() is not None

    embedded_callback.destroy()
    del embedded_callback, embedded_inner, embedded_child_node, embedded_middle
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_destroying_child_node_recursively_releases_subgraph_attachments(init_cuda):
    """Destroying a child owner releases attachments in all nested clones."""

    def callback():
        pass

    callback_weak = weakref.ref(callback)
    inner = GraphDefinition()
    inner_callback = inner.callback(callback)
    middle = GraphDefinition()
    middle_child = middle.embed(inner)
    outer = GraphDefinition()
    outer_child = outer.embed(middle)

    del callback, inner_callback, inner, middle_child, middle
    gc.collect()
    assert callback_weak() is not None

    outer_child.destroy()
    del outer_child
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_destroying_child_node_invalidates_embedded_handles(init_cuda):
    """Destroying a child owner invalidates all embedded graph and node views."""
    inner = GraphDefinition()
    inner.callback(lambda: None)
    middle = GraphDefinition()
    middle.embed(inner)
    outer = GraphDefinition()
    outer_child = outer.embed(middle)

    embedded_middle = outer_child.child_graph
    embedded_child = next(node for node in embedded_middle.nodes() if isinstance(node, ChildGraphNode))
    embedded_inner = embedded_child.child_graph
    embedded_callback = next(node for node in embedded_inner.nodes() if isinstance(node, HostCallbackNode))

    outer_child.destroy()

    assert not outer_child.is_valid
    assert int(embedded_middle.handle) == 0
    assert int(embedded_inner.handle) == 0
    assert not embedded_child.is_valid
    assert not embedded_callback.is_valid


@pytest.mark.agent_authored(model="gpt-5.6")
def test_updating_child_node_replaces_embedded_handles(init_cuda):
    """A successful replacement invalidates only the old embedded hierarchy."""
    if driver_version() < (12, 2, 0):
        pytest.skip("individual graph node updates require CUDA 12.2+")

    old_inner = GraphDefinition()
    old_inner.callback(lambda: None)
    old_middle = GraphDefinition()
    old_middle.embed(old_inner)
    parent = GraphDefinition()
    child_node = parent.embed(old_middle)

    embedded_middle = child_node.child_graph
    embedded_child = next(node for node in embedded_middle.nodes() if isinstance(node, ChildGraphNode))
    embedded_inner = embedded_child.child_graph
    embedded_callback = next(node for node in embedded_inner.nodes() if isinstance(node, HostCallbackNode))

    # Sources from the destination hierarchy may contain handles CUDA destroys
    # during replacement, so cuda-core rejects them before mutation.
    with pytest.raises(CUDAError):
        child_node.update(embedded_middle)
    with pytest.raises(CUDAError):
        child_node.update(parent)
    assert int(embedded_middle.handle) != 0
    assert int(embedded_inner.handle) != 0
    assert embedded_child.is_valid
    assert embedded_callback.is_valid

    replacement_inner = GraphDefinition()
    replacement_inner.callback(lambda: None)
    replacement_middle = GraphDefinition()
    replacement_middle.embed(replacement_inner)
    child_node.update(replacement_middle)

    assert child_node.is_valid
    assert int(embedded_middle.handle) == 0
    assert int(embedded_inner.handle) == 0
    assert not embedded_child.is_valid
    assert not embedded_callback.is_valid

    new_middle = child_node.child_graph
    new_child = next(node for node in new_middle.nodes() if isinstance(node, ChildGraphNode))
    assert int(new_middle.handle) != 0
    assert int(new_child.child_graph.handle) != 0


@pytest.mark.agent_authored(model="gpt-5.6")
def test_child_update_replaces_nested_attachments(init_cuda):
    """Replacement drops old owners and imports nested replacement owners."""
    if driver_version() < (12, 2, 0):
        pytest.skip("individual graph node updates require CUDA 12.2+")

    def old_callback():
        pass

    old_callback_weak = weakref.ref(old_callback)
    old_child = GraphDefinition()
    old_child.callback(old_callback)
    parent = GraphDefinition()
    child_node = parent.embed(old_child)

    del old_callback, old_child
    gc.collect()
    assert old_callback_weak() is not None

    def replacement_callback():
        pass

    replacement_callback_weak = weakref.ref(replacement_callback)
    replacement_inner = GraphDefinition()
    replacement_inner.callback(replacement_callback)
    replacement = GraphDefinition()
    replacement.embed(replacement_inner)
    child_node.update(replacement)

    _wait_until(lambda: old_callback_weak() is None)
    del replacement_callback, replacement_inner, replacement
    gc.collect()
    assert replacement_callback_weak() is not None

    embedded = child_node.child_graph
    embedded_child = next(node for node in embedded.nodes() if isinstance(node, ChildGraphNode))
    embedded_callback = next(node for node in embedded_child.child_graph.nodes() if isinstance(node, HostCallbackNode))
    assert embedded_callback.callback is replacement_callback_weak()

    del embedded_callback, embedded_child, embedded
    child_node.destroy()
    _wait_until(lambda: replacement_callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_builder_embedded_clone_releases_attachment_on_node_destroy(init_cuda):
    """GraphBuilder.embed imports metadata from the captured child graph."""

    def callback():
        pass

    callback_weak = weakref.ref(callback)
    child = Device().create_graph_builder().begin_building()
    child.callback(callback)
    child.end_building()

    parent = Device().create_graph_builder().begin_building()
    parent.embed(child)
    parent.end_building()
    parent_def = parent.graph_definition
    child_node = next(node for node in parent_def.nodes() if isinstance(node, ChildGraphNode))
    embedded_child = child_node.child_graph
    embedded_callback = next(node for node in embedded_child.nodes() if isinstance(node, HostCallbackNode))

    del callback, child
    gc.collect()
    assert callback_weak() is not None

    embedded_callback.destroy()
    del embedded_callback, embedded_child
    _wait_until(lambda: callback_weak() is None)


# =============================================================================
# Event lifetime — event nodes should keep the Event alive
# =============================================================================


def test_event_record_node_keeps_event_alive(init_cuda):
    """EventRecordNode should keep the Event alive after original is deleted."""
    skip_if_mempool_unsupported()
    dev = Device()
    g = GraphDefinition()
    alloc = g.allocate(1024)

    event = dev.create_event(EventOptions(timing_enabled=False))
    node = alloc.record(event)

    del event
    gc.collect()

    retrieved = node.event
    assert retrieved.is_done is True


def test_event_wait_node_keeps_event_alive(init_cuda):
    """EventWaitNode should keep the Event alive after original is deleted."""
    skip_if_mempool_unsupported()
    dev = Device()
    g = GraphDefinition()
    alloc = g.allocate(1024)

    event = dev.create_event(EventOptions(timing_enabled=False))
    node = alloc.wait(event)

    del event
    gc.collect()

    retrieved = node.event
    assert retrieved.is_done is True


def test_event_record_node_preserves_metadata(init_cuda):
    """Reconstructed EventRecordNode recovers full Event metadata via reverse lookup."""
    dev = Device()
    g = GraphDefinition()

    event = dev.create_event(EventOptions(timing_enabled=True, blocking_sync=True))
    node = g.record(event)

    reconstructed = node.event
    assert reconstructed.is_timing_enabled is True
    assert reconstructed.is_blocking_sync is True
    assert reconstructed.is_ipc_enabled is False
    assert reconstructed.device is not None


def test_event_wait_node_preserves_metadata(init_cuda):
    """Reconstructed EventWaitNode recovers full Event metadata via reverse lookup."""
    dev = Device()
    g = GraphDefinition()

    event = dev.create_event(EventOptions(timing_enabled=False))
    node = g.wait(event)

    reconstructed = node.event
    assert reconstructed.is_timing_enabled is False
    assert reconstructed.is_blocking_sync is False
    assert reconstructed.device is not None


def test_event_metadata_survives_gc(init_cuda):
    """Event metadata is preserved through reverse lookup even after original is GC'd."""
    dev = Device()
    g = GraphDefinition()

    event = dev.create_event(EventOptions(timing_enabled=True, blocking_sync=True))
    node = g.record(event)

    del event
    gc.collect()

    retrieved = node.event
    assert retrieved.is_timing_enabled is True
    assert retrieved.is_blocking_sync is True
    assert retrieved.is_done is True


def test_event_survives_graph_instantiation_and_execution(init_cuda):
    """Graph with event nodes executes correctly after original Event is deleted."""
    dev = Device()
    g = GraphDefinition()

    event = dev.create_event(EventOptions(timing_enabled=False))
    rec = g.record(event)
    rec.wait(event)

    del event
    gc.collect()

    graph = g.instantiate()
    stream = dev.create_stream()
    graph.launch(stream)
    stream.sync()


def test_event_survives_graph_clone_and_execution(init_cuda):
    """Cloned graph with event nodes executes after original Event is deleted.

    This is the critical test for CUDA User Objects: a graph clone does
    not inherit Python-level references, so only user objects (which
    propagate through cuGraphClone) can keep the event alive.
    """
    from cuda.core._utils.cuda_utils import driver, handle_return

    dev = Device()
    g = GraphDefinition()

    event = dev.create_event(EventOptions(timing_enabled=False))
    rec = g.record(event)
    rec.wait(event)

    cloned_cu_graph = handle_return(driver.cuGraphClone(driver.CUgraph(g.handle)))

    del event, g, rec
    gc.collect()

    graph_exec = handle_return(driver.cuGraphInstantiate(cloned_cu_graph, 0))
    stream = dev.create_stream()
    handle_return(driver.cuGraphLaunch(graph_exec, driver.CUstream(int(stream.handle))))
    stream.sync()
    handle_return(driver.cuGraphExecDestroy(graph_exec))
    handle_return(driver.cuGraphDestroy(cloned_cu_graph))


# =============================================================================
# Host callback lifetime — callbacks and user_data tied to graph
# =============================================================================


@pytest.mark.thread_unsafe(reason="asserts cleanup on main thread")
@pytest.mark.agent_authored(model="gpt-5.6")
def test_user_object_cleanup_is_coalesced_on_python_thread(init_cuda):
    """More than 32 CUDA callbacks drain through one main-thread pending call."""
    finalized_threads = []
    main_thread = threading.get_ident()
    graphs = []

    for _ in range(64):
        callback = _ThreadRecordingCallback(finalized_threads)
        graph = GraphDefinition()
        graph.callback(callback)
        graphs.append(graph)

    del callback, graph, graphs
    _wait_until(lambda: len(finalized_threads) == 64)
    assert set(finalized_threads) == {main_thread}


@pytest.mark.agent_authored(model="gpt-5.6")
def test_pending_call_queue_saturation_preserves_cleanup():
    """A full CPython queue neither strands nor mis-threads cleanup."""
    code = f"timeout = {_FINALIZE_TIMEOUT!r}\n" + textwrap.dedent(
        """
        import ctypes
        import gc
        import threading
        import time

        from cuda.core import Device
        from cuda.core.graph import GraphDefinition

        class ThreadRecordingCallback:
            def __init__(self, finalized_threads):
                self.finalized_threads = finalized_threads

            def __call__(self):
                pass

            def __del__(self):
                self.finalized_threads.append(threading.get_ident())

        def wait_until(predicate):
            deadline = time.monotonic() + timeout
            while True:
                gc.collect()
                if predicate():
                    return
                if time.monotonic() >= deadline:
                    break
                time.sleep(0)
                time.sleep(0.02)
            raise AssertionError(f"condition not satisfied within {timeout}s")

        Device(0).set_current()

        pending_callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
        add_pending_call = ctypes.pythonapi.Py_AddPendingCall
        add_pending_call.argtypes = [pending_callback_type, ctypes.c_void_p]
        add_pending_call.restype = ctypes.c_int
        make_pending_calls = ctypes.pythonapi.Py_MakePendingCalls
        make_pending_calls.argtypes = []
        make_pending_calls.restype = ctypes.c_int

        @pending_callback_type
        def noop_pending_call(_):
            return 0

        finalized_threads = []
        main_thread = threading.get_ident()
        first_callback = ThreadRecordingCallback(finalized_threads)
        first_graph = GraphDefinition()
        first_graph.callback(first_callback)
        graph_holder = [first_graph]
        worker_done = threading.Event()
        queue_was_full = []

        del first_callback, first_graph

        def fill_queue_and_destroy():
            while add_pending_call(noop_pending_call, None) == 0:
                pass
            queue_was_full.append(True)
            graph_holder.clear()
            worker_done.set()

        worker = threading.Thread(target=fill_queue_and_destroy)
        worker.start()
        assert worker_done.wait(timeout=5)
        worker.join()
        assert queue_was_full == [True]

        # Free space before the cuda-core entry that retries cleanup scheduling.
        assert make_pending_calls() == 0

        retry_builder = Device().create_graph_builder()
        retry_builder.close()

        wait_until(lambda: len(finalized_threads) == 1)
        assert set(finalized_threads) == {main_thread}
        """
    )
    run_python_snippet(code, timeout=60)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_pending_cleanup_is_safe_during_python_shutdown(init_cuda):
    """Outstanding graph attachments neither call Python nor hang at shutdown."""
    code = textwrap.dedent(
        """
        from cuda.core import Device
        from cuda.core.graph import GraphDefinition

        class Callback:
            def __call__(self):
                pass

        device = Device()
        device.set_current()
        graph = GraphDefinition()
        graph.callback(Callback())
        """
    )
    run_python_snippet(code, timeout=20)


def test_python_callable_callback_survives_del(init_cuda):
    """Python callable is kept alive by the graph after Python ref is dropped."""
    called = [False]

    def my_callback():
        called[0] = True

    g = GraphDefinition()
    g.callback(my_callback)

    del my_callback
    gc.collect()

    graph = g.instantiate()
    stream = Device().create_stream()
    graph.upload(stream)
    graph.launch(stream)
    stream.sync()

    assert called[0]


@pytest.mark.agent_authored(model="gpt-5.6")
def test_callback_survives_source_node_deletion(init_cuda):
    """An instantiated graph independently retains a deleted source node's callback."""
    called = [False]

    def callback():
        called[0] = True

    callback_weak = weakref.ref(callback)
    graph_def = GraphDefinition()
    node = graph_def.callback(callback)
    graph = graph_def.instantiate()

    del callback
    node.destroy()
    del node, graph_def
    gc.collect()
    assert callback_weak() is not None

    stream = Device().create_stream()
    graph.launch(stream)
    stream.sync()
    assert called[0]

    del graph
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
@pytest.mark.parametrize("make_mr", _MEMORY_RESOURCES)
def test_inflight_launch_retains_attachments_until_completion(init_cuda, make_mr):
    """An in-flight launch retains the final allocation reference.

    The memcpy node attaches the buffer's allocation handle, so the memory
    outlives ``buf.close()`` until the launch completes and the graph is gone.
    For a virtual memory buffer that release also unmaps the range.
    """
    from cuda.core._utils._testing import weak_handle

    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = make_mr(dev)
    buf = mr.allocate(8, stream=pool_stream)
    pool_stream.sync()
    dptr = int(buf.handle)
    allocation_weak = weak_handle(buf)
    # The close() during the launch is under test, so hold it on the host.
    hold = HostCallbackLatch(timeout_sec=_FINALIZE_TIMEOUT)

    graph_def = GraphDefinition()
    copy_node = graph_def.memcpy(dptr, dptr + 4, 4, dst_owner=buf, src_owner=buf)
    callback_node = copy_node.callback(hold)
    graph = graph_def.instantiate()

    buf.close()
    del buf, callback_node, copy_node, graph_def
    gc.collect()
    assert allocation_weak

    close_started = threading.Event()
    close_errors = []

    def close_graph(graph_to_close):
        close_started.set()
        try:
            graph_to_close.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            close_errors.append(exc)

    close_thread = threading.Thread(target=close_graph, args=(graph,))
    stream = dev.create_stream()
    graph.launch(stream)
    try:
        with released_on_exit(hold, stream):
            assert hold.started.wait(timeout=_FINALIZE_TIMEOUT)
            close_thread.start()
            assert close_started.wait(timeout=_FINALIZE_TIMEOUT)
            # close() must return while the launch is still held; the held launch keeps the allocation alive
            close_thread.join(timeout=_FINALIZE_TIMEOUT)
            assert not close_thread.is_alive()
            assert allocation_weak
    finally:
        if close_thread.ident is not None:
            close_thread.join(timeout=_FINALIZE_TIMEOUT)

    assert not close_thread.is_alive()
    assert close_errors == []
    del close_graph, close_thread, graph
    _wait_until(lambda: not allocation_weak)


@pytest.mark.agent_authored(model="claude-fable-5-1")
def test_memcpy_node_retains_vmm_range_across_grow(init_cuda):
    """A memcpy node keeps a virtual memory range mapped across a grow and the close of every alias.

    The node attaches the input buffer's device pointer handle. Growing the
    buffer creates an alias; closing both buffers leaves the node as the last
    owner, so the range stays mapped until the graph that retains it is gone.
    """
    from cuda.core._utils._testing import weak_handle

    dev = Device()
    mr = _virtual_memory_resource(dev)
    buf = mr.allocate(8, stream=dev.default_stream)
    dev.default_stream.sync()
    dptr = int(buf.handle)

    graph_def = GraphDefinition()
    copy_node = graph_def.memcpy(dptr, dptr + 4, 4, dst_owner=buf, src_owner=buf)
    grown = mr.modify_allocation(buf, 2 * buf.size)
    input_weak = weak_handle(buf)
    grown_weak = weak_handle(grown)

    buf.close()
    grown.close()
    gc.collect()
    # The node still owns the input's handle; the alias released its own.
    assert input_weak
    assert not grown_weak

    graph = graph_def.instantiate()
    del copy_node, graph_def
    gc.collect()
    assert input_weak

    # The copy runs against the range the node kept mapped.
    stream = dev.create_stream()
    graph.launch(stream)
    stream.sync()
    graph.close()
    del graph
    _wait_until(lambda: not input_weak)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_callback_survives_source_node_deletion_after_clone(init_cuda):
    """A clone independently retains a callback removed from its source graph."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    called = [False]

    def callback():
        called[0] = True

    callback_weak = weakref.ref(callback)
    graph_def = GraphDefinition()
    node = graph_def.callback(callback)
    cloned_graph = handle_return(driver.cuGraphClone(driver.CUgraph(graph_def.handle)))

    node.destroy()
    del callback, node, graph_def
    gc.collect()
    assert callback_weak() is not None

    graph_exec = handle_return(driver.cuGraphInstantiate(cloned_graph, 0))
    try:
        stream = Device().create_stream()
        handle_return(driver.cuGraphLaunch(graph_exec, driver.CUstream(int(stream.handle))))
        stream.sync()
        assert called[0]
    finally:
        handle_return(driver.cuGraphExecDestroy(graph_exec))
        handle_return(driver.cuGraphDestroy(cloned_graph))

    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_attachment_released_only_after_last_executable_is_destroyed(init_cuda):
    """Each executable independently retains the source node's attachment."""
    called = [0]

    def callback():
        called[0] += 1

    callback_weak = weakref.ref(callback)
    graph_def = GraphDefinition()
    graph_def.callback(callback)
    first = graph_def.instantiate()
    second = graph_def.instantiate()

    del callback, graph_def
    gc.collect()
    assert callback_weak() is not None

    del first
    gc.collect()
    assert callback_weak() is not None

    stream = Device().create_stream()
    second.launch(stream)
    stream.sync()
    assert called == [1]

    del second
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.agent_authored(model="gpt-5.6")
def test_new_node_attachment_does_not_replace_deleted_node_exec_attachment(
    init_cuda,
):
    """A new source node cannot replace an older executable's attachment."""
    called = []

    def old_callback():
        called.append("old")

    def new_callback():
        called.append("new")

    old_weak = weakref.ref(old_callback)
    new_weak = weakref.ref(new_callback)
    graph_def = GraphDefinition()
    old_node = graph_def.callback(old_callback)
    old_graph = graph_def.instantiate()

    old_node.destroy()
    new_node = graph_def.callback(new_callback)
    new_graph = graph_def.instantiate()

    del old_callback, new_callback, old_node, new_node, graph_def
    gc.collect()
    assert old_weak() is not None
    assert new_weak() is not None

    stream = Device().create_stream()
    old_graph.launch(stream)
    new_graph.launch(stream)
    stream.sync()
    assert called == ["old", "new"]

    del old_graph
    _wait_until(lambda: old_weak() is None)
    assert new_weak() is not None

    del new_graph
    _wait_until(lambda: new_weak() is None)


def test_cfunc_callback_survives_del(init_cuda):
    """ctypes CFUNCTYPE wrapper is kept alive by the graph after Python ref is dropped."""
    import ctypes

    CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    called = [False]

    @CALLBACK
    def raw_fn(data):
        called[0] = True

    g = GraphDefinition()
    g.callback(raw_fn)

    del raw_fn
    gc.collect()

    graph = g.instantiate()
    stream = Device().create_stream()
    graph.upload(stream)
    graph.launch(stream)
    stream.sync()

    assert called[0]


def test_cfunc_bytes_user_data_survives_del(init_cuda):
    """Bytes-backed user_data is kept alive by the graph after Python ref is dropped."""
    import ctypes

    CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    result = [0]

    @CALLBACK
    def read_byte(data):
        result[0] = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint8))[0]

    payload = bytes([0xCD])
    g = GraphDefinition()
    g.callback(read_byte, user_data=payload)

    del payload
    gc.collect()

    graph = g.instantiate()
    stream = Device().create_stream()
    graph.upload(stream)
    graph.launch(stream)
    stream.sync()

    assert result[0] == 0xCD


# =============================================================================
# Kernel lifetime — kernel nodes should keep the Kernel/Module alive
# =============================================================================


def test_kernel_node_keeps_kernel_alive(init_cuda):
    """KernelNode should keep the Kernel alive after original is deleted."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    g = GraphDefinition()
    node = g.launch(config, kernel)

    del kernel, mod
    gc.collect()

    retrieved = node.kernel
    assert retrieved.attributes.max_threads_per_block > 0


def test_kernel_survives_graph_instantiation_and_execution(init_cuda):
    """Graph with kernel node executes correctly after Kernel/Module is deleted."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    g = GraphDefinition()
    g.launch(config, kernel)

    del kernel, mod
    gc.collect()

    graph = g.instantiate()
    stream = Device().create_stream()
    graph.launch(stream)
    stream.sync()


def test_kernel_survives_graph_clone_and_execution(init_cuda):
    """Cloned graph with kernel node executes after Kernel/Module is deleted.

    Validates that CUDA User Objects keep the kernel's library alive
    through graph cloning (where Python-level references are lost).
    """
    from cuda.core._utils.cuda_utils import driver, handle_return

    dev = Device()
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    g = GraphDefinition()
    g.launch(config, kernel)

    cloned_cu_graph = handle_return(driver.cuGraphClone(driver.CUgraph(g.handle)))

    del kernel, mod, g
    gc.collect()

    graph_exec = handle_return(driver.cuGraphInstantiate(cloned_cu_graph, 0))
    stream = dev.create_stream()
    handle_return(driver.cuGraphLaunch(graph_exec, driver.CUstream(int(stream.handle))))
    stream.sync()
    handle_return(driver.cuGraphExecDestroy(graph_exec))
    handle_return(driver.cuGraphDestroy(cloned_cu_graph))


# =============================================================================
# Kernel handle recovery — from_handle and graph node reconstruction
# =============================================================================


def test_kernel_from_handle_recovers_library(init_cuda):
    """Kernel.from_handle on a cuda.core-created kernel recovers the library
    dependency, keeping it alive after the original objects are deleted."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    handle = int(kernel.handle)

    reconstructed = Kernel.from_handle(handle)

    del kernel, mod
    gc.collect()

    assert reconstructed.attributes.max_threads_per_block > 0


def test_kernel_node_reconstruction_preserves_validity(init_cuda):
    """A KernelNode reconstructed via DAG traversal has a valid kernel,
    kept alive by user objects and existing node references."""
    mod = compile_common_kernels()
    kernel = mod.get_kernel("empty_kernel")
    config = LaunchConfig(grid=1, block=1)

    g = GraphDefinition()
    kernel_node = g.launch(config, kernel)
    # Chain a second node so we can reconstruct the kernel node via pred
    event = Device().create_event()
    successor = kernel_node.record(event)

    del kernel, mod
    gc.collect()

    # Reconstruct the kernel node through DAG traversal
    # successor.pred -> GraphNode._create -> KernelNode._create_from_driver
    # -> create_kernel_handle_ref -> handle recovery
    reconstructed = next(iter(successor.pred))
    assert isinstance(reconstructed, KernelNode)
    assert reconstructed.kernel.attributes.max_threads_per_block > 0

    graph = g.instantiate()
    stream = Device().create_stream()
    graph.launch(stream)
    stream.sync()


def _make_pred_chain_memcpy(builder, src, dst):
    node = builder.memcpy(dst, src, 8)
    src_ptr, dst_ptr, size = node.src, node.dst, node.size
    succ = node.record(Device().create_event())

    def check(reconstructed):
        assert isinstance(reconstructed, MemcpyNode)
        assert reconstructed.src == src_ptr
        assert reconstructed.dst == dst_ptr
        assert reconstructed.size == size

    return node, succ, check


def _pred_chain_memcpy_host(g, bufs):
    memory_resource = LegacyPinnedMemoryResource()
    src = memory_resource.allocate(8)
    dst = memory_resource.allocate(8)
    bufs.extend((src, dst))
    return _make_pred_chain_memcpy(g, src, dst)


def _pred_chain_memcpy_device(g, bufs):
    skip_if_mempool_unsupported()
    src = g.allocate(8)
    dst = g.allocate(8)
    return _make_pred_chain_memcpy(g.join(src, dst), src.dptr, dst.dptr)


def _pred_chain_event_record(g, bufs):
    event = Device().create_event()
    node = g.record(event)
    succ = node.wait(Device().create_event())

    def check(reconstructed):
        assert isinstance(reconstructed, EventRecordNode)
        assert reconstructed.event.handle == event.handle

    return node, succ, check


def _pred_chain_event_wait(g, bufs):
    wait_event = Device().create_event()
    node = g.wait(wait_event)
    succ = node.record(Device().create_event())

    def check(reconstructed):
        assert isinstance(reconstructed, EventWaitNode)
        assert reconstructed.event.handle == wait_event.handle

    return node, succ, check


def _pred_chain_alloc_peer_access(g, bufs):
    skip_if_mempool_unsupported()
    device = Device()
    node = g.allocate(64, device=device, peer_access=[device])
    expected_peer_access = (device.device_id,)
    succ = node.record(device.create_event())

    def check(reconstructed):
        assert isinstance(reconstructed, AllocNode)
        assert reconstructed.peer_access == expected_peer_access

    return node, succ, check


def _pred_chain_alloc_managed(g, bufs):
    skip_if_managed_mempool_unsupported()
    node = g.allocate(64, memory_type=GraphMemoryType.MANAGED)
    expected_dptr = node.dptr
    succ = node.record(Device().create_event())

    def check(reconstructed):
        assert isinstance(reconstructed, AllocNode)
        assert reconstructed.memory_type == "managed"
        assert reconstructed.dptr == expected_dptr
        assert reconstructed.dptr != 0

    return node, succ, check


def _pred_chain_free(g, bufs):
    skip_if_mempool_unsupported()
    alloc = g.allocate(64)
    node = alloc.deallocate(alloc.dptr)
    free_dptr = node.dptr
    succ = node.record(Device().create_event())

    def check(reconstructed):
        assert isinstance(reconstructed, FreeNode)
        assert reconstructed.dptr == free_dptr

    return node, succ, check


@pytest.mark.parametrize(
    "factory",
    [
        _pred_chain_memcpy_host,
        _pred_chain_memcpy_device,
        _pred_chain_event_record,
        _pred_chain_event_wait,
        _pred_chain_alloc_peer_access,
        pytest.param(
            _pred_chain_alloc_managed,
            marks=pytest.mark.skipif(
                BUILD_CUDA_MAJOR < 13,
                reason="managed alloc requires a CUDA 13.0+ build",
            ),
        ),
        _pred_chain_free,
    ],
    ids=["memcpy_host", "memcpy_device", "event_record", "event_wait", "alloc_peer_access", "alloc_managed", "free"],
)
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_graph_nodes_reconstructed_via_pred_chain(init_cuda, factory):
    """Dropping the original Python node forces `_create_from_driver` on pred walk."""
    g = GraphDefinition()
    bufs = []
    try:
        node, succ, check = factory(g, bufs)
        node_ref = weakref.ref(node)
        del node
        _wait_until(lambda: node_ref() is None)
        reconstructed = next(iter(succ.pred))
        check(reconstructed)
    finally:
        for buf in bufs:
            buf.close()


# =============================================================================
# Kernel argument lifetime — kernel nodes should keep argument objects alive
# =============================================================================


def test_kernel_args_buffer_lifetime(init_cuda):
    """Buffer passed as a kernel arg is kept alive by the graph, the kernel
    executes against its memory after the original Python ref drops, and the
    Buffer is released once the graph is destroyed.

    Without the user-object attachment, the ParamHolder is destroyed when the
    kernel node is added, the Buffer is GC'd, and the graph is left with a
    stale device pointer.

    The final freeing assertion uses a bounded poll because CUgraphExec
    releases its user-object references via an asynchronous DPC, and on
    free-threaded Python the resulting Py_DECREF chain may need an extra
    GC pass to settle.
    """
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    add_one = compile_common_kernels().get_kernel("add_one")
    buf = mr.allocate(ctypes.sizeof(ctypes.c_int), stream=pool_stream)
    buf.fill(0, stream=pool_stream)
    pool_stream.sync()
    buf_weak = weakref.ref(buf)
    dptr = int(buf.handle)

    g = GraphDefinition()
    g.launch(LaunchConfig(grid=1, block=1), add_one, buf)

    del buf
    gc.collect()
    assert buf_weak() is not None  # graph kept the Buffer alive

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_int * 1)(0)
    handle_return(driver.cuMemcpyDtoH(out, dptr, ctypes.sizeof(ctypes.c_int)))
    assert out[0] == 1

    del g
    _wait_until(lambda: buf_weak() is None)


def test_kernel_args_survive_graph_clone(init_cuda):
    """Cloned graph keeps Buffer alive via CUDA user objects.

    A graph clone does not inherit Python-level references, so only user
    objects (which propagate through cuGraphClone) can keep the args alive.
    """
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    add_one = compile_common_kernels().get_kernel("add_one")
    buf = mr.allocate(ctypes.sizeof(ctypes.c_int), stream=pool_stream)
    buf.fill(0, stream=pool_stream)
    pool_stream.sync()
    dptr = int(buf.handle)

    g = GraphDefinition()
    g.launch(LaunchConfig(grid=1, block=1), add_one, buf)
    cloned_cu_graph = handle_return(driver.cuGraphClone(driver.CUgraph(g.handle)))

    del buf, g
    gc.collect()

    graph_exec = handle_return(driver.cuGraphInstantiate(cloned_cu_graph, 0))
    stream = dev.create_stream()
    handle_return(driver.cuGraphLaunch(graph_exec, driver.CUstream(int(stream.handle))))
    stream.sync()

    out = (ctypes.c_int * 1)(0)
    handle_return(driver.cuMemcpyDtoH(out, dptr, ctypes.sizeof(ctypes.c_int)))
    assert out[0] == 1
    handle_return(driver.cuGraphExecDestroy(graph_exec))
    handle_return(driver.cuGraphDestroy(cloned_cu_graph))


# =============================================================================
# Memcpy/memset Buffer lifetime — operands passed as Buffer objects
# =============================================================================


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memset_buffer_lifetime(init_cuda):
    """Memset retains the Buffer allocation after the wrapper is collected."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=pool_stream)
    pool_stream.sync()
    dptr = int(buf.handle)

    g = GraphDefinition()
    g.memset(buf, 0xAB, 4)

    del buf
    gc.collect()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dptr, 4))
    assert list(out) == [0xAB] * 4


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memset_buffer_survives_close(init_cuda):
    """Memset retains the allocation when the Buffer wrapper is closed."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=pool_stream)
    pool_stream.sync()
    dptr = int(buf.handle)

    g = GraphDefinition()
    g.memset(buf, 0xAB, 4)
    buf.close()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dptr, 4))
    assert list(out) == [0xAB] * 4


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_buffer_lifetime(init_cuda):
    """Memcpy retains operand allocations after the Buffer wrappers are collected."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    src = mr.allocate(4, stream=pool_stream)
    dst = mr.allocate(4, stream=pool_stream)
    src.fill(0xCD, stream=pool_stream)
    pool_stream.sync()
    dst_dptr = int(dst.handle)

    g = GraphDefinition()
    g.memcpy(dst, src, 4)

    del src, dst
    gc.collect()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dst_dptr, 4))
    assert list(out) == [0xCD] * 4


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_buffer_survives_close(init_cuda):
    """Memcpy retains allocations when Buffer wrappers are closed."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    src = mr.allocate(4, stream=pool_stream)
    dst = mr.allocate(4, stream=pool_stream)
    src.fill(0xCD, stream=pool_stream)
    pool_stream.sync()
    dst_dptr = int(dst.handle)

    g = GraphDefinition()
    g.memcpy(dst, src, 4)
    src.close()
    dst.close()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dst_dptr, 4))
    assert list(out) == [0xCD] * 4


@pytest.mark.thread_unsafe(reason="deferred cleanup on main thread which would wait")
@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_buffer_allocations_released_after_graph_destroyed(init_cuda):
    """Destroying the graph frees both memcpy operand allocations.

    Each operand's device-pointer handle is observed via a weak handle
    (see ``cuda.core._utils._testing``), so release is checked at the
    reference-count level rather than through a driver side effect. With both
    Buffer wrappers closed, the node attachment is the only remaining owner;
    destroying the graph releases it and the weak handles expire.
    """
    from cuda.core._utils._testing import weak_handle

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    src = mr.allocate(4, stream=stream)
    dst = mr.allocate(4, stream=stream)
    stream.sync()

    g = GraphDefinition()
    g.memcpy(dst, src, 4)

    # Observe the allocations, then drop the wrappers' strong references; the
    # graph attachment remains the sole owner.
    src_weak = weak_handle(src)
    dst_weak = weak_handle(dst)
    src.close()
    dst.close()
    assert src_weak and dst_weak  # graph attachment still retains both allocations

    del g
    _wait_until(lambda: not src_weak and not dst_weak)


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_buffers_survive_graph_clone(init_cuda):
    """Cloned graph keeps memcpy operand allocations alive via CUDA user objects."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    src = mr.allocate(4, stream=pool_stream)
    dst = mr.allocate(4, stream=pool_stream)
    src.fill(0xCD, stream=pool_stream)
    pool_stream.sync()
    dst_dptr = int(dst.handle)

    g = GraphDefinition()
    g.memcpy(dst, src, 4)
    cloned_cu_graph = handle_return(driver.cuGraphClone(driver.CUgraph(g.handle)))

    del src, dst, g
    gc.collect()

    graph_exec = handle_return(driver.cuGraphInstantiate(cloned_cu_graph, 0))
    stream = dev.create_stream()
    handle_return(driver.cuGraphLaunch(graph_exec, driver.CUstream(int(stream.handle))))
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dst_dptr, 4))
    assert list(out) == [0xCD] * 4
    handle_return(driver.cuGraphExecDestroy(graph_exec))
    handle_return(driver.cuGraphDestroy(cloned_cu_graph))


# =============================================================================
# Explicit dst_owner / src_owner for raw pointer operands
# =============================================================================


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memset_raw_ptr_with_dst_owner(init_cuda):
    """Raw dst plus Buffer dst_owner retains the allocation after close."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=pool_stream)
    pool_stream.sync()
    dptr = int(buf.handle)

    g = GraphDefinition()
    g.memset(dptr, 0xAB, 4, dst_owner=buf)
    buf.close()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dptr, 4))
    assert list(out) == [0xAB] * 4


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_attachment_owners_released_after_graph_destroyed(init_cuda):
    """Destroying the graph releases every per-node attachment owner.

    Raw-pointer operands with explicit sentinel owners make release observable
    in pure Python: the node's CUDA user object holds strong Python references
    (via ``make_opaque_py``), and graph destruction drops those references.
    This exercises the same teardown that releases Buffer device-pointer
    handles retained for ``dst`` and ``src``.
    """
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(8, stream=stream)
    stream.sync()
    dptr = int(buf.handle)

    dst_owner = _Sentinel()
    src_owner = _Sentinel()
    dst_weak = weakref.ref(dst_owner)
    src_weak = weakref.ref(src_owner)

    g = GraphDefinition()
    # Non-overlapping 4-byte copy within an 8-byte allocation.
    g.memcpy(dptr, dptr + 4, 4, dst_owner=dst_owner, src_owner=src_owner)

    del dst_owner, src_owner
    gc.collect()
    assert dst_weak() is not None and src_weak() is not None  # graph retains owners

    del g
    _wait_until(lambda: dst_weak() is None and src_weak() is None)

    buf.close()


@pytest.mark.agent_authored(model="gpt-5.6")
def test_deleted_memcpy_bundle_survives_in_existing_exec(init_cuda):
    """Both memcpy owners remain together until an existing exec releases them."""
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(8, stream=stream)
    stream.sync()
    dptr = int(buf.handle)

    dst_owner = _Sentinel()
    src_owner = _Sentinel()
    dst_weak = weakref.ref(dst_owner)
    src_weak = weakref.ref(src_owner)
    graph_def = GraphDefinition()
    node = graph_def.memcpy(dptr, dptr + 4, 4, dst_owner=dst_owner, src_owner=src_owner)
    graph = graph_def.instantiate()

    del dst_owner, src_owner
    node.destroy()
    del node, graph_def
    gc.collect()
    assert dst_weak() is not None and src_weak() is not None

    del graph
    _wait_until(lambda: dst_weak() is None and src_weak() is None)
    buf.close()


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_raw_ptrs_with_owners(init_cuda):
    """Raw src/dst plus Buffer owners retain allocations after close."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    src = mr.allocate(4, stream=pool_stream)
    dst = mr.allocate(4, stream=pool_stream)
    src.fill(0xCD, stream=pool_stream)
    pool_stream.sync()
    src_dptr = int(src.handle)
    dst_dptr = int(dst.handle)

    g = GraphDefinition()
    g.memcpy(dst_dptr, src_dptr, 4, dst_owner=dst, src_owner=src)
    src.close()
    dst.close()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dst_dptr, 4))
    assert list(out) == [0xCD] * 4


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_mixed_buffer_and_raw_owner(init_cuda):
    """Buffer dst and raw src with src_owner retain allocations after close."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    pool_stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    src = mr.allocate(4, stream=pool_stream)
    dst = mr.allocate(4, stream=pool_stream)
    src.fill(0xCD, stream=pool_stream)
    pool_stream.sync()
    src_dptr = int(src.handle)
    dst_dptr = int(dst.handle)

    g = GraphDefinition()
    g.memcpy(dst, src_dptr, 4, src_owner=src)
    src.close()
    dst.close()

    stream = dev.create_stream()
    g.instantiate().launch(stream)
    stream.sync()

    out = (ctypes.c_uint8 * 4)(0)
    handle_return(driver.cuMemcpyDtoH(out, dst_dptr, 4))
    assert list(out) == [0xCD] * 4


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memset_closed_buffer_rejected(init_cuda):
    """Memset rejects a closed Buffer."""
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=stream)
    stream.sync()
    buf.close()

    g = GraphDefinition()
    with pytest.raises(RuntimeError, match="Buffer has been closed"):
        g.memset(buf, 0xAB, 4)


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memset_closed_buffer_dst_owner_rejected(init_cuda):
    """Memset rejects a closed Buffer passed as dst_owner."""
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=stream)
    stream.sync()
    dptr = int(buf.handle)
    buf.close()

    g = GraphDefinition()
    with pytest.raises(RuntimeError, match="Buffer has been closed"):
        g.memset(dptr, 0xAB, 4, dst_owner=buf)


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_closed_buffer_src_owner_rejected(init_cuda):
    """Memcpy rejects a closed Buffer passed as src_owner."""
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=stream)
    stream.sync()
    dptr = int(buf.handle)
    buf.close()

    g = GraphDefinition()
    with pytest.raises(RuntimeError, match="Buffer has been closed"):
        g.memcpy(dptr, dptr, 4, src_owner=buf)


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_buffer_and_dst_owner_rejected(init_cuda):
    """dst_owner cannot be combined with a Buffer dst operand."""
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=stream)
    stream.sync()

    g = GraphDefinition()
    with pytest.raises(ValueError, match="dst_owner cannot be used when dst is a Buffer"):
        g.memcpy(buf, buf, 4, dst_owner=object())


@pytest.mark.agent_authored(model="claude-opus-4.8")
def test_memcpy_buffer_and_src_owner_rejected(init_cuda):
    """src_owner cannot be combined with a Buffer src operand."""
    skip_if_mempool_unsupported()
    dev = Device()
    # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
    stream = dev.create_stream()
    mr = DeviceMemoryResource(dev)
    buf = mr.allocate(4, stream=stream)
    stream.sync()

    g = GraphDefinition()
    with pytest.raises(ValueError, match="src_owner cannot be used when src is a Buffer"):
        g.memcpy(buf, buf, 4, src_owner=object())


@pytest.mark.agent_authored(model="gpt-6")
def test_public_clone_preserves_edges_and_can_change_them_independently(init_cuda):
    called = []
    source = GraphDefinition()
    first = source.callback(lambda: called.append("first"))
    second = source.callback(lambda: called.append("second"))
    first.succ.add(second)

    clone = source.clone()
    cloned_first = clone.find_node(first)
    cloned_second = clone.find_node(second)
    assert clone.edges() == {(cloned_first, cloned_second)}

    cloned_first.succ.remove(cloned_second)
    cloned_second.succ.add(cloned_first)
    assert clone.edges() == {(cloned_second, cloned_first)}
    assert source.edges() == {(first, second)}

    stream = init_cuda.create_stream()
    for definition, expected in [(source, ["first", "second"]), (clone, ["second", "first"])]:
        called.clear()
        executable = definition.instantiate()
        try:
            executable.launch(stream)
            stream.sync()
            assert called == expected
        finally:
            executable.close()


@pytest.mark.agent_authored(model="gpt-6")
def test_public_clone_find_node_rejects_invalid_sources(init_cuda):
    source = GraphDefinition()
    original = source.empty()
    clone = source.clone()
    late_node = source.empty()

    with pytest.raises(ValueError):
        clone.find_node(source._entry)
    with pytest.raises(CUDAError):
        clone.find_node(late_node)

    original.destroy()
    with pytest.raises(RuntimeError):
        clone.find_node(original)


@pytest.mark.agent_authored(model="gpt-6")
def test_public_clone_rejects_allocation_node_and_source_still_instantiates(mempool_device):
    source = GraphDefinition()
    source.allocate(64, device=mempool_device)

    with pytest.raises(CUDAError):
        source.clone()

    executable = source.instantiate()
    executable.close()


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("source_first", [False, True])
@pytest.mark.thread_unsafe(reason="waits for deferred cleanup on the main thread")
@pytest.mark.agent_authored(model="gpt-6")
def test_public_clone_retains_attachment_until_last_executable(init_cuda, depth, source_first):
    """Cloned metadata releases each node's retain, including in nested graphs."""
    called = []

    def callback():
        called.append(True)

    callback_weak = weakref.ref(callback)
    source = GraphDefinition()
    source.callback(callback)
    for _ in range(depth):
        outer = GraphDefinition()
        outer.embed(source)
        source = outer
        del outer
    clone = source.clone()
    source_view, clone_view = source, clone
    for _ in range(depth):
        source_child = next(iter(source_view.nodes()))
        clone_child = clone_view.find_node(source_child)
        source_view = source_child.child_graph
        clone_view = clone_child.child_graph
    source_node = next(iter(source_view.nodes()))
    clone_node = clone_view.find_node(source_node)
    assert clone_node.callback is callback
    executable = clone.instantiate()
    try:
        del callback

        first, second = (source_node, clone_node) if source_first else (clone_node, source_node)
        first.destroy()
        assert callback_weak() is not None
        assert second.callback is callback_weak()
        second.destroy()
        del first, second, source_node, clone_node
        # Both definitions have removed the node, but the executable retains it.
        assert callback_weak() is not None
        stream = init_cuda.create_stream()
        assert called == []
        executable.launch(stream)
        stream.sync()
        assert called == [True]
    finally:
        executable.close()
    _wait_until(lambda: callback_weak() is None)


@pytest.mark.thread_unsafe(reason="waits for deferred cleanup on the main thread")
@pytest.mark.agent_authored(model="gpt-6")
def test_public_clone_callback_update_has_independent_owners(init_cuda):
    if driver_version() < (12, 2, 0):
        pytest.skip("individual graph node updates require CUDA 12.2+")

    def original():
        pass

    def replacement():
        pass

    original_weak = weakref.ref(original)
    replacement_weak = weakref.ref(replacement)
    source = GraphDefinition()
    source_node = source.callback(original)
    clone = source.clone()
    clone_node = clone.find_node(source_node)
    clone_node.update(replacement)
    del original, replacement

    assert source_node.callback is original_weak()
    assert clone_node.callback is replacement_weak()
    source_node.destroy()
    del source_node
    # original gets cleaned up
    _wait_until(lambda: original_weak() is None)
    assert replacement_weak() is not None
    clone_node.destroy()
    del clone_node
    # now replacement gets cleaned up
    _wait_until(lambda: replacement_weak() is None)


@pytest.mark.thread_unsafe(reason="waits for deferred cleanup on the main thread")
@pytest.mark.agent_authored(model="gpt-6")
def test_public_clone_kernel_and_arguments_outlive_source(init_cuda):
    """An executable retains the clone's kernel and arguments after both definitions die."""
    from cuda.core._utils.cuda_utils import driver, handle_return

    device = init_cuda
    stream = device.create_stream()
    module = compile_common_kernels()
    kernel = module.get_kernel("add_one")
    with closing(_device_memory_resource(device)) as mr:
        buffer = mr.allocate(ctypes.sizeof(ctypes.c_int), stream=stream)
        buffer.fill(0, stream=stream)
        stream.sync()
        ptr = int(buffer.handle)
        buffer_weak = weakref.ref(buffer)
        source = GraphDefinition()
        source.launch(LaunchConfig(grid=1, block=1), kernel, buffer)
        clone = source.clone()
        executable = clone.instantiate()
        try:
            del buffer, module, kernel, source, clone
            gc.collect()

            assert buffer_weak() is not None
            executable.launch(stream)
            stream.sync()
            result = (ctypes.c_int * 1)(0)
            handle_return(driver.cuMemcpyDtoH(result, ptr, ctypes.sizeof(result)))
            assert result[0] == 1
        finally:
            executable.close()
        _wait_until(lambda: buffer_weak() is None)
