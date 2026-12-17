# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from cuda_python_test_helpers.memory import POOL_SIZE, supports_memory_pools

from cuda.bindings._v2 import driver, runtime


def test_interop_stream():
    # DRV to RT
    stream = driver.stream_create(0)
    runtime.stream_destroy(stream)

    # RT to DRV
    stream = runtime.stream_create()
    driver.stream_destroy_v2(stream)


def test_interop_event():
    # DRV to RT
    event = driver.event_create(0)
    runtime.event_destroy(event)

    # RT to DRV
    event = runtime.event_create()
    driver.event_destroy_v2(event)


def test_interop_graph():
    # DRV to RT
    graph = driver.graph_create(0)
    runtime.graph_destroy(graph)

    # RT to DRV
    graph = runtime.graph_create(0)
    driver.graph_destroy(graph)


def test_interop_graphNode():
    graph = driver.graph_create(0)

    # DRV to RT
    node = driver.graph_add_empty_node(graph, None)
    runtime.graph_destroy_node(node)

    # RT to DRV
    node = runtime.graph_add_empty_node(graph, None)
    driver.graph_destroy_node(node)

    runtime.graph_destroy(graph)


# cudaUserObject_t
# TODO


# cudaFunction_t
# TODO


@pytest.mark.thread_unsafe(reason="changes the device's current memory pool")
@pytest.mark.agent_authored(model="claude-sonnet-5.5")
@pytest.mark.skipif(not supports_memory_pools(), reason="Requires mempool operations")
def test_interop_memPool():
    # Use a small, capped pool instead of the device's default pool. The pool
    # must be set before it is queried below because the getters create (and
    # reserve address space for) the default pool if none has been set.
    props = driver.MemPoolProps_v1()
    props.alloc_type = driver.MemAllocationType.PINNED
    props.handle_types = driver.MemAllocationHandleType.NONE
    props.location.type = driver.MemLocationType.DEVICE
    props.location.id = 0
    props.max_size = POOL_SIZE
    pool = driver.mem_pool_create(props)

    try:
        # DRV to RT
        runtime.device_set_mem_pool(0, pool)

        # RT to DRV
        rt_pool = runtime.device_get_mem_pool(0)
        assert rt_pool == pool
        driver.device_set_mem_pool(0, rt_pool)
    finally:
        driver.mem_pool_destroy(pool)


def test_interop_graphExec():
    graph = driver.graph_create(0)
    node = driver.graph_add_empty_node(graph, None)

    # DRV to RT
    graphExec = driver.graph_instantiate(graph, 0)
    runtime.graph_exec_destroy(graphExec)

    # RT to DRV
    graphExec = runtime.graph_instantiate(graph, 0)
    driver.graph_exec_destroy(graphExec)

    runtime.graph_destroy(graph)


def test_interop_deviceptr():
    # Allocate dev memory
    size = 1024 * np.uint8().itemsize
    dptr = driver.mem_alloc_v2(size)

    # Allocate host memory
    h1 = np.full(size, 1).astype(np.uint8)
    h2 = np.full(size, 2).astype(np.uint8)
    assert np.array_equal(h1, h2) is False

    # Initialize device memory
    runtime.memset(dptr, 1, size)

    # D to h2
    runtime.memcpy(h2, dptr, size, runtime.MemCpyKind.DEVICE_TO_HOST)

    # Validate h1 == h2
    assert np.array_equal(h1, h2)

    # Cleanup
    driver.mem_free_v2(dptr)
