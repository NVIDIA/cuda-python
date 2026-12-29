# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory-safety and correctness tests for the wrappers around
CUDA_MEMCPY_BATCH_NODE_PARAMS_V1 / CUgraphNodeParams and similar embedded/batch
structs in ``cuda.bindings._v2.driver``.

These do not require a CUDA device: they exercise the wrapper objects (buffer
allocation, getters/setters, __dealloc__ ordering) without calling into the
driver. Tests that would crash use a fresh subprocess (via run_python_snippet)
so a crash is reported as a failed assertion instead of taking down the whole
pytest run.

In ``_v2`` the pointer members of these structs (``dsts``, ``srcs``, ``sizes``,
``attrs`` and ``attrs_idxs``) are plain ``int`` addresses of memory that the
caller owns, so the wrappers never allocate, copy or free it. The legacy
``set_dsts_srcs`` helper and its ownership rules do not exist.
"""

import pytest
from cuda_python_test_helpers.subprocess_runner import run_python_snippet

from cuda.bindings._v2 import driver


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_embedded_batch_member_survives_parent_deletion():
    """Deleting a GraphNodeParams whose embedded memcpy_batch was populated
    must not crash: the parent releases its cached member wrapper before
    freeing its own buffer."""
    result = run_python_snippet(
        """
import gc
from cuda.bindings._v2 import driver

params = driver.GraphNodeParams()
params.memcpy_batch.count = 3
params.memcpy_batch.dsts = 0x1000
del params
gc.collect()
print("ok")
"""
    )
    assert result.stdout.strip() == "ok"


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_pointer_members_are_plain_int_addresses():
    batch = driver.MemcpyBatchNodeParamsV1()
    assert batch.dsts == 0
    assert batch.srcs == 0
    for name in ("dsts", "srcs", "sizes", "attrs", "attrs_idxs"):
        setattr(batch, name, 0x1000)
        value = getattr(batch, name)
        assert type(value) is int
        assert value == 0x1000


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_dsts_and_srcs_are_set_independently_of_count():
    # Nothing is allocated or measured: dsts, srcs and count are independent plain fields.
    batch = driver.MemcpyBatchNodeParamsV1()
    batch.dsts = 0x2000
    assert batch.srcs == 0
    assert batch.count == 0
    batch.srcs = 0x3000
    batch.count = 5
    assert (batch.dsts, batch.srcs, batch.count) == (0x2000, 0x3000, 5)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize("value", [None, [1, 2, 3], "0x1000"])
def test_pointer_members_reject_non_addresses(value):
    batch = driver.MemcpyBatchNodeParamsV1()
    with pytest.raises(TypeError):
        batch.dsts = value
    assert batch.dsts == 0


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_memcpy_batch_assignment_copies_the_struct_bytes():
    """params.memcpy_batch = batch copies batch's bytes: the address fields are
    copied as-is, and later changes to batch do not reach params."""
    params = driver.GraphNodeParams()
    batch = driver.MemcpyBatchNodeParamsV1()
    batch.count = 3
    batch.dsts = 0x4000
    batch.srcs = 0x5000
    params.memcpy_batch = batch
    batch.dsts = 0x6000
    assert params.memcpy_batch.count == 3
    assert params.memcpy_batch.dsts == 0x4000
    assert params.memcpy_batch.srcs == 0x5000


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_member_reads_public_fields_of_aliased_memory():
    """A second wrapper around the same address reads the same fields."""
    batch = driver.MemcpyBatchNodeParamsV1()
    batch.count = 3
    batch.dsts = 0x7000

    aliased = driver.MemcpyBatchNodeParamsV1.from_ptr(batch.ptr)
    assert aliased.count == 3
    assert aliased.dsts == 0x7000


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_attrs_and_num_attrs_are_independent_fields():
    batch = driver.MemcpyBatchNodeParamsV1()
    batch.num_attrs = 2
    batch.attrs = 0x8000
    aliased = driver.MemcpyBatchNodeParamsV1.from_ptr(batch.ptr)
    assert aliased.num_attrs == 2
    assert aliased.attrs == 0x8000
