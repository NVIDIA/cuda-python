# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.child_processes import run_child
from helpers.primary_context_children import (
    _concurrent_primary_retains_child,
    _lookup_default_stream_event,
    _lookup_foreign_stream_context,
    _primary_context_across_threads_child,
    _use_context,
    _use_event,
)

import cuda.core
from cuda.core import Device


def test_context_init_disabled():
    with pytest.raises(RuntimeError, match=r"^Context objects cannot be instantiated directly\."):
        cuda.core._context.Context()  # Ensure back door is locked.


# ============================================================================
# Context Equality Tests
# ============================================================================


def test_context_equality_same_context(init_cuda):
    """Contexts from same device should be equal."""
    device = Device()

    s1 = device.create_stream()
    s2 = device.create_stream()

    ctx1 = s1.context
    ctx2 = s2.context

    # Same device, should have same context
    assert ctx1 == ctx2, "Streams on same device should share context"


def test_context_equality_reflexive(init_cuda):
    """Context should equal itself (reflexive property)."""
    device = Device()
    stream = device.create_stream()
    context = stream.context

    assert context == context, "Context should equal itself"


def test_context_type_safety(init_cuda):
    """Comparing Context with wrong type should return False."""
    device = Device()
    context = device.create_stream().context

    assert (context == "not a context") is False
    assert (context == 123) is False
    assert (context is None) is False


# ============================================================================
# Context Hash Tests
# ============================================================================


def test_context_hash_consistency(init_cuda):
    """Hash of same Context object should be consistent."""
    device = Device()
    stream = device.create_stream()
    context = stream.context

    hash1 = hash(context)
    hash2 = hash(context)
    assert hash1 == hash2, "Hash should be consistent for same object"


def test_context_hash_equality(init_cuda):
    """Contexts from same device should hash equal."""
    device = Device()

    s1 = device.create_stream()
    s2 = device.create_stream()

    ctx1 = s1.context
    ctx2 = s2.context

    # Same device, should have same context
    assert ctx1 == ctx2, "Streams on same device should share context"
    assert hash(ctx1) == hash(ctx2), "Same context should hash equal"


def test_context_dict_key(init_cuda):
    """Contexts should be usable as dictionary keys."""
    device = Device()
    stream = device.create_stream()
    context = stream.context

    ctx_cache = {context: "context_data"}
    assert ctx_cache[context] == "context_data"


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_close_current_primary_context(init_cuda):
    """Closing the current primary context leaves it current and usable."""
    device = init_cuda
    context = device.context
    context.close()
    assert context.is_closed
    assert not device.context.is_closed
    assert not device.context.is_green
    device.create_stream().sync()


# ============================================================================
# Primary-context lifetime across threads (#3533)
# ============================================================================

# Thread A retains the primary context, then thread B retains it too and exits.
# Thread A then resolves a Context through the current-context path, and the
# main thread uses that object once both threads are gone. Each test runs in a
# fresh child process, so nothing else holds a retain of the primary context:
# the pytest process does, through fixtures, which would hide the bug.
#
# Thread.join() can return before a thread's C++ thread_local destructors run,
# so the child waits a fixed second after each join.
#
# The child functions live in helpers/primary_context_children.py so that
# multiprocessing.spawn can import them regardless of the working directory
# (see the module docstring there for the full explanation).


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize(
    ("lookup", "use"),
    [
        pytest.param(_lookup_foreign_stream_context, _use_context, id="foreign-stream-context"),
        pytest.param(_lookup_default_stream_event, _use_event, id="default-stream-event"),
    ],
)
def test_primary_context_survives_thread_exit(init_cuda, lookup, use):
    """A Context resolved through the current-context path keeps the primary context alive after other threads exit."""
    run_child(_primary_context_across_threads_child, init_cuda.device_id, lookup, use)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_concurrent_set_current_keeps_primary_active_after_threads_exit(init_cuda):
    """After concurrent Device.set_current() calls, a held Context keeps the primary context active."""
    run_child(_concurrent_primary_retains_child, init_cuda.device_id)
