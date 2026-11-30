# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
import multiprocessing as mp
import platform

try:
    import psutil
except ImportError:
    HAVE_PSUTIL = False
else:
    HAVE_PSUTIL = True
import pytest
from helpers.child_processes import child_timeout_sec, kill_subprocesses, noop, run_child, warmup_multiprocessing

CHILD_TIMEOUT_SEC = child_timeout_sec()
NBYTES = 64

USING_FDS = platform.system() == "Linux"
skip_if_unrunnable = pytest.mark.skipif(
    not USING_FDS or not HAVE_PSUTIL, reason="mempool allocation handle is not using fds or psutil is unavailable"
)

pytestmark = pytest.mark.thread_unsafe(reason="Tests number of fds which is shared.")


@pytest.mark.flaky(reruns=2)
@skip_if_unrunnable
def test_alloc_handle(ipc_pool_memory_resource):
    """Check for fd leaks in allocation_handle."""
    mr = ipc_pool_memory_resource
    with CheckFDLeaks():
        [mr.allocation_handle for _ in range(10)]


def exec_success(obj, number=1):
    """Successfully run a child process."""
    for _ in range(number):
        run_child(noop, obj)


def exec_launch_failure(obj, number=1):
    """
    Unsuccessfully try to launch a child process. This fails after
    the child starts.
    """
    for _ in range(number):
        process = mp.Process(target=child_main_bad, args=(obj,))
        process.start()
        process.join(timeout=CHILD_TIMEOUT_SEC)
        survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode != 0


def child_main_bad():
    """Fails when passed arguments."""


def exec_reduce_failure(obj, number=1):
    """
    Unsuccessfully try to launch a child process. This fails before
    the child starts but after the resource-owning object is serialized.
    """
    for _ in range(number):
        fails_to_reduce = Irreducible()
        with contextlib.suppress(RuntimeError):
            mp.Process(target=noop, args=(obj, fails_to_reduce)).start()


class Irreducible:
    """A class that cannot be serialized."""

    def __reduce__(self):
        raise RuntimeError("Irreducible")


def _get_mr(mr, _stream):
    return mr


def _get_buffer(mr, stream):
    return mr.allocate(NBYTES, stream=stream)


def _get_buffer_desc(mr, stream):
    return mr.allocate(NBYTES, stream=stream).ipc_descriptor


LAUNCHERS = [exec_success, exec_launch_failure, exec_reduce_failure]


def _check_pass_object(device, mr, launcher, getobject):
    stream = device.default_stream
    with CheckFDLeaks():
        obj = getobject(mr, stream)
        stream.sync()
        try:
            launcher(obj, number=2)
        finally:
            del obj


@pytest.mark.flaky(reruns=2)
@skip_if_unrunnable
@pytest.mark.parametrize(
    "getobject",
    [_get_mr, _get_buffer, _get_buffer_desc],
    ids=["mr", "buffer", "buffer_desc"],
)
@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_pass_object(ipc_device, ipc_memory_resource, launcher, getobject):
    """Check for fd leaks when an object is sent as a subprocess argument."""
    _check_pass_object(ipc_device, ipc_memory_resource, launcher, getobject)


@pytest.mark.flaky(reruns=2)
@skip_if_unrunnable
@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_pass_alloc_handle(ipc_device, ipc_pool_memory_resource, launcher):
    """Check for fd leaks when an allocation handle is sent as a subprocess argument."""
    _check_pass_object(ipc_device, ipc_pool_memory_resource, launcher, lambda mr, _stream: mr.allocation_handle)


class CheckFDLeaks:
    """
    Context manager to check for file descriptor leaks.
    Ensures the number of open file descriptors is the same before and after the block.
    """

    def __init__(self):
        self.process = psutil.Process()

    def __enter__(self):
        warmup_multiprocessing()
        gc.collect()
        self.initial_fds = self.process.num_fds()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Only the success path is checked: a failing block has already
        # reported its own error, and its cleanup may legitimately be partial.
        if exc_type is None:
            gc.collect()
            final_fds = self.process.num_fds()
            assert final_fds == self.initial_fds, f"file descriptors leaked: {self.initial_fds} -> {final_fds}"
        return False
