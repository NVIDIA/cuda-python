# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for tests that spawn ``multiprocessing.Process`` children.

These exist primarily to defend IPC tests against a class of CI hang where a
child process spawns too slowly and the parent does not implement proper guards
for that (see issue #2004). Without intervention, a zombie child holds an IPC
memory handle and blocks the parent's ``mr.close()`` in fixture teardown,
leading to deadlock and wedging the test runner for hours.
"""

import contextlib
import functools
import gc
import multiprocessing as mp
import multiprocessing.process
import os
import weakref
from io import BytesIO
from multiprocessing import resource_sharer

from cuda_python_test_helpers import under_compute_sanitizer

CHILD_TIMEOUT_SEC_DEFAULT = 30
CHILD_TIMEOUT_SEC_SANITIZER = 120


def child_timeout_sec() -> int:
    """Return the per-process join/wait timeout for IPC-style tests.

    Compute-sanitizer significantly slows process startup and CUDA context
    teardown, so we use a larger budget when it is active.
    """
    return CHILD_TIMEOUT_SEC_SANITIZER if under_compute_sanitizer() else CHILD_TIMEOUT_SEC_DEFAULT


# Evaluated at import; call child_timeout_sec() where a test monkeypatches it.
CHILD_TIMEOUT_SEC = child_timeout_sec()


def kill_subprocesses(*processes):
    """Kill any of the given Process objects that are still alive.

    Returns the list of processes that were killed (i.e. that were still alive
    when the call was made). Callers should ``assert not survivors`` to convert
    a non-empty return value into a clean test failure. For the usual bounded
    join-and-cleanup pattern, use :func:`join_subprocesses`, e.g.::

        survivors = join_subprocesses(proc_a, proc_b)
        assert not survivors, f"timed out waiting on: {[p.name for p in survivors]}"
        assert proc_a.exitcode == 0
        assert proc_b.exitcode == 0

    Killing survivors before the subsequent asserts prevents a zombie child
    from holding IPC handles past the test body and blocking fixture
    teardown.
    """
    killed = []
    for proc in processes:
        try:
            alive = proc.is_alive()
        except (ValueError, AssertionError):
            # is_alive() raises if the Process was never started or has
            # already been closed; nothing to clean up.
            continue
        if not alive:
            continue
        with contextlib.suppress(ValueError, AssertionError):
            proc.kill()
            proc.join()
        killed.append(proc)
    return killed


def start_subprocesses(children, *processes):
    """Register group cleanup before starting any process."""
    for process in processes:
        children.callback(process.close)
    children.callback(kill_subprocesses, *processes)
    for process in processes:
        process.start()


def join_subprocesses(*processes, timeout=None):
    """Join each process with a per-process timeout, then kill any still alive.

    Return the processes killed during cleanup. The timeout applies only to
    the initial joins; cleanup has no timeout.
    """
    if timeout is None:
        timeout = child_timeout_sec()
    try:
        for process in processes:
            process.join(timeout=timeout)
    finally:
        survivors = kill_subprocesses(*processes)
    return survivors


def run_child(target, *args):
    """Run ``target(*args)`` in a child, killing it on timeout or interrupted join.

    Fail unless the child exits successfully. Close the Process object before
    returning so its handles cannot affect file-descriptor leak checks.
    """
    with contextlib.closing(mp.Process(target=target, args=args)) as process:
        try:
            process.start()
            process.join(timeout=child_timeout_sec())
        finally:
            survivors = kill_subprocesses(process)
        assert not survivors, "child did not exit within timeout"
        assert process.exitcode == 0, f"child exited with {process.exitcode}"


@contextlib.contextmanager
def ipc_send_scope():
    """Serialize IPC messages synchronously and close unclaimed FD duplicates on exit.

    Exit this scope after stopping receivers, before closing the exported buffers.
    Each scope owns its sharer, so cleanup cannot discard another test's transfers.
    """
    sharer = resource_sharer._ResourceSharer()

    class Pickler(mp.reduction.ForkingPickler):
        def reducer_override(self, obj):
            if hasattr(resource_sharer, "DupFd") and isinstance(obj, resource_sharer.DupFd):
                owner = resource_sharer._resource_sharer
                if obj._id[0] == owner._address:
                    # Keep cuda.core's native reducers. Before publishing the token,
                    # move only this FD registration to the scope's own server.
                    with owner._lock:
                        send, close = owner._cache.pop(obj._id[1])
                    try:
                        obj._id = sharer.register(send, close)
                    except BaseException:
                        close()
                        raise
            return NotImplemented

    def send(connection, obj):
        with BytesIO() as data:
            Pickler(data).dump(obj)
            connection.send_bytes(data.getvalue())

    try:
        yield send
    finally:
        sharer.stop()


def receive_with_timeout(connection, *, raw=False):
    """Receive a pipe message or fail when its timeout expires."""
    assert connection.poll(child_timeout_sec()), "peer process did not respond before the timeout"
    return connection.recv_bytes() if raw else connection.recv()


@contextlib.contextmanager
def child_with_process(target, *args):
    """Run ``target(connection, *args)`` in a child, yielding ``(parent_connection, process)``.

    Leaving the block joins the child and requires a successful exit. On
    failure or timeout the child is killed first, so it cannot hold IPC
    handles past the test body.
    """
    parent, child = mp.Pipe()
    process = mp.Process(target=target, args=(child, *args))
    try:
        process.start()
        child.close()
        yield parent, process
        process.join(timeout=child_timeout_sec())
    finally:
        survivors = kill_subprocesses(process)
        exitcode = process.exitcode
        parent.close()
        child.close()
        process.close()
    assert not survivors, "child did not exit before the timeout"
    assert exitcode == 0, f"child exited with code {exitcode}"


@contextlib.contextmanager
def child_exporter(target, *args):
    """Like :func:`child_with_process`, yielding only the parent's end of the pipe."""
    with child_with_process(target, *args) as (parent, _process):
        yield parent


def noop(*args):
    """A picklable child target that accepts and discards any arguments."""


def child_main_bad():
    """A picklable child target that fails when passed arguments."""


def close_argument(buffer):
    """A picklable child target that closes the (unpickled) buffer it was given."""
    buffer.close()


@functools.cache
def warmup_multiprocessing():
    """Start spawn's persistent resource-tracker pipe before counting open FDs.

    Cache only a successful warmup; the pipe outlives individual Process objects.
    """
    assert mp.get_start_method() == "spawn"
    run_child(noop)


@contextlib.contextmanager
def track_child_processes():
    """Context manager that kills any ``multiprocessing.Process`` children still
    alive at exit.

    Patches ``multiprocessing.process.BaseProcess.__init__`` to record every
    ``Process`` instance constructed inside the ``with`` block. This covers
    the delegating ``mp.Process`` class as well as direct ``SpawnProcess`` /
    ``ForkProcess`` instances (including those created by ``mp.Pool``), since
    all of them inherit from ``BaseProcess``. On exit, any tracked process
    that is still alive is killed and joined.

    This protects fixture teardown (e.g. ``ipc_memory_resource``'s
    ``mr.close()``) from blocking on IPC handles held by a stuck child --
    see issue #2004.
    """
    tracked = weakref.WeakSet()
    base = multiprocessing.process.BaseProcess
    original_init = base.__init__

    def tracking_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        tracked.add(self)

    base.__init__ = tracking_init
    try:
        yield
    finally:
        base.__init__ = original_init
        for proc in list(tracked):
            # is_alive() / kill() raise ValueError if the Process was never
            # started or has already been closed; nothing to clean up in that
            # case.
            with contextlib.suppress(ValueError):
                if proc.is_alive():
                    proc.kill()
                    proc.join()


def open_fds():
    return len(os.listdir("/proc/self/fd"))


def settled_open_fds():
    """The open file descriptor count after a garbage collection.

    Objects left by earlier tests may still hold file descriptors (child
    pipes, queues, descriptors), and ``init_cuda`` no longer collects at
    every teardown. Collecting here keeps a baseline stable against a
    collection that the test itself triggers later.
    """
    gc.collect()
    return open_fds()
