# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import threading

import pytest


def timed_join_can_hang(version_info=None, platform=None, implementation=None):
    """Return whether ``Thread.join(timeout)`` can wait until the thread exits.

    CPython 3.13.0 through 3.14.10 and 3.15.0 through 3.15.2 have
    python/cpython#161712: ``Thread.join(timeout)`` reads the clock twice when
    it recomputes the time left, so the time left can become negative. On
    Windows a negative wait means no timeout, so the join waits until the thread
    exits. 3.14.11 and 3.15.3 fix it, and 3.13 gets no fix. Python 3.12 and
    older have different join code. On other platforms the wait ends at an
    absolute deadline, so the time left cannot become negative.
    """
    if version_info is None:
        version_info = sys.version_info
    if platform is None:
        platform = sys.platform
    if implementation is None:
        implementation = sys.implementation.name
    if implementation != "cpython" or platform != "win32":
        return False
    version = tuple(version_info[:3])
    return (3, 13, 0) <= version < (3, 14, 11) or (3, 15, 0) <= version < (3, 15, 3)


# For tests that need join(timeout) to return while the thread is still running.
skip_if_timed_join_can_hang = pytest.mark.skipif(
    timed_join_can_hang(),
    reason="Thread.join(timeout) can wait until the thread exits (python/cpython#161712)",
)


def run_in_threads(targets, *, barrier=None, timeout=None):
    """Run each callable in ``targets`` on its own thread, and re-raise the first failure.

    An exception in a thread would otherwise only end that thread. A thread that
    raises aborts ``barrier``, if given, so the threads waiting at it raise
    ``threading.BrokenBarrierError`` instead of blocking forever; the original
    exception is re-raised, not the broken barrier. If starting a thread fails,
    the barrier is aborted the same way. Every started thread is joined (up to
    ``timeout``) before this returns or raises.

    With ``timeout``, each join waits at most that many seconds, and a thread
    still running afterwards (for example a deadlocked one) raises
    ``TimeoutError``, also when another thread failed; the failure is its
    ``__cause__``. Such a thread cannot be stopped, so callers must not
    release anything it may still be using. The barrier is aborted first, so a
    thread waiting at it (or reaching it later) raises
    ``threading.BrokenBarrierError`` and exits instead of blocking until the
    interpreter shuts down. It does not run the code after its wait.
    """
    errors = []

    def run(target):
        try:
            target()
        # pytest.fail and pytest.skip raise BaseException subclasses.
        except BaseException as e:
            errors.append(e)
            if barrier is not None:
                barrier.abort()

    threads = [threading.Thread(target=run, args=(target,)) for target in targets]
    started = []
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
    except BaseException:
        if barrier is not None:
            barrier.abort()
        raise
    finally:
        for thread in started:
            thread.join(timeout)
    # Check liveness before reading ``errors``: a thread that has exited has already recorded its failure.
    running = [thread.name for thread in started if thread.is_alive()]
    failure = (
        next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0]) if errors else None
    )
    if running:
        if barrier is not None:
            barrier.abort()
        raise TimeoutError(f"threads still running after {timeout} s: {running}") from failure
    if failure is not None:
        raise failure


def try_create_condition(g, default_value=1):
    """Create a GraphCondition on graph *g*, skipping the test if unsupported."""
    from cuda.core._utils.cuda_utils import CUDAError

    try:
        return g.create_condition(default_value=default_value)
    except CUDAError:
        pytest.skip("Conditional nodes not supported (requires CC >= 9.0)")


class StreamWrapper:
    """
    A wrapper around Stream for testing IsStreamType conversions.
    """

    def __init__(self, stream):
        self._stream = stream

    def __cuda_stream__(self):
        return self._stream.__cuda_stream__()
