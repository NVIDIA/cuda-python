# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral checks for the shared multiprocessing test helpers."""

import contextlib
import gc
import multiprocessing as mp
import pathlib

import pytest
from helpers import child_processes
from helpers.child_process_children import (
    _echo_once,
    _exit_failure,
    _exit_failure_with_connection,
    _exit_without_sending,
    _wait_forever,
    _wait_forever_with_connection,
    _write_arguments,
)

pytestmark = pytest.mark.thread_unsafe(
    reason="changes multiprocessing globals and counts process-wide file descriptors"
)


@pytest.fixture(autouse=True)
def _spawn_context():
    previous = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)
    child_processes.warmup_multiprocessing.cache_clear()
    try:
        yield
    finally:
        child_processes.warmup_multiprocessing.cache_clear()
        mp.set_start_method(previous, force=True)


@pytest.fixture
def processes(monkeypatch):
    original_process = mp.Process
    tracked = []

    def make_process(*args, **kwargs):
        process = original_process(*args, **kwargs)
        tracked.append(process)
        return process

    monkeypatch.setattr(mp, "Process", make_process)
    try:
        yield tracked
    finally:
        child_processes.kill_subprocesses(*tracked)
        for process in tracked:
            with contextlib.suppress(ValueError):
                process.close()


def _assert_closed(processes):
    assert processes
    for process in processes:
        with pytest.raises(ValueError):
            process.is_alive()


def _timeout_after_start(monkeypatch, ready):
    startup_timeout = child_processes.child_timeout_sec()

    def short_timeout():
        assert ready.wait(timeout=startup_timeout), "child did not reach its target"
        return 0.05

    monkeypatch.setattr(child_processes, "child_timeout_sec", short_timeout)


@pytest.mark.agent_authored(model="gpt-6")
def test_run_child_passes_arguments_and_closes_process(tmp_path, processes):
    output = tmp_path / "arguments.txt"
    child_processes.run_child(_write_arguments, output, 42, "payload", None)
    assert output.read_text() == repr((42, "payload", None))
    _assert_closed(processes)


@pytest.mark.agent_authored(model="gpt-6")
def test_run_child_reports_failed_exit_and_closes_process(processes):
    with pytest.raises(AssertionError):
        child_processes.run_child(_exit_failure)
    _assert_closed(processes)


@pytest.mark.agent_authored(model="gpt-6")
def test_run_child_kills_hung_child(monkeypatch, processes):
    ready = mp.Event()
    _timeout_after_start(monkeypatch, ready)
    with pytest.raises(AssertionError):
        child_processes.run_child(_wait_forever, ready)
    assert ready.is_set()
    _assert_closed(processes)


@pytest.mark.agent_authored(model="gpt-6")
def test_run_child_kills_child_when_join_is_interrupted(monkeypatch, processes):
    ready = mp.Event()
    _timeout_after_start(monkeypatch, ready)
    original_join = mp.process.BaseProcess.join

    def interrupted_join(process, timeout=None):
        if timeout is not None:
            raise InterruptedError("join interrupted")
        return original_join(process)

    monkeypatch.setattr(mp.process.BaseProcess, "join", interrupted_join)
    with pytest.raises(InterruptedError):
        child_processes.run_child(_wait_forever, ready)
    _assert_closed(processes)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_child_exporter_round_trips_messages_and_closes_process(processes):
    with child_processes.child_with_process(_echo_once) as (connection, process):
        connection.send({"payload": 42})
        assert child_processes.receive_with_timeout(connection) == {"payload": 42}
        assert process.pid is not None
    _assert_closed(processes)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_child_exporter_reports_failed_exit_and_closes_process(processes):
    with (
        pytest.raises(AssertionError, match="exited with code 7"),
        child_processes.child_exporter(_exit_failure_with_connection),
    ):
        pass
    _assert_closed(processes)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_receive_with_timeout_fails_and_kills_unresponsive_child(monkeypatch, processes):
    ready = mp.Event()
    _timeout_after_start(monkeypatch, ready)
    with (
        pytest.raises(AssertionError, match="did not respond"),
        child_processes.child_exporter(_wait_forever_with_connection, ready) as connection,
    ):
        child_processes.receive_with_timeout(connection)
    assert ready.is_set()
    _assert_closed(processes)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_receive_with_timeout_raises_eof_when_child_exits_without_sending(processes):
    with pytest.raises(EOFError), child_processes.child_exporter(_exit_without_sending) as connection:
        child_processes.receive_with_timeout(connection)
    _assert_closed(processes)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_child_exporter_kills_hung_child_at_join(monkeypatch, processes):
    ready = mp.Event()
    _timeout_after_start(monkeypatch, ready)
    with (
        pytest.raises(AssertionError, match="did not exit"),
        child_processes.child_exporter(_wait_forever_with_connection, ready),
    ):
        pass
    assert ready.is_set()
    _assert_closed(processes)


@pytest.mark.agent_authored(model="gpt-6")
def test_warmup_retries_failure_and_caches_success(monkeypatch, processes):
    noop = child_processes.noop
    monkeypatch.setattr(child_processes, "noop", _exit_failure)
    with pytest.raises(AssertionError):
        child_processes.warmup_multiprocessing()

    monkeypatch.setattr(child_processes, "noop", noop)
    child_processes.warmup_multiprocessing()

    monkeypatch.setattr(child_processes, "noop", _exit_failure)
    child_processes.warmup_multiprocessing()
    _assert_closed(processes)


@pytest.mark.skipif(not pathlib.Path("/proc/self/fd").is_dir(), reason="requires Linux file descriptor accounting")
@pytest.mark.agent_authored(model="gpt-6")
def test_repeated_warmup_and_run_child_leave_fd_count_stable(processes):
    child_processes.warmup_multiprocessing()
    gc.collect()
    initial_fds = child_processes.open_fds()
    for _ in range(3):
        child_processes.warmup_multiprocessing()
        child_processes.run_child(child_processes.noop, 42, "discarded", None)
    assert child_processes.open_fds() == initial_fds
    _assert_closed(processes)


@pytest.mark.agent_authored(model="gpt-6")
def test_subprocess_group_reports_and_kills_timed_out_child(processes):
    """A timed-out child is killed and returned without closing its Process early."""
    ready = mp.Event()
    process = mp.Process(target=_wait_forever, args=(ready,))
    with contextlib.ExitStack() as stack:
        child_processes.start_subprocesses(stack, process)
        assert ready.wait(timeout=child_processes.child_timeout_sec())
        assert child_processes.join_subprocesses(process, timeout=0.05) == [process]
        assert process.exitcode is not None
        assert process.exitcode != 0
        assert not process.is_alive()
    _assert_closed(processes)


@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.parametrize(
    "failure, exc_type, message",
    [
        pytest.param("second-start", RuntimeError, "second start failed", id="second-start"),
        pytest.param("body", ValueError, "parent body failed", id="body"),
        pytest.param("join-interrupted", InterruptedError, "join interrupted", id="join-interrupted"),
    ],
)
def test_subprocess_group_cleans_up_with_retained_traceback(monkeypatch, processes, failure, exc_type, message):
    """Startup, body and join failures close all child handles while their tracebacks survive."""
    child_processes.warmup_multiprocessing()
    initial_fds = child_processes.settled_open_fds() if pathlib.Path("/proc/self/fd").is_dir() else None
    ready = mp.Event()
    first = mp.Process(target=_wait_forever, args=(ready,))
    second = mp.Process(target=child_processes.noop)
    if failure == "second-start":

        def fail_start():
            assert ready.wait(timeout=child_processes.child_timeout_sec())
            raise RuntimeError("second start failed")

        monkeypatch.setattr(second, "start", fail_start)
    with contextlib.ExitStack() as stack:
        with pytest.raises(exc_type) as retained_error:
            child_processes.start_subprocesses(stack, first, second)
            assert ready.wait(timeout=child_processes.child_timeout_sec())
            if failure == "body":
                raise ValueError("parent body failed")
            original_join = mp.process.BaseProcess.join

            # Only bounded joins raise; kill_subprocesses' unbounded join() must
            # still reach the real implementation so the child is reaped.
            def interrupted_join(process, timeout=None):
                if timeout is not None:
                    raise InterruptedError("join interrupted")
                return original_join(process, timeout=timeout)

            monkeypatch.setattr(mp.process.BaseProcess, "join", interrupted_join)
            child_processes.join_subprocesses(first, second, timeout=0.05)
        if failure == "join-interrupted":
            assert not first.is_alive()
            assert not second.is_alive()
    assert str(retained_error.value) == message
    _assert_closed(processes)
    if initial_fds is not None:
        assert child_processes.open_fds() == initial_fds
