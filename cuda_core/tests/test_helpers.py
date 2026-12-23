# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import sys
import threading
import time
import types
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from helpers.buffers import PatternGen, compare_equal_buffers, make_scratch_buffer, thread_unsafe_on_windows
from helpers.contexts import current_context_handle, no_current_context
from helpers.latch import LatchKernel, hold_stream
from helpers.logging import TimestampedLogger
from helpers.memory import create_managed_memory_resource_or_skip
from helpers.misc import run_in_threads, skip_if_timed_join_can_hang, timed_join_can_hang
from helpers.oom_diagnostics import (
    DEFAULT_FILENAME,
    OOM_MARKER,
    OomDiagnosticsRecorder,
    ProbeSnapshot,
    classify,
    probe_basics,
    record_if_oom,
    report_terminal_summary,
    run_probe,
)
from helpers.oom_diagnostics import _round_up as oom_round_up  # white-box test of the alignment guard
from helpers.oom_diagnostics import artifact_path as oom_artifact_path

from cuda.core import Device
from cuda_python_test_helpers import under_compute_sanitizer

ENABLE_LOGGING = False  # Set True for test debugging and development
NBYTES = 64


@pytest.mark.skipif(Device().compute_capability.major < 7, reason="__nanosleep is only available starting Volta (sm70)")
@pytest.mark.thread_unsafe(reason="requires a barrier wait to avoid overlapping pinned latch allocations")
def test_latchkernel(init_cuda):
    """Test LatchKernel."""
    log = TimestampedLogger(enabled=ENABLE_LOGGING)
    log("begin")
    device = init_cuda
    target = make_scratch_buffer(device, 0, NBYTES)
    zeros = make_scratch_buffer(device, 0, NBYTES)
    ones = make_scratch_buffer(device, 1, NBYTES)
    # The timeout outlasts the 1 s sleep below, yet fails a stalled host call fast.
    with closing(device.create_stream()) as stream, closing(LatchKernel(device, timeout_sec=10)) as latch:
        log("launching latch kernel")
        with hold_stream(latch, stream):
            log("launching copy (0->1) kernel")
            target.copy_from(ones, stream=stream)
            # The sleep gives a broken latch time to let the copy through.
            log("going to sleep")
            time.sleep(1)
            if device.properties.concurrent_managed_access:
                # Host access to managed memory while a kernel is active is unsafe on
                # devices without concurrent managed access.
                log("checking target == 0")
                assert compare_equal_buffers(target, zeros)
            log("releasing latch and syncing")
    log("checking target == 1")
    assert compare_equal_buffers(target, ones)
    log("done")


@pytest.mark.skipif(Device().compute_capability.major < 7, reason="__nanosleep is only available starting Volta (sm70)")
@pytest.mark.thread_unsafe(reason="requires a barrier wait to avoid overlapping pinned latch allocations")
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_latchkernel_reports_timeout(init_cuda):
    """A latch that is never released ends by timeout and reports it; relaunching clears the report."""
    device = init_cuda
    with closing(device.create_stream()) as stream, closing(LatchKernel(device, timeout_sec=0.1)) as latch:
        latch.launch(stream)
        stream.sync()
        assert latch.timed_out

        latch.launch(stream)
        latch.release()
        stream.sync()
        assert not latch.timed_out


@pytest.mark.skipif(
    under_compute_sanitizer(),
    reason="Too slow under compute-sanitizer (UVM-heavy test).",
)
@thread_unsafe_on_windows
def test_patterngen_seeds():
    """Test PatternGen with seed argument."""
    device = Device()
    device.set_current()
    buffer = make_scratch_buffer(device, 0, NBYTES)
    stream = device.default_stream

    # All seeds are pairwise different.
    # We test a sampling of values because exhaustive testing is too slow,
    # especially on Windows. See https://github.com/NVIDIA/cuda-python/issues/1455
    pgen = PatternGen(device, NBYTES, stream=stream)
    for i in (ii for ii in range(256) if ii < 5 or ii % 17 == 0):
        pgen.fill_buffer(buffer, seed=i)
        pgen.verify_buffer(buffer, seed=i)
        for j in (jj for jj in range(i + 1, 256) if jj < 5 or jj % 19 == 0):
            with pytest.raises(AssertionError):
                pgen.verify_buffer(buffer, seed=j)


@thread_unsafe_on_windows
def test_patterngen_values():
    """Test PatternGen with value argument, also compare_equal_buffers."""
    device = Device()
    device.set_current()
    ones = make_scratch_buffer(device, 1, NBYTES)
    twos = make_scratch_buffer(device, 2, NBYTES)
    assert compare_equal_buffers(ones, ones)
    assert not compare_equal_buffers(ones, twos)
    pgen = PatternGen(device, NBYTES, stream=device.default_stream)
    pgen.verify_buffer(ones, value=1)
    pgen.verify_buffer(twos, value=2)


# helpers.oom_diagnostics (issue #2381): a pytest harness plus an OOM reason
# checker that tells host virtual-address exhaustion apart from physical
# device memory exhaustion. Both halves are non-trivial infrastructure (see
# discussion on #2471), so they get tests. The harness and classifier tests
# below never touch the driver: they inject a `ProbeSnapshot` (or none of the
# recorder needs one at all) so a broken assertion here can't be the thing
# that materializes a session's first ~2x-device-memory pool reservation.
# Only test_oom_diagnostics_probe_basics_is_live_and_cheap talks to the
# driver, and only through the side-effect-free prefix of the checker.


def _fake_report(failed):
    return types.SimpleNamespace(failed=failed)


def _fake_call(exc_text, when="call"):
    excinfo = None if exc_text is None else types.SimpleNamespace(value=RuntimeError(exc_text))
    return types.SimpleNamespace(excinfo=excinfo, when=when)


def _fake_item(rootpath, nodeid="tests/test_x.py::test_a", xmlpath=None):
    # get_plugin returns None so record_if_oom skips the terminal write.
    config = types.SimpleNamespace(
        rootpath=rootpath,
        option=types.SimpleNamespace(xmlpath=xmlpath),
        invocation_params=types.SimpleNamespace(dir=Path(rootpath)),
        pluginmanager=types.SimpleNamespace(get_plugin=lambda _: None),
    )
    return types.SimpleNamespace(nodeid=nodeid, config=config)


# Injected snapshots, so harness tests never depend on -- or need to fake --
# driver call results. Without a context, capture emits only a note.
_NO_CONTEXT_SNAPSHOT = ProbeSnapshot(has_context=False)
# The smallest snapshot that counts as probed; its probe log stops at "VMM unsupported".
_PROBED_SNAPSHOT = ProbeSnapshot(has_context=True, mem_free=1 << 30, mem_total=1 << 30, small_alloc_ok=True)
_JUNIT_ARTIFACT = "junit-core-oom-diagnostics.txt"


@pytest.mark.agent_authored(model="claude-sonnet-5")
@pytest.mark.parametrize(
    ("failed", "exc_text", "should_capture"),
    [
        (True, f"boom {OOM_MARKER}", True),
        (True, "CUDA_ERROR_INVALID_CONTEXT", False),
        (False, f"boom {OOM_MARKER}", False),
        (True, None, False),
    ],
)
def test_oom_diagnostics_fire_only_on_a_failing_oom(tmp_path, failed, exc_text, should_capture):
    recorder = OomDiagnosticsRecorder()
    result = record_if_oom(
        _fake_item(tmp_path),
        _fake_call(exc_text),
        _fake_report(failed),
        recorder=recorder,
        snapshot=_PROBED_SNAPSHOT,
    )

    assert (result is not None) == should_capture
    assert recorder.captured == should_capture


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_oom_diagnostics_write_an_artifact_naming_the_failing_test(tmp_path, monkeypatch):
    # Omitting `recorder` also pins the call signature conftest.py relies on.
    # Patching the singleton keeps this from latching diagnostics for the run.
    recorder = OomDiagnosticsRecorder()
    monkeypatch.setattr("helpers.oom_diagnostics._default_recorder", recorder)

    text = record_if_oom(
        _fake_item(tmp_path, nodeid="tests/test_x.py::test_first"),
        _fake_call(f"boom {OOM_MARKER}"),
        _fake_report(True),
        snapshot=_PROBED_SNAPSHOT,
    )

    written = (tmp_path / DEFAULT_FILENAME).read_text(encoding="utf-8")
    assert "tests/test_x.py::test_first" in written
    assert OOM_MARKER in written
    assert "tests/test_x.py::test_first" in text


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_oom_diagnostics_summary_points_at_the_artifact(tmp_path):
    # The report is emitted beside the failing test, thousands of lines above
    # the summary; without this line the artifact is effectively invisible.
    recorder = OomDiagnosticsRecorder()
    lines = []
    reporter = types.SimpleNamespace(write_sep=lambda *_, **__: None, write_line=lines.append)

    assert report_terminal_summary(reporter, recorder=recorder) is None
    assert lines == []

    recorder.capture(
        "tests/test_x.py::test_first", "call", OOM_MARKER, tmp_path / DEFAULT_FILENAME, snapshot=_PROBED_SNAPSHOT
    )
    emitted = report_terminal_summary(reporter, recorder=recorder)

    assert "tests/test_x.py::test_first" in emitted
    assert str(tmp_path) in emitted
    assert emitted in lines


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_oom_diagnostics_latch_to_the_first_oom(tmp_path):
    # A failing run produces ~190 OOMs; capturing each would bury the log.
    recorder = OomDiagnosticsRecorder()
    path = tmp_path / DEFAULT_FILENAME
    assert recorder.capture("first", "call", OOM_MARKER, path, snapshot=_PROBED_SNAPSHOT) is not None
    assert recorder.captured
    assert recorder.capture("second", "call", OOM_MARKER, path, snapshot=_PROBED_SNAPSHOT) is None

    assert "first" in path.read_text(encoding="utf-8")


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_oom_diagnostics_oom_without_context_gets_a_note_and_waits(tmp_path):
    # The first OOM often comes from a teardown, after init_cuda popped the context.
    recorder = OomDiagnosticsRecorder()
    path = tmp_path / DEFAULT_FILENAME
    note = recorder.capture("first", "teardown", OOM_MARKER, path, snapshot=_NO_CONTEXT_SNAPSHOT)
    assert "teardown of first" in note
    assert not recorder.captured
    assert not path.exists()
    assert recorder.capture("second", "setup", OOM_MARKER, path, snapshot=_NO_CONTEXT_SNAPSHOT) is None

    text = recorder.capture("third", "call", OOM_MARKER, path, snapshot=_PROBED_SNAPSHOT)
    assert "first OOM: first" in text
    assert recorder.captured
    assert "test:      third" in path.read_text(encoding="utf-8")

    reporter = types.SimpleNamespace(write_sep=lambda *_, **__: None, write_line=lambda _: None)
    assert "first CUDA OOM at first; probed CUDA OOM at third" in report_terminal_summary(reporter, recorder=recorder)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_oom_diagnostics_summary_when_no_oom_could_be_probed(tmp_path):
    recorder = OomDiagnosticsRecorder()
    recorder.capture("first", "teardown", OOM_MARKER, tmp_path / DEFAULT_FILENAME, snapshot=_NO_CONTEXT_SNAPSHOT)
    reporter = types.SimpleNamespace(write_sep=lambda *_, **__: None, write_line=lambda _: None)

    assert "none was probed" in report_terminal_summary(reporter, recorder=recorder)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_oom_diagnostics_artifact_lands_beside_the_junit_file(tmp_path, monkeypatch):
    # CI uploads only the JUnit directory, which may not exist yet if the run
    # crashes before pytest writes the JUnit file.
    recorder = OomDiagnosticsRecorder()
    monkeypatch.setattr("helpers.oom_diagnostics._default_recorder", recorder)
    junit_dir = tmp_path / "test-results"

    record_if_oom(
        _fake_item(tmp_path / "rootdir", xmlpath=str(junit_dir / "junit-core.xml")),
        _fake_call(f"boom {OOM_MARKER}"),
        _fake_report(True),
        snapshot=_PROBED_SNAPSHOT,
    )

    assert recorder.artifact_path == junit_dir / _JUNIT_ARTIFACT
    assert OOM_MARKER in recorder.artifact_path.read_text(encoding="utf-8")


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_oom_diagnostics_relative_junit_path_is_anchored_at_the_invocation_dir(tmp_path, monkeypatch):
    # A test may have changed directory by the time an OOM is captured.
    invocation = tmp_path / "invocation"
    elsewhere = tmp_path / "elsewhere"
    invocation.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    item = _fake_item(invocation, xmlpath=str(Path("test-results", "junit-core.xml")))

    assert oom_artifact_path(item.config) == invocation / "test-results" / _JUNIT_ARTIFACT


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_oom_diagnostics_artifact_is_named_after_the_junit_file(tmp_path):
    # tests/ and tests/cython run as separate pytest processes into one directory.
    results = tmp_path / "test-results"
    core = _fake_item(tmp_path, xmlpath=str(results / "junit-core.xml"))
    cython = _fake_item(tmp_path, xmlpath=str(results / "junit-core-cython.xml"))

    assert oom_artifact_path(core.config) == results / _JUNIT_ARTIFACT
    assert oom_artifact_path(cython.config) == results / "junit-core-cython-oom-diagnostics.txt"
    assert oom_artifact_path(_fake_item(tmp_path).config) == tmp_path / DEFAULT_FILENAME


def _deny_mkdir(self, *args, **kwargs):
    raise PermissionError(13, "Permission denied", str(self))


_CHMOD_CANNOT_DENY_TRAVERSAL = sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0)


@pytest.mark.known_to_never_run_in_ci(
    reason="CI runs Linux tests as root and chmod cannot deny traversal on Windows", cases=["untraversable_dir"]
)
@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            "untraversable_dir",
            marks=pytest.mark.skipif(_CHMOD_CANNOT_DENY_TRAVERSAL, reason="chmod cannot deny traversal here"),
        ),
        "parent_is_a_file",
        "permission_denied",
    ],
)
def test_oom_diagnostics_unusable_artifact_directory_keeps_the_report(tmp_path, monkeypatch, failure):
    # The capture runs inside pytest_runtest_makereport, where an escaping
    # OSError becomes an INTERNALERROR and the report is lost.
    locked = None
    if failure == "untraversable_dir":
        locked = tmp_path / "locked"
        (locked / "test-results").mkdir(parents=True)
        locked.chmod(0)
        bad_dir = locked / "test-results"
    elif failure == "parent_is_a_file":
        blocker = tmp_path / "blocker"
        blocker.write_text("")
        bad_dir = blocker / "test-results"
    else:
        bad_dir = tmp_path / "test-results"
        monkeypatch.setattr(Path, "mkdir", _deny_mkdir)
    recorder = OomDiagnosticsRecorder()
    path = bad_dir / DEFAULT_FILENAME

    try:
        text = recorder.capture("first", "call", OOM_MARKER, path, snapshot=_PROBED_SNAPSHOT)
    finally:
        if locked is not None:
            locked.chmod(0o700)

    assert "test:      first" in text
    assert f"could not write {path}" in text
    assert recorder.captured
    assert not recorder.artifact_written


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_oom_diagnostics_report_names_the_failing_test_and_verdict(tmp_path):
    # build_report is what actually assembles the artifact text; exercise it
    # directly (rather than only through capture()) so a broken verdict line
    # is caught here instead of by reading a real OOM log after the fact.
    recorder = OomDiagnosticsRecorder()
    text = recorder.build_report("tests/test_x.py::test_first", "call", OOM_MARKER, snapshot=_NO_CONTEXT_SNAPSHOT)

    assert "tests/test_x.py::test_first" in text
    assert "verdict: no current CUDA context" in text


@pytest.mark.agent_authored(model="claude-sonnet-5")
@pytest.mark.parametrize(
    ("snapshot", "expected_substring"),
    [
        (ProbeSnapshot(has_context=False), "no current CUDA context"),
        (
            ProbeSnapshot(has_context=True, mem_get_info_error="CUDA_ERROR_INVALID_CONTEXT"),
            "cuMemGetInfo itself failed",
        ),
        (
            ProbeSnapshot(has_context=True, mem_free=10 * (1 << 30), mem_total=10 * (1 << 30), small_alloc_ok=False),
            "likely physical device memory exhaustion",
        ),
        (
            # Plenty of device memory reported free, but even a tiny host VA
            # reservation fails outright.
            ProbeSnapshot(
                has_context=True,
                mem_free=140 * (1 << 30),
                mem_total=180 * (1 << 30),
                small_alloc_ok=True,
                small_va_ok=False,
            ),
            "host virtual-address space is exhausted",
        ),
        (
            ProbeSnapshot(
                has_context=True,
                mem_free=140 * (1 << 30),
                mem_total=180 * (1 << 30),
                small_alloc_ok=True,
                mempools_supported=False,
            ),
            "mempools are not supported",
        ),
        (
            # The #2381 signature itself: device mostly free, but the
            # pool-sized reservation -- the same size cuDeviceGetMemPool
            # needs -- fails outright.
            ProbeSnapshot(
                has_context=True,
                mem_free=140 * (1 << 30),
                mem_total=180 * (1 << 30),
                small_alloc_ok=True,
                small_va_ok=True,
                mempools_supported=True,
                pool_va_ok=False,
                capped_pool_create_ok=False,
            ),
            "likely host VA exhaustion: a pool-sized reservation failed",
        ),
        (
            # Same, but a capped pool still fits: only the ~2x default
            # window is the problem, not pools in general.
            ProbeSnapshot(
                has_context=True,
                mem_free=140 * (1 << 30),
                mem_total=180 * (1 << 30),
                small_alloc_ok=True,
                small_va_ok=True,
                mempools_supported=True,
                pool_va_ok=False,
                capped_pool_create_ok=True,
            ),
            "likely host VA exhaustion for the pool-sized window only",
        ),
        (
            ProbeSnapshot(
                has_context=True,
                mem_free=140 * (1 << 30),
                mem_total=180 * (1 << 30),
                small_alloc_ok=True,
                small_va_ok=True,
                mempools_supported=True,
                pool_va_ok=True,
                get_mem_pool_ok=False,
            ),
            "default mempool materialization failed",
        ),
        (
            ProbeSnapshot(
                has_context=True,
                mem_free=140 * (1 << 30),
                mem_total=180 * (1 << 30),
                small_alloc_ok=True,
                small_va_ok=True,
                mempools_supported=True,
                pool_va_ok=True,
                get_mem_pool_ok=True,
                get_default_mem_pool_ok=True,
                capped_pool_create_ok=True,
            ),
            "inconclusive: all probes succeeded",
        ),
    ],
)
def test_oom_diagnostics_classify_names_the_right_bucket(snapshot, expected_substring):
    assert expected_substring in classify(snapshot)


@pytest.mark.agent_authored(model="claude-sonnet-5")
@pytest.mark.parametrize(
    ("value", "alignment", "expected"),
    [
        (0, 2 * (1 << 20), 0),
        (1, 2 * (1 << 20), 2 * (1 << 20)),
        (2 * (1 << 20), 2 * (1 << 20), 2 * (1 << 20)),
        # One byte short of aligned; an unaligned reserve would return
        # CUDA_ERROR_INVALID_VALUE, which looks like exhaustion.
        (24 * (1 << 30) - 1, 2 * (1 << 20), 24 * (1 << 30)),
    ],
)
def test_oom_diagnostics_round_up_keeps_va_reserves_aligned(value, alignment, expected):
    assert oom_round_up(value, alignment) == expected


@pytest.mark.agent_authored(model="claude-sonnet-5")
def test_oom_diagnostics_probe_basics_is_live_and_cheap(init_cuda):
    # Only the side-effect-free prefix: no cuDeviceGetMemPool, no
    # cuMemPoolCreate, no pool-sized cuMemAddressReserve. A healthy device
    # must report a context and free/total memory.
    snapshot, dev = probe_basics()

    assert snapshot.has_context
    assert snapshot.mem_get_info_error is None
    assert snapshot.mem_total > 0
    assert dev is not None
    # probe_basics never sets any field past the physical-allocator check.
    assert snapshot.small_va_ok is None
    assert snapshot.pool_va_ok is None
    assert snapshot.get_mem_pool_ok is None
    assert snapshot.capped_pool_create_ok is None


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_oom_diagnostics_probe_without_context_stops_and_leaves_none_current(init_cuda):
    # Without a context the probe must stop at its first check: everything
    # after it needs one, and the diagnostics never make one current.
    with no_current_context():
        snapshot = run_probe()
        assert current_context_handle() == 0

    assert not snapshot.has_context
    assert snapshot.context_error is None
    assert snapshot.mem_total is None


# ---------------------------------------------------------------------------
# GL helper tests
# ---------------------------------------------------------------------------

import pytest
from cuda_python_test_helpers.graphics import (
    gl_context_not_on_nvidia_gpu_reason,
    is_gl_context_unavailable,
    open_gl_window,
)


@pytest.mark.thread_unsafe(reason="patches the process-wide pyglet module")
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_open_gl_window_cleans_up_failed_construction(monkeypatch):
    windows = set()
    partial_window = Mock()
    previous_context = Mock()

    def fail_window(**_kwargs):
        windows.add(partial_window)
        raise RuntimeError

    pyglet = types.ModuleType("pyglet")
    pyglet.options = {}
    pyglet.app = types.SimpleNamespace(windows=windows)
    pyglet.gl = types.SimpleNamespace(Config=Mock(), current_context=previous_context)
    pyglet.window = types.SimpleNamespace(Window=fail_window)
    monkeypatch.setitem(sys.modules, "pyglet", pyglet)

    with pytest.raises(RuntimeError):
        open_gl_window()

    assert partial_window.close.called
    assert previous_context.set_current.called


class _PygletError(Exception):
    pass


# Simulate a pyglet-namespaced exception by name.
def _make_pyglet_exc(name, module="pyglet.window"):
    cls = type(name, (_PygletError,), {})
    cls.__module__ = module
    return cls


@pytest.mark.human_reviewed
@pytest.mark.parametrize(
    "exc",
    [
        _make_pyglet_exc("NoSuchDisplayException")("x"),
        _make_pyglet_exc("NoSuchConfigException")("x"),
        _make_pyglet_exc("NoSuchScreenModeException")("x"),
        _make_pyglet_exc("WindowException")("x"),
        _make_pyglet_exc("ContextException")("x"),
        _make_pyglet_exc("MissingFunctionException", module="pyglet.gl.lib")("x"),
        FileNotFoundError("Could not find module 'opengl32' (or one of its dependencies)."),
        AttributeError("opengl32"),
        ImportError('Library "GL" not found.'),
        ImportError('Library "EGL" not found.'),
    ],
)
def test_is_gl_context_unavailable_accepts_genuine(exc):
    assert is_gl_context_unavailable(exc) is True


@pytest.mark.human_reviewed
@pytest.mark.parametrize(
    "exc",
    [
        # pyglet exception names that are not context-creation failures
        _make_pyglet_exc("GLException")("GL_INVALID_ENUM"),
        _make_pyglet_exc("ImageException")("x"),
        # Built-in exceptions that do not mention opengl32 / GL library
        TypeError("bug"),
        AttributeError("'NoneType' object has no attribute 'Config'"),
        FileNotFoundError("No such file: /tmp/missing"),
        ImportError("No module named 'foo'"),
        OSError("disk full"),
        RuntimeError("bug"),
    ],
)
def test_is_gl_context_unavailable_rejects_unrelated(exc):
    assert is_gl_context_unavailable(exc) is False


def _patch_gl_vendor(monkeypatch, vendor):
    # Only GL_VENDOR is answered; any other query (e.g. GL_RENDERER) returns NULL.
    gl = types.SimpleNamespace(
        GL_VENDOR=1,
        GL_RENDERER=2,
        glGetString=lambda name: ctypes.c_char_p(vendor if name == 1 else None),
    )
    monkeypatch.setitem(sys.modules, "pyglet.gl", types.SimpleNamespace(gl=gl))


@pytest.mark.thread_unsafe(reason="patches the process-wide pyglet.gl module")
def test_gl_context_not_on_nvidia_gpu_reason_accepts_nvidia(monkeypatch):
    _patch_gl_vendor(monkeypatch, b"NVIDIA Corporation")
    assert gl_context_not_on_nvidia_gpu_reason() is None


@pytest.mark.thread_unsafe(reason="patches the process-wide pyglet.gl module")
@pytest.mark.parametrize("vendor", [b"AMD", b"Mesa", None])
def test_gl_context_not_on_nvidia_gpu_reason_rejects_other_vendors(monkeypatch, vendor):
    _patch_gl_vendor(monkeypatch, vendor)
    reason = gl_context_not_on_nvidia_gpu_reason()
    assert reason is not None
    assert "not on an NVIDIA GPU" in reason


def _patch_managed_mr_factory(monkeypatch, concurrent_managed_access):
    # Stand in for the helper's Device and ManagedMemoryResource so the skip
    # decision does not depend on the local device.
    device = types.SimpleNamespace(
        properties=types.SimpleNamespace(concurrent_managed_access=concurrent_managed_access)
    )
    monkeypatch.setattr("helpers.memory.Device", lambda: device)
    factory = Mock(name="ManagedMemoryResource")
    monkeypatch.setattr("helpers.memory.ManagedMemoryResource", factory)
    return factory


@pytest.mark.thread_unsafe(reason="patches module globals of helpers.memory")
@pytest.mark.agent_authored(model="claude-opus-5.5")
def test_managed_mr_helper_skips_default_pool_without_concurrent_access(monkeypatch):
    factory = _patch_managed_mr_factory(monkeypatch, concurrent_managed_access=False)
    with pytest.raises(pytest.skip.Exception, match="concurrent managed memory access"):
        create_managed_memory_resource_or_skip()
    factory.assert_not_called()


@pytest.mark.thread_unsafe(reason="patches module globals of helpers.memory")
@pytest.mark.parametrize(
    ("concurrent_managed_access", "args", "kwargs"),
    [
        pytest.param(False, ("options",), {}, id="positional-options"),
        pytest.param(False, (), {"options": "options"}, id="keyword-options"),
        pytest.param(True, (), {}, id="default-pool-with-concurrent-access"),
    ],
)
@pytest.mark.agent_authored(model="claude-opus-5.5")
def test_managed_mr_helper_constructs_when_pool_is_usable(monkeypatch, concurrent_managed_access, args, kwargs):
    factory = _patch_managed_mr_factory(monkeypatch, concurrent_managed_access)
    assert create_managed_memory_resource_or_skip(*args, **kwargs) is factory.return_value
    factory.assert_called_once_with(*args, **kwargs)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_in_threads_reraises_a_failure_after_joining_every_thread():
    finished = threading.Event()

    def fails():
        raise ValueError("worker failed")

    def finishes():
        time.sleep(0.05)
        finished.set()

    with pytest.raises(ValueError, match="worker failed"):
        run_in_threads([fails, finishes])
    assert finished.is_set()


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_in_threads_aborts_the_barrier_for_the_waiting_threads():
    barrier = threading.Barrier(3)

    def fails():
        raise ValueError("before the barrier")

    try:
        # The waiting threads raise BrokenBarrierError, but the original failure is re-raised.
        with pytest.raises(ValueError, match="before the barrier"):
            run_in_threads([fails, barrier.wait, barrier.wait], barrier=barrier, timeout=10)
        assert barrier.broken
    finally:
        # Release threads still waiting if the helper did not, so the process can exit.
        barrier.abort()


@skip_if_timed_join_can_hang
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_in_threads_reports_a_thread_that_does_not_finish():
    release = threading.Event()
    try:
        with pytest.raises(TimeoutError, match="still running"):
            run_in_threads([lambda: release.wait(30)], timeout=0.1)
    finally:
        release.set()


@skip_if_timed_join_can_hang
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_in_threads_reports_a_stuck_thread_before_another_threads_failure():
    release = threading.Event()

    def fails():
        raise ValueError("worker failed")

    try:
        with pytest.raises(TimeoutError, match="still running") as excinfo:
            run_in_threads([fails, lambda: release.wait(30)], timeout=0.2)
        assert isinstance(excinfo.value.__cause__, ValueError)
    finally:
        release.set()


@skip_if_timed_join_can_hang
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_in_threads_aborts_the_barrier_when_a_thread_times_out():
    barrier = threading.Barrier(2)
    waiters = []
    after_wait = []

    def wait_at_barrier():
        waiters.append(threading.current_thread())
        barrier.wait()
        after_wait.append(True)

    try:
        # The second party never arrives, so the first worker would block forever.
        with pytest.raises(TimeoutError, match="still running"):
            run_in_threads([wait_at_barrier, lambda: None], barrier=barrier, timeout=0.2)
        waiters[0].join(10)
        assert not waiters[0].is_alive()
        assert after_wait == []
    finally:
        # Release the waiter if the helper did not, so the process can exit.
        barrier.abort()


@pytest.mark.thread_unsafe(reason="patches threading.Thread.start")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_in_threads_aborts_the_barrier_when_a_thread_fails_to_start(monkeypatch):
    barrier = threading.Barrier(2)
    real_start = threading.Thread.start
    started = []

    def start(self):
        if started:
            raise RuntimeError("cannot start")
        started.append(self)
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    try:
        # The started thread would otherwise wait at the barrier for a thread that never starts.
        with pytest.raises(RuntimeError, match="cannot start"):
            run_in_threads([barrier.wait, barrier.wait], barrier=barrier, timeout=10)
        assert barrier.broken
        assert not started[0].is_alive()
    finally:
        # Release the started thread if the helper did not, so the process can exit.
        barrier.abort()


@pytest.mark.parametrize(
    ("version_info", "platform", "implementation", "expected"),
    [
        ((3, 12, 16), "win32", "cpython", False),
        ((3, 13, 0), "win32", "cpython", True),
        ((3, 13, 18), "win32", "cpython", True),
        ((3, 14, 10), "win32", "cpython", True),
        ((3, 14, 11), "win32", "cpython", False),
        ((3, 15, 2), "win32", "cpython", True),
        ((3, 15, 3), "win32", "cpython", False),
        ((3, 16, 0), "win32", "cpython", False),
        ((3, 13, 18), "linux", "cpython", False),
        ((3, 13, 18), "win32", "pypy", False),
    ],
)
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_timed_join_can_hang_covers_the_affected_cpython_releases(version_info, platform, implementation, expected):
    assert timed_join_can_hang(version_info, platform, implementation) is expected


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_oom_diagnostics_unresolvable_user_prefix_does_not_raise(tmp_path):
    # Reporting an OOM must not fail because the junit path starts with "~user".
    item = _fake_item(tmp_path, xmlpath="~no-such-user-for-oom-test/junit-core.xml")

    assert oom_artifact_path(item.config).name == _JUNIT_ARTIFACT
