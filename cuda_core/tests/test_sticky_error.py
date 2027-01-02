# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from helpers import sticky_error, sticky_oom

from cuda.bindings import driver

LAUNCH_FAILED = "CUDA_ERROR_LAUNCH_FAILED"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (f"{LAUNCH_FAILED}: unspecified launch failure", LAUNCH_FAILED),
        ("CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered", "CUDA_ERROR_ILLEGAL_ADDRESS"),
        ("CUDA_ERROR_ASSERT: device-side assert triggered", "CUDA_ERROR_ASSERT"),
        # Failures that leave the context usable must not be classified as sticky,
        # including one that shares the CUDA_ERROR_LAUNCH_ prefix.
        ("CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: too many resources requested", None),
        ("CUDA_ERROR_OUT_OF_MEMORY: out of memory", None),
        ("CUDA_ERROR_INVALID_VALUE: invalid argument", None),
        ("assert 1 == 2", None),
    ],
)
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_sticky_error_name_classifies_failures(message, expected):
    assert sticky_error.sticky_error_name(RuntimeError(message)) == expected


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (["CUDA_ERROR_OUT_OF_MEMORY", LAUNCH_FAILED], LAUNCH_FAILED),
        (["unrelated failure", "CUDA_ERROR_OUT_OF_MEMORY"], None),
    ],
    ids=["one-sticky", "none-sticky"],
)
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_sticky_error_name_classifies_grouped_failures(messages, expected):
    # A fixture teardown that fails after a failed test reports an ExceptionGroup.
    group = ExceptionGroup("teardown", [RuntimeError(m) for m in messages])
    assert sticky_error.sticky_error_name(group) == expected


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_sticky_error_names_match_the_bindings():
    # A misspelled name would silently disable detection of that error. The four
    # codes below are newer than the oldest supported bindings and may be absent.
    newer = {
        "CUDA_ERROR_CONTAINED",
        "CUDA_ERROR_TENSOR_MEMORY_LEAK",
        "CUDA_ERROR_MPS_CLIENT_TERMINATED",
        "CUDA_ERROR_EXTERNAL_DEVICE",
    }
    known = {member.name for member in driver.CUresult}
    assert set(sticky_error.STICKY_ERROR_NAMES) - newer <= known


@pytest.mark.parametrize(
    ("has_context", "sync_result", "expected"),
    [
        (True, "CUDA_SUCCESS", None),
        # An ordinary error does not poison the context.
        (True, "CUDA_ERROR_OUT_OF_MEMORY", None),
        (True, LAUNCH_FAILED, LAUNCH_FAILED),
        (True, "CUDA_ERROR_ILLEGAL_ADDRESS", "CUDA_ERROR_ILLEGAL_ADDRESS"),
        # Without a current context the probe cannot tell; the next failure gets another chance.
        (False, LAUNCH_FAILED, None),
    ],
)
@pytest.mark.thread_unsafe(reason="replaces module attributes of helpers.sticky_error")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_poisoning_error_name_reports_the_context_state(monkeypatch, has_context, sync_result, expected):
    # No live driver: the probe's two driver-facing inputs are replaced.
    monkeypatch.setattr(sticky_error, "current_context_handle", lambda: 1 if has_context else 0)
    result = getattr(driver.CUresult, sync_result)
    monkeypatch.setattr(sticky_error, "driver", SimpleNamespace(cuCtxSynchronize=lambda: (result,)))
    assert sticky_error.poisoning_error_name() == expected


@pytest.mark.thread_unsafe(reason="replaces module attributes of helpers.sticky_error")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_poisoning_error_name_reports_a_sticky_error_from_the_context_query(monkeypatch):
    # An asynchronous launch failure can be reported by any driver call, including
    # the query for the current context, which must not escape as an exception.
    def current_context_handle():
        raise RuntimeError(f"{LAUNCH_FAILED}: unspecified launch failure")

    monkeypatch.setattr(sticky_error, "current_context_handle", current_context_handle)
    assert sticky_error.poisoning_error_name() == LAUNCH_FAILED


@pytest.mark.thread_unsafe(reason="replaces module attributes of helpers.sticky_error")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_poisoning_error_name_does_not_hide_other_query_failures(monkeypatch):
    # A broken probe must raise, not report a healthy driver.
    def current_context_handle():
        raise RuntimeError("CUDA_ERROR_INVALID_VALUE: invalid argument")

    monkeypatch.setattr(sticky_error, "current_context_handle", current_context_handle)
    with pytest.raises(RuntimeError, match="invalid argument"):
        sticky_error.poisoning_error_name()


# The child session loads the real conftest.py. Its driver probe is replaced by a
# fixed answer, and the cuInit fixture is shadowed so that no GPU is needed.
_CHILD_PRELUDE = """\
import pytest
from helpers import oom_diagnostics, sticky_error

sticky_error.poisoning_error_name = lambda: {probe!r}
oom_diagnostics.record_if_oom = lambda *args: None


@pytest.fixture(scope="session", autouse=True)
def session_setup():  # shadows the conftest fixture that calls cuInit
    pass
"""


def _run_child_pytest(tmp_path, source, *extra_args):
    """Run ``source`` as a test module under the real conftest; return (exit code, output)."""
    test_file = tmp_path / "test_poisoned.py"
    test_file.write_text(source, encoding="utf-8")
    tests_dir = pathlib.Path(__file__).parent
    env = {
        **os.environ,
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(tests_dir), os.environ.get("PYTHONPATH")))),
    }
    env.pop(sticky_oom.DONE_FILE_ENV, None)
    # init_cuda reads device.device_id when this is set, which the fake devices below lack.
    env.pop("CUDA_CORE_TEST_BLOCKING_SYNC", None)
    result = subprocess.run(  # noqa: S603 - trusted interpreter and test-owned arguments
        [sys.executable, "-m", "pytest", "--noconftest", "-p", "conftest", *extra_args, "-v", test_file.name],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        text=True,
        timeout=60,
    )
    return result.returncode, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("message", "probe_result", "run_stops"),
    [
        (f"{LAUNCH_FAILED}: unspecified launch failure", LAUNCH_FAILED, True),
        # The message names a sticky error, but the driver says the context is fine.
        (f"{LAUNCH_FAILED}: unspecified launch failure", None, False),
        # An unrelated failure must not end the run, whatever the probe would say.
        ("CUDA_ERROR_INVALID_VALUE: invalid argument", LAUNCH_FAILED, False),
    ],
    ids=["poisoned", "context-healthy", "unrelated-failure"],
)
@pytest.mark.thread_unsafe(reason="spawns pytest subprocesses")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_stops_at_the_first_failure_that_poisons_the_context(tmp_path, message, probe_result, run_stops):
    # Run the actual conftest hooks in a separate process, with the driver probe
    # replaced and cuInit overridden, so no GPU is needed.
    returncode, output = _run_child_pytest(
        tmp_path,
        _CHILD_PRELUDE.format(probe=probe_result)
        + f"""

def test_before():
    pass


def test_trigger():
    raise RuntimeError({message!r})


def test_after_one():
    pass


def test_after_two():
    pass
""",
    )

    # test_trigger fails either way; what differs is whether the tests after it run.
    assert returncode == pytest.ExitCode.TESTS_FAILED, output
    assert "test_poisoned.py::test_before PASSED" in output
    assert "test_poisoned.py::test_trigger FAILED" in output
    for later in ("test_after_one", "test_after_two"):
        assert (f"test_poisoned.py::{later} PASSED" in output) is not run_stops, output
    # The report names the cause, so the real failure is not left to be found among the others.
    assert (f"poisoned by {LAUNCH_FAILED}" in output) is run_stops, output


@pytest.mark.parametrize(
    ("probe_result", "retried"),
    [(LAUNCH_FAILED, False), (None, True)],
    ids=["poisoned", "context-healthy"],
)
@pytest.mark.parametrize(
    ("marker", "rerun_args"),
    [("@pytest.mark.flaky(reruns=2)\n", ()), ("", ("--reruns", "2"))],
    ids=["flaky-marker", "global-reruns"],
)
@pytest.mark.thread_unsafe(reason="spawns pytest subprocesses")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_test_is_not_retried_once_the_context_is_poisoned(tmp_path, probe_result, retried, marker, rerun_args):
    # A retry would replace the traceback of the attempt that hit the fault. Both ways of
    # asking for retries must be stopped, including --reruns on a test with no flaky marker.
    returncode, output = _run_child_pytest(
        tmp_path,
        _CHILD_PRELUDE.format(probe=probe_result)
        + f"""

{marker}def test_trigger():
    raise RuntimeError("{LAUNCH_FAILED}: unspecified launch failure")
""",
        "-p",
        "pytest_rerunfailures",
        *rerun_args,
    )
    assert returncode == pytest.ExitCode.TESTS_FAILED, output
    assert ("test_poisoned.py::test_trigger RERUN" in output) is retried, output


@pytest.mark.thread_unsafe(reason="spawns pytest subprocesses")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_module_fixtures_are_finalized_when_the_run_stops_for_a_poisoned_context(tmp_path):
    # With a flaky marker that does not set reruns=0, pytest-rerunfailures still counts one
    # rerun and suspends the module, class and session finalizers for it. The run then stops
    # instead of rerunning, and the finalizers never run.
    returncode, output = _run_child_pytest(
        tmp_path,
        _CHILD_PRELUDE.format(probe=LAUNCH_FAILED)
        + f"""
import pathlib


@pytest.fixture(scope="module")
def module_resource():
    yield
    pathlib.Path("module_resource_finalized").write_text("done")


@pytest.mark.flaky(reruns=2)
def test_trigger(module_resource):
    raise RuntimeError("{LAUNCH_FAILED}: unspecified launch failure")
""",
        "-p",
        "pytest_rerunfailures",
    )
    assert returncode == pytest.ExitCode.TESTS_FAILED, output
    assert f"poisoned by {LAUNCH_FAILED}" in output, output
    assert (tmp_path / "module_resource_finalized").exists(), output


@pytest.mark.thread_unsafe(reason="spawns pytest subprocesses")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_stopping_for_a_poisoned_context_needs_no_rerun_plugin(tmp_path):
    # Without pytest-rerunfailures there is no flaky marker to register: adding one anyway
    # would warn, and fail the run under --strict-markers.
    returncode, output = _run_child_pytest(
        tmp_path,
        _CHILD_PRELUDE.format(probe=LAUNCH_FAILED)
        + f"""

def test_trigger():
    raise RuntimeError("{LAUNCH_FAILED}: unspecified launch failure")


def test_after():
    pass
""",
        "--strict-markers",
        "-W",
        "error::pytest.PytestUnknownMarkWarning",
    )
    assert returncode == pytest.ExitCode.TESTS_FAILED, output
    assert "INTERNALERROR" not in output, output
    assert f"poisoned by {LAUNCH_FAILED}" in output, output
    assert "test_poisoned.py::test_after PASSED" not in output, output


@pytest.mark.parametrize(
    ("probe_result", "exit_code"),
    [
        # The fault is the real failure: report it as an ordinary failure, not a restart request.
        (LAUNCH_FAILED, pytest.ExitCode.TESTS_FAILED),
        # A stuck driver alone keeps asking for the restart.
        (None, sticky_oom.STICKY_OOM_EXIT_CODE),
    ],
    ids=["poisoned-context", "oom-only"],
)
@pytest.mark.thread_unsafe(reason="spawns pytest subprocesses")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_poisoned_context_is_never_reported_as_a_restartable_oom(tmp_path, probe_result, exit_code):
    # ci/tools/run-tests restarts the run on exit code 75, which would hide the fault behind
    # a fresh process. Both stop reasons are active here: the OOM checks are forced to match.
    returncode, output = _run_child_pytest(
        tmp_path,
        _CHILD_PRELUDE.format(probe=probe_result)
        + f"""
from helpers import sticky_oom

sticky_oom.is_affected_platform = lambda: True
sticky_oom.process_is_stuck_in_oom = lambda: True
sticky_oom.is_oom_failure = lambda report, call: True


def test_trigger():
    raise RuntimeError("{LAUNCH_FAILED}: unspecified launch failure")
""",
    )
    assert returncode == exit_code, output
    # The summary must not promise a restart that will not happen.
    assert (f"exit code {sticky_oom.STICKY_OOM_EXIT_CODE}" in output) is (probe_result is None), output
    assert (f"poisoned by {LAUNCH_FAILED}" in output) is (probe_result is not None), output


@pytest.mark.parametrize(
    ("sync_error", "run_stops"),
    [
        (f"{LAUNCH_FAILED}: unspecified launch failure", True),
        # A fixture sync failure that is not a sticky error does not end the run.
        ("CUDA_ERROR_INVALID_VALUE: invalid argument", False),
    ],
    ids=["sticky-sync-error", "other-sync-error"],
)
@pytest.mark.thread_unsafe(reason="spawns pytest subprocesses")
@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_run_stops_when_the_fixture_sync_reports_a_sticky_error(tmp_path, sync_error, run_stops):
    # A test can return before its CUDA work completes, so the sync in init_cuda's
    # teardown can be the first call to see the fault. By the time the report hook
    # runs, the fixture has popped the context and the probe finds nothing, so the
    # fixture itself must record the stop. The device and the context pop are
    # replaced, so no GPU is needed.
    returncode, output = _run_child_pytest(
        tmp_path,
        _CHILD_PRELUDE.format(probe=None)
        + f"""
import conftest


class FakeDevice:
    sync_error = None

    def __init__(self, *args):
        pass

    def set_current(self):
        pass

    def sync(self):
        error, FakeDevice.sync_error = FakeDevice.sync_error, None
        if error is not None:
            raise RuntimeError(error)


conftest.Device = FakeDevice
conftest._device_unset_current = lambda: False


def test_before(init_cuda):
    pass


def test_trigger(init_cuda):
    # Returns with its CUDA work still pending; the fixture's sync reports the fault.
    FakeDevice.sync_error = {sync_error!r}


def test_after_one(init_cuda):
    pass


def test_after_two(init_cuda):
    pass
""",
    )
    assert returncode == pytest.ExitCode.TESTS_FAILED, output
    assert "test_poisoned.py::test_before PASSED" in output
    assert "test_poisoned.py::test_trigger ERROR" in output
    for later in ("test_after_one", "test_after_two"):
        assert (f"test_poisoned.py::{later} PASSED" in output) is not run_stops, output
    assert (f"poisoned by {LAUNCH_FAILED}" in output) is run_stops, output
