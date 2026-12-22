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
    test_file = tmp_path / "test_poisoned.py"
    test_file.write_text(
        f"""\
import pytest
from helpers import oom_diagnostics, sticky_error

sticky_error.poisoning_error_name = lambda: {probe_result!r}
oom_diagnostics.record_if_oom = lambda *args: None


@pytest.fixture(scope="session", autouse=True)
def session_setup():  # shadows the conftest fixture that calls cuInit
    pass


def test_before():
    pass


def test_trigger():
    raise RuntimeError({message!r})


def test_after_one():
    pass


def test_after_two():
    pass
""",
        encoding="utf-8",
    )
    tests_dir = pathlib.Path(__file__).parent
    env = {
        **os.environ,
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(tests_dir), os.environ.get("PYTHONPATH")))),
    }
    env.pop(sticky_oom.DONE_FILE_ENV, None)
    result = subprocess.run(  # noqa: S603 - trusted interpreter and test-owned arguments
        [sys.executable, "-m", "pytest", "--noconftest", "-p", "conftest", "-v", test_file.name],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr

    # test_trigger fails either way; what differs is whether the tests after it run.
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, output
    assert "test_poisoned.py::test_before PASSED" in output
    assert "test_poisoned.py::test_trigger FAILED" in output
    for later in ("test_after_one", "test_after_two"):
        assert (f"test_poisoned.py::{later} PASSED" in output) is not run_stops, output
    # The report names the cause, so the real failure is not left to be found among the others.
    assert (f"poisoned by {LAUNCH_FAILED}" in output) is run_stops, output
