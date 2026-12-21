# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import sticky_oom


@pytest.mark.parametrize(
    ("probe_confirms_sticky_oom", "failure_repeats"),
    [(True, False), (True, True), (False, False)],
    ids=["clears", "repeats", "no-restart"],
)
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_sticky_oom_retries_non_oom_failure(tmp_path, probe_confirms_sticky_oom, failure_repeats):
    # Run the actual hooks in separate processes with no live driver probes.
    test_file = tmp_path / "test_retry.py"
    test_file.write_text(
        f"""\
import os

from helpers import oom_diagnostics, sticky_oom

restarting = os.environ["STICKY_OOM_TEST_RESTART"] == "1"
sticky_oom.IS_WINDOWS = True
sticky_oom.process_is_stuck_in_oom = lambda: {probe_confirms_sticky_oom!r}
oom_diagnostics.record_if_oom = lambda *args: None

def test_already_passed():
    assert not restarting, "a completed test should be skipped"

def test_non_oom():
    if not restarting or {failure_repeats!r}:
        raise AssertionError("non-OOM failure")  # Not CUDA_ERROR_OUT_OF_MEMORY

def test_trigger():
    if not restarting:
        raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY: restart trigger")
""",
        encoding="utf-8",
    )
    done_file = tmp_path / "finished.txt"
    tests_dir = Path(__file__).parent
    env = {
        **os.environ,
        sticky_oom.DONE_FILE_ENV: str(done_file),
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(tests_dir), os.environ.get("PYTHONPATH")))),
    }

    def run_pytest(restart):
        return subprocess.run(  # noqa: S603 - trusted interpreter and test-owned arguments
            [sys.executable, "-m", "pytest", "--noconftest", "-p", "conftest", "-q", test_file.name],
            capture_output=True,
            cwd=tmp_path,
            env={**env, "STICKY_OOM_TEST_RESTART": str(int(restart))},
            text=True,
            timeout=30,
        )

    first = run_pytest(restart=False)
    expected = sticky_oom.STICKY_OOM_EXIT_CODE if probe_confirms_sticky_oom else pytest.ExitCode.TESTS_FAILED
    assert first.returncode == expected, first.stdout + first.stderr
    assert "non-OOM failure" in first.stdout
    assert "CUDA_ERROR_OUT_OF_MEMORY: restart trigger" in first.stdout
    assert done_file.read_text(encoding="utf-8").splitlines() == ["test_retry.py::test_already_passed"]

    if probe_confirms_sticky_oom:
        second = run_pytest(restart=True)
        expected = pytest.ExitCode.TESTS_FAILED if failure_repeats else pytest.ExitCode.OK
        assert second.returncode == expected, second.stdout + second.stderr
        assert ("non-OOM failure" in second.stdout) is failure_repeats
        finished = ["test_retry.py::test_already_passed", "test_retry.py::test_trigger"]
        if not failure_repeats:
            finished.append("test_retry.py::test_non_oom")
        assert sorted(done_file.read_text(encoding="utf-8").splitlines()) == sorted(finished)


@pytest.mark.parametrize(
    ("second_error", "is_oom"),
    [(sticky_oom.OOM_MARKER, True), ("unrelated failure", False)],
    ids=["oom-only", "mixed"],
)
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_sticky_oom_classifies_grouped_failures(second_error, is_oom):
    with pytest.raises(ExceptionGroup) as excinfo:
        raise ExceptionGroup("teardown", [RuntimeError(sticky_oom.OOM_MARKER), RuntimeError(second_error)])

    report = SimpleNamespace(failed=True)
    call = SimpleNamespace(excinfo=excinfo)
    assert sticky_oom.is_oom_failure(report, call) is is_oom
