# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from helpers import sticky_oom


@pytest.mark.parametrize("non_oom_failure", [True, False], ids=["mixed", "oom-only"])
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_sticky_oom_keeps_non_oom_failure(tmp_path, non_oom_failure):
    # Run the actual hooks in a separate session with no live driver probes.
    test_file = tmp_path / "test_mixed.py"
    test_file.write_text(
        f"""\
import pytest
from helpers import oom_diagnostics, sticky_oom

sticky_oom.IS_WINDOWS = True
sticky_oom.process_is_stuck_in_oom = lambda: True
oom_diagnostics.record_if_oom = lambda *args: None

@pytest.fixture
def cleanup():
    yield
    raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")

def test_mixed(cleanup):
    if {non_oom_failure!r}:
        raise AssertionError("real failure")  # Not CUDA_ERROR_OUT_OF_MEMORY

def test_trigger():
    raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")
""",
        encoding="utf-8",
    )
    done_file = tmp_path / "finished.txt"
    failed_file = tmp_path / f"{done_file.name}{sticky_oom.FAILED_SUFFIX}"
    tests_dir = pathlib.Path(__file__).parent
    env = {
        **os.environ,
        sticky_oom.DONE_FILE_ENV: str(done_file),
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(tests_dir), os.environ.get("PYTHONPATH")))),
    }
    result = subprocess.run(  # noqa: S603 - trusted interpreter and test-owned arguments
        [sys.executable, "-m", "pytest", "--noconftest", "-p", "conftest", "-q", test_file.name],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        text=True,
        timeout=30,
    )
    assert result.returncode == sticky_oom.STICKY_OOM_EXIT_CODE, result.stdout + result.stderr
    assert not done_file.exists()
    if non_oom_failure:
        assert failed_file.is_file(), result.stdout
        assert failed_file.read_text(encoding="utf-8").splitlines() == ["test_mixed.py::test_mixed"]
    else:
        assert not failed_file.exists()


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
