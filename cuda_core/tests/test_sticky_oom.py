# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from helpers import sticky_oom


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_healthy_process_is_not_stuck(init_cuda):
    # A healthy driver, including one that has just reported a genuine
    # allocation failure, must never be classified as stuck.
    assert not sticky_oom.process_is_stuck_in_oom()


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_no_current_context_is_not_stuck(init_cuda):
    from helpers.contexts import no_current_context

    with no_current_context():
        assert not sticky_oom.process_is_stuck_in_oom()


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize(
    ("failed", "when", "message", "expected"),
    [
        (True, "call", "CUDA_ERROR_OUT_OF_MEMORY: x", True),
        (True, "setup", "CUDA_ERROR_OUT_OF_MEMORY: x", True),
        (True, "teardown", "CUDA_ERROR_OUT_OF_MEMORY: x", False),
        (True, "call", "AssertionError: other", False),
        (False, "call", "CUDA_ERROR_OUT_OF_MEMORY: x", False),
    ],
)
def test_is_oom_failure(failed, when, message, expected):
    report = SimpleNamespace(failed=failed)
    call = SimpleNamespace(when=when, excinfo=SimpleNamespace(value=RuntimeError(message)))
    assert sticky_oom.is_oom_failure(report, call) is expected


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_finished_nodeids_round_trip(tmp_path, monkeypatch):
    done_file = tmp_path / "finished.txt"
    monkeypatch.setenv(sticky_oom.DONE_FILE_ENV, str(done_file))
    assert sticky_oom.finished_nodeids() == set()
    sticky_oom.record_finished("tests/test_a.py::test_one")
    sticky_oom.record_finished("tests/test_a.py::test_two[x]")
    assert sticky_oom.finished_nodeids() == {"tests/test_a.py::test_one", "tests/test_a.py::test_two[x]"}
