# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "lookup-run-id"
SHA = "a" * 40


def run_record(run_id=1, **overrides):
    return {
        "databaseId": run_id,
        "workflowName": "CI",
        "status": "completed",
        "conclusion": "success",
        "headSha": SHA,
        "headBranch": "candidate",
        "event": "push",
        "createdAt": f"2026-01-01T00:00:{run_id:02d}Z",
        **overrides,
    }


def lookup(tmp_path, data, *args, mode="commit"):
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/sh\nprintf "%s\\n" "$MOCK_RUNS"\n')
    gh.chmod(0o755)
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nprintf "%s\\n" "$MOCK_SHA"\n')
    git.chmod(0o755)
    return subprocess.run(  # noqa: S603 - fixed repository helper and local gh stub
        [str(SCRIPT), f"--{mode}", SHA if mode == "commit" else "v1.2.0", *args, "NVIDIA/cuda-python"],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GH_TOKEN": "test",
            "MOCK_RUNS": json.dumps(data),
            "MOCK_SHA": SHA,
        },
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.agent_authored(model="gpt-6")
def test_commit_lookup_selects_exact_successful_ci_instead_of_newer_ineligible_runs(tmp_path):
    records = [
        run_record(1),
        run_record(2, event="workflow_dispatch"),
        run_record(3, headSha="b" * 40),
        run_record(4, event="pull_request"),
        run_record(5, workflowName="CI: Release"),
        run_record(6, conclusion="failure"),
    ]
    result = lookup(tmp_path, records)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


@pytest.mark.parametrize("head_sha", [SHA, "b" * 40])
@pytest.mark.agent_authored(model="gpt-6")
def test_explicit_run_cannot_substitute_artifacts_from_another_commit(tmp_path, head_sha):
    result = lookup(tmp_path, run_record(headSha=head_sha), "--run-id", "1")
    assert result.returncode == (0 if head_sha == SHA else 1)


@pytest.mark.agent_authored(model="gpt-6")
def test_tag_lookup_still_requires_the_exact_tag_push(tmp_path):
    result = lookup(
        tmp_path,
        [
            run_record(1, headBranch="v1.2.0"),
            run_record(2, headBranch="v1.2.0", event="workflow_dispatch"),
            run_record(3),
        ],
        mode="tag",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"
