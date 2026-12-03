# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys

import pytest


@pytest.fixture
def staged_review(tmp_path):
    docs = tmp_path / "docs"
    page = "12.9.11/index.html"
    rendered_page = docs / page
    rendered_page.parent.mkdir(parents=True)
    evidence = '<a href="/cuda-python/cuda-bindings/latest/">cuda.bindings</a>'
    rendered_page.write_text(f"<html><body>{evidence}</body></html>", encoding="utf-8")
    finding = {
        "severity": "major",
        "page": page,
        "message": "The CUDA 12 release page sends readers to the shared CUDA 13 docs.",
        "evidence": evidence,
    }
    return docs, finding


def replay(docs, findings):
    return subprocess.run(  # noqa: S603 - invoke the checked-in CLI against staged fixtures.
        [sys.executable, "-m", "ci.tools.report_docs_review", str(docs), "--pr-number", "123"],
        input=json.dumps(findings),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.agent_authored(model="gpt-6")
@pytest.mark.parametrize("severity", ("major", "routine"))
def test_review_report_only_previews_notification_for_major_findings(staged_review, severity):
    docs, finding = staged_review
    finding["severity"] = severity
    result = replay(docs, [finding])
    assert result.returncode == 0, result.stderr
    assert finding["page"] in result.stdout
    assert finding["message"] in result.stdout
    assert "&lt;a href=" in result.stdout
    assert finding["evidence"] not in result.stdout
    assert ("Would notify the author of PR #123" in result.stdout) == (severity == "major")


@pytest.mark.agent_authored(model="gpt-6")
def test_unverified_major_finding_cannot_trigger_notification(staged_review):
    docs, finding = staged_review
    finding["evidence"] = '<a href="/cuda-python/cuda-bindings/12.9.11/">cuda.bindings</a>'
    result = replay(docs, [finding])
    assert result.returncode != 0
    assert "Review report rejected" in result.stdout
    assert "evidence does not occur" in result.stderr
    assert "Would notify" not in result.stdout


@pytest.mark.agent_authored(model="gpt-6")
def test_report_cannot_cite_html_outside_staged_docs(staged_review, tmp_path):
    docs, finding = staged_review
    outside = tmp_path / "outside.html"
    outside.write_text(finding["evidence"], encoding="utf-8")
    finding["page"] = "../outside.html"
    result = replay(docs, [finding])
    assert result.returncode != 0
    assert "must cite an existing staged HTML page" in result.stderr
    assert finding["evidence"] not in result.stdout
