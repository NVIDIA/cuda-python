# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

SYNC_SCRIPT = Path(__file__).resolve().parents[1] / "sync-rolling-docs"
LATEST_ROOTS = ("latest", "cuda-bindings/latest", "cuda-core/latest", "cuda-pathfinder/latest")


def write_files(root: Path, files: dict[str, str]) -> None:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def read_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in root.rglob("*")
        if path.is_file()
    }


def rolling_payload(roots: tuple[str, ...] = LATEST_ROOTS) -> dict[str, str]:
    return {
        f"{root}/{filename}": f"New {root} {filename}\n"
        for root in roots
        for filename in ("index.html", "searchindex.js", "objects.inv")
    }


def sync_docs(source: Path, destination: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["bash", str(SYNC_SCRIPT), str(source), str(destination)],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.agent_authored(model="GPT-6")
def test_sync_removes_stale_rolling_files_and_preserves_other_pages(tmp_path):
    source = tmp_path / "artifact docs"
    destination = tmp_path / "published docs"
    payload = rolling_payload() | {
        "latest/release/unreleased-notes.html": "New unreleased notes\n",
        "nv-versions.json": '[{"version": "13.5.1"}]\n',
    }
    preserved = {
        "13.5.1/release/13.5.1-notes.html": "Versioned metapackage notes\n",
        "cuda-bindings/12.9.11/release/12.9.11-notes.html": "Versioned bindings notes\n",
        "pr-preview/pr-3836/latest/release/13.6.0-notes.html": "PR preview\n",
        "coverage/index.html": "Coverage report\n",
        "cuda-core/retained-metadata.json": "{}\n",
    }
    obsolete = {
        "latest/release/13.6.0-notes.html": "Old numbered draft\n",
        "latest/_sources/release/13.6.0-notes.rst.txt": "Old numbered draft source\n",
        "cuda-bindings/latest/release/13.6.0-notes.html": "Old bindings draft\n",
        "cuda-core/latest/generated/cuda.core.experimental.Device.html": "Obsolete Core API\n",
        "cuda-pathfinder/latest/generated/cuda.pathfinder.optional_cuda_import.html": "Obsolete Pathfinder API\n",
    }
    write_files(source, payload)
    write_files(
        destination,
        preserved | obsolete | {"latest/searchindex.js": "Old search index\n", "nv-versions.json": "[]\n"},
    )

    result = sync_docs(source, destination)
    assert result.returncode == 0, result.stderr
    assert read_files(destination) == preserved | payload


@pytest.mark.agent_authored(model="GPT-6")
def test_missing_rolling_tree_leaves_published_docs_untouched(tmp_path):
    source = tmp_path / "artifact"
    destination = tmp_path / "published"
    write_files(source, rolling_payload(LATEST_ROOTS[:-1]) | {"nv-versions.json": '[{"version": "13.5.1"}]\n'})
    original = {
        "latest/index.html": "Old metapackage index\n",
        "latest/release/13.6.0-notes.html": "Existing draft\n",
        "cuda-pathfinder/latest/index.html": "Old Pathfinder index\n",
        "nv-versions.json": "[]\n",
    }
    write_files(destination, original)

    result = sync_docs(source, destination)
    assert result.returncode != 0
    assert "cuda-pathfinder/latest" in result.stderr
    assert read_files(destination) == original


@pytest.mark.agent_authored(model="GPT-6")
def test_delayed_rolling_publish_preserves_newer_pages(tmp_path, monkeypatch):
    workflow = SYNC_SCRIPT.parents[2] / ".github/workflows/build-docs.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["deploy"]["steps"]
    publish = next(step["run"] for step in steps if step.get("name") == "Sync rolling docs")

    pages = tmp_path / "pages"
    remote = tmp_path / "remote.git"
    source = tmp_path / "artifacts/docs"
    older, newer, newest = "1" * 40, "2" * 40, "3" * 40
    repo = "NVIDIA/cuda-python"

    def git(directory: Path, *args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(directory), *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    git(tmp_path, "init", "--bare", str(remote))
    git(tmp_path, "init", str(pages))
    git(
        pages,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "--allow-empty",
        "-m",
        "Seed Pages",
    )
    git(pages, "remote", "add", "origin", str(remote))
    git(pages, "push", "origin", "HEAD:refs/heads/gh-pages")
    (pages / "docs").mkdir()

    (tmp_path / "ci/tools").mkdir(parents=True)
    (tmp_path / "ci/tools/sync-rolling-docs").symlink_to(SYNC_SCRIPT)
    write_files(
        tmp_path / "bin",
        {
            "gh": f"""#!/usr/bin/env bash
set -eu
case "$2" in
    repos/{repo}/git/ref/heads/main) echo {newer} ;;
    "repos/{repo}/compare/{newer}...{newest}?per_page=1") echo ahead ;;
    "repos/{repo}/compare/{newest}...{older}?per_page=1") echo behind ;;
    *) echo "Unexpected gh command: $*" >&2; exit 1 ;;
esac
"""
        },
    )
    (tmp_path / "bin/gh").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    monkeypatch.setenv("GITHUB_REPOSITORY", repo)
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))

    def run_publish(revision: str) -> None:
        monkeypatch.setenv("DOCS_GITHUB_REF", revision)
        result = subprocess.run(  # noqa: S603
            ["bash", "--noprofile", "--norc", "-euo", "pipefail", "-c", publish],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    newer_page = "cuda-core/latest/generated/new-api.html"
    published_docs = rolling_payload() | {newer_page: "New API\n"}
    write_files(source, published_docs)
    initial_head = git(remote, "rev-parse", "refs/heads/gh-pages")
    run_publish(older)
    assert git(remote, "rev-parse", "refs/heads/gh-pages") == initial_head
    assert git(pages, "rev-parse", "HEAD") == initial_head
    assert not (pages / ".rolling-docs-source").exists()

    run_publish(newer)
    assert read_files(pages / "docs") == published_docs
    assert (pages / ".rolling-docs-source").read_text(encoding="utf-8").strip() == newer

    run_publish(newest)
    published_head = git(remote, "rev-parse", "refs/heads/gh-pages")
    assert git(pages, "show", "--format=", "--name-only", published_head) == ".rolling-docs-source"
    assert (pages / ".rolling-docs-source").read_text(encoding="utf-8").strip() == newest

    (source / newer_page).unlink()
    run_publish(older)
    assert git(remote, "rev-parse", "refs/heads/gh-pages") == published_head
    assert git(pages, "rev-parse", "HEAD") == published_head
    assert read_files(pages / "docs") == published_docs
    assert (pages / ".rolling-docs-source").read_text(encoding="utf-8").strip() == newest
