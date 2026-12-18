# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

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
