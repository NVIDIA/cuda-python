# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sphinx.cmd.build import build_main

from ci.tools.check_tagged_release_notes import main, notes_path


def check_rendered(root, tag, component, bindings_package=None):
    args = [
        "--git-tag",
        tag,
        "--component",
        component,
        "--repo-root",
        str(root / "source"),
        "--rendered-docs",
        str(root / "artifacts" / "docs"),
    ]
    if bindings_package is not None:
        args.extend(("--bindings-package", json.dumps(bindings_package)))
    return main(args)


def write_source(root, package, version, content="Release notes."):
    path = root / "source" / notes_path(package, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_html(root, versioned_path, version, href, *, note=True):
    versioned_root = root / "artifacts" / "docs" / versioned_path
    (versioned_root / "release").mkdir(parents=True, exist_ok=True)
    (versioned_root / "release.html").write_text(f'<a href="{href}">Release notes</a>', encoding="utf-8")
    if note:
        (versioned_root / "release" / f"{version}-notes.html").write_text("<h1>Release notes</h1>", encoding="utf-8")


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        ("missing-page", "missing rendered release notes"),
        ("wrong-link", "missing relative link"),
    ],
)
@pytest.mark.agent_authored(model="gpt-6")
def test_required_bindings_page_and_link_must_be_in_the_versioned_tree(tmp_path, capsys, failure, expected_error):
    version = "12.9.11rc1"
    component = "cuda-bindings"
    versioned_path = f"{component}/{version}"
    href = f"release/{version}-notes.html"
    package = {"package_root": "cuda_bindings_12", "release_version": version}
    write_source(tmp_path, "cuda_bindings_12", version)
    write_html(tmp_path, f"{component}/latest", version, href)
    broken_href = f"../latest/{href}" if failure == "wrong-link" else href
    write_html(tmp_path, versioned_path, version, broken_href, note=failure != "missing-page")

    assert check_rendered(tmp_path, f"v{version}", component, package) == 1
    assert expected_error in capsys.readouterr().err

    write_html(tmp_path, versioned_path, version, href)
    assert check_rendered(tmp_path, f"v{version}", component, package) == 0


@pytest.mark.agent_authored(model="GPT-6")
def test_sphinx_release_index_links_public_prereleases(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[3]
    docs = Path("cuda_bindings_13/docs/source")
    component = "cuda-bindings"
    version = "13.6.0rc1"
    source = tmp_path / "source" / docs
    rendered = tmp_path / "artifacts" / "docs" / component / version

    for note_version in ("13.5.1", "13.6.0a1", "13.6.0b1", version, "13.6.1.dev1"):
        write_source(tmp_path, "cuda_bindings_13", note_version, ":orphan:\n\nRelease notes\n=============\n")
    (source / "release.rst").write_text((repo / docs / "release.rst").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.syspath_prepend(str(repo / "cuda_python/docs/exts"))

    sphinx_args = [
        "-q",
        "-W",
        "-C",
        "-D",
        "root_doc=release",
        "-D",
        "extensions=release_toc",
        str(source),
        str(rendered),
    ]
    assert build_main(sphinx_args) == 0

    package = {"package_root": "cuda_bindings_13", "release_version": version}
    assert check_rendered(tmp_path, f"v{version}", component, package) == 0
    index = (rendered / "release.html").read_text(encoding="utf-8")
    public_versions = (version, "13.6.0b1", "13.5.1")
    positions = [index.index(f'href="release/{visible}-notes.html">{visible}</a>') for visible in public_versions]
    assert positions == sorted(positions)
    for internal in ("13.6.0a1", "13.6.1.dev1"):
        assert f'href="release/{internal}-notes.html"' not in index


@pytest.mark.parametrize("draft_mode", (None, "BUILD_LATEST", "BUILD_PREVIEW"), ids=("versioned", "latest", "preview"))
@pytest.mark.agent_authored(model="GPT-6")
def test_sphinx_draft_notes_in_development_docs(tmp_path, monkeypatch, draft_mode):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "cuda_python/docs/exts"))
    for flag in ("BUILD_LATEST", "BUILD_PREVIEW"):
        monkeypatch.delenv(flag, raising=False)
    if draft_mode:
        monkeypatch.setenv(draft_mode, "1")

    source = tmp_path / "source"
    rendered = tmp_path / "html"
    notes_dir = source / "release"
    notes_dir.mkdir(parents=True)
    release_index = repo / "cuda_bindings_12/docs/source/release.rst"
    (source / "release.rst").write_text(release_index.read_text(encoding="utf-8"), encoding="utf-8")

    drafts = {
        "unreleased-notes": "Unreleased Developments",
        "12.X.Y-notes": "Unreleased 12.X.Y",
        "12.9.X-notes": "Unreleased 12.9.X",
    }
    body = "Fixes\n-----\n\nA change to the documented API.\n"
    for draft in drafts:
        (notes_dir / f"{draft}.rst").write_text(body, encoding="utf-8")
    release_versions = ("12.9.11", "12.9.10", "12.9.9", "12.9.2")
    for version in release_versions:
        title = f"{version} Release Notes"
        (notes_dir / f"{version}-notes.rst").write_text(f"{title}\n{'=' * len(title)}\n\n" + body, encoding="utf-8")

    args = [
        "-q",
        "-W",
        "-C",
        "-D",
        "root_doc=release",
        "-D",
        "extensions=release_toc",
        str(source),
        str(rendered),
    ]
    assert build_main(args) == 0
    index = (rendered / "release.html").read_text(encoding="utf-8")
    search = (rendered / "searchindex.js").read_text(encoding="utf-8")
    release_positions = [
        index.index(f'href="release/{version}-notes.html">{version}</a>') for version in release_versions
    ]
    assert release_positions == sorted(release_positions)

    for draft, heading in drafts.items():
        docname = f"release/{draft}"
        page = rendered / f"{docname}.html"
        if draft_mode:
            html = page.read_text(encoding="utf-8")
            draft_link = f'href="{docname}.html">{heading}</a>'
            assert index.index(draft_link) < release_positions[0]
            assert f"<h1>{heading}" in html
            assert "These changes are in development and may change before release." in html
            assert "A change to the documented API." in html
            assert docname in search
        else:
            assert not page.exists()
            assert docname not in index
            assert docname not in search
            assert not (rendered / "_sources" / f"{docname}.rst.txt").exists()

    if draft_mode:
        assert any(
            f'rel="next" title="{heading}" href="release/{draft}.html"' in index for draft, heading in drafts.items()
        )

    final = (rendered / "release/12.9.11-notes.html").read_text(encoding="utf-8")
    assert "12.9.11 Release Notes" in final
    assert "<h1>Unreleased Developments" not in final


@pytest.mark.agent_authored(model="gpt-6")
def test_metapackage_payload_is_flat(tmp_path):
    version = "13.5.1"
    write_source(tmp_path, "cuda_python", version)
    write_html(tmp_path, version, version, f"release/{version}-notes.html")

    assert check_rendered(tmp_path, f"v{version}", "cuda-python") == 0


@pytest.mark.agent_authored(model="gpt-6")
def test_all_checks_the_component_selected_by_the_tag(tmp_path):
    version = "1.3.1"
    write_source(tmp_path, "cuda_core", version)
    write_html(tmp_path, f"cuda-core/{version}", version, f"release/{version}-notes.html")

    assert check_rendered(tmp_path, f"cuda-core-v{version}", "all") == 0


@pytest.mark.parametrize("tag", ("cuda-core-v1.3.1a0", "cuda-core-v1.3.1.dev1", "cuda-core-v1.3.1.post1"))
@pytest.mark.agent_authored(model="gpt-6")
def test_tags_without_required_notes_need_no_rendered_page(tmp_path, tag):
    assert check_rendered(tmp_path, tag, "cuda-core") == 0


@pytest.mark.parametrize("content", ("", "Post-release notes."))
@pytest.mark.agent_authored(model="gpt-6")
def test_pathfinder_post_release_requires_rendered_notes_for_nonempty_source(tmp_path, capsys, content):
    version = "1.9.1.post1"
    tag = f"cuda-pathfinder-v{version}"
    write_source(tmp_path, "cuda_pathfinder", version, content)
    if not content:
        assert check_rendered(tmp_path, tag, "all") == 0
        return

    assert check_rendered(tmp_path, tag, "all") == 1
    assert "missing rendered release notes" in capsys.readouterr().err

    write_html(tmp_path, "cuda-pathfinder/1.9.1", version, f"release/{version}-notes.html")
    assert check_rendered(tmp_path, tag, "all") == 0
