# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ci.tools.check_tagged_release_notes import notes_path
from ci.tools.render_paired_release_body import render_body


@pytest.mark.parametrize(("version", "package_root"), [("12.9.11", "cuda_bindings_12"), ("13.5.1", "cuda_bindings_13")])
@pytest.mark.agent_authored(model="GPT-6")
def test_body_links_to_both_packages_and_requires_exact_tagged_notes(tmp_path, version, package_root):
    release_tag = f"v{version}"
    bindings_package = {"package_root": package_root, "release_version": version}
    for package in (package_root, "cuda_python"):
        path = tmp_path / notes_path(package, version)
        path.parent.mkdir(parents=True)
        path.write_text(f"{package} release notes", encoding="utf-8")

    body = render_body(release_tag, tmp_path, bindings_package)
    for component, docs_root in (
        ("cuda-bindings", "https://nvidia.github.io/cuda-python/cuda-bindings"),
        ("cuda-python", "https://nvidia.github.io/cuda-python"),
    ):
        assert f"[Release notes]({docs_root}/{version}/release/{version}-notes.html)" in body
        assert f"[Documentation]({docs_root}/{version}/)" in body
        assert (
            f"- [PyPI](https://pypi.org/project/{component}/{version}/)\n"
            f"- [Conda](https://anaconda.org/channels/conda-forge/packages/{component}/files?versions={version})\n"
            f"  - `conda install conda-forge::{component}=={version}`"
        ) in body

    (tmp_path / notes_path(package_root, version)).unlink()
    with pytest.raises(ValueError, match=r"cuda-bindings release notes.*\(missing\)"):
        render_body(release_tag, tmp_path, bindings_package)


@pytest.mark.agent_authored(model="GPT-6")
def test_post_release_links_to_existing_docs_and_exact_pypi_version(tmp_path):
    version = "12.9.11.post1"
    bindings_package = {"package_root": "cuda_bindings_12", "release_version": version}
    body = render_body(f"v{version}", tmp_path, bindings_package)

    assert "https://nvidia.github.io/cuda-python/cuda-bindings/12.9.11/" in body
    assert "https://nvidia.github.io/cuda-python/12.9.11/" in body
    assert "https://pypi.org/project/cuda-bindings/12.9.11.post1/" in body
    assert "https://pypi.org/project/cuda-python/12.9.11.post1/" in body
    assert "[Release notes]" not in body
