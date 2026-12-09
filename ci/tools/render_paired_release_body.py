# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the shared GitHub release body for CUDA bindings and the metapackage."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from .check_tagged_release_notes import check_release_notes, is_post_release, parse_version_from_tag

DOCS_ROOT = "https://nvidia.github.io/cuda-python"


def render_body(git_tag: str, repo_root: Path, bindings_package: Mapping[str, object]) -> str:
    version = parse_version_from_tag(git_tag, "cuda-python")
    if version is None:
        raise ValueError(f"Expected a shared bindings and metapackage release tag, got {git_tag!r}")

    post_release = is_post_release(version)
    docs_version = version.split(".post", 1)[0] if post_release else version
    sections = [f"# CUDA Python {version}"]
    for component, docs_root in (("cuda-bindings", f"{DOCS_ROOT}/cuda-bindings"), ("cuda-python", DOCS_ROOT)):
        problems = check_release_notes(git_tag, component, repo_root, bindings_package)
        if problems:
            details = ", ".join(f"{path} ({reason})" for path, reason in problems)
            raise ValueError(f"{component} release notes for {git_tag}: {details}")

        docs = f"{docs_root}/{docs_version}/"
        links = [f"- [Documentation]({docs})", f"- [PyPI](https://pypi.org/project/{component}/{version}/)"]
        if not post_release:
            links.insert(0, f"- [Release notes]({docs}release/{version}-notes.html)")
        links.extend(
            [
                f"- [Conda](https://anaconda.org/channels/conda-forge/packages/{component}/files?versions={version})",
                f"  - `conda install conda-forge::{component}=={version}`",
            ]
        )
        sections.append(f"## {component}\n\n" + "\n".join(links))

    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-tag", required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--bindings-package", type=json.loads, required=True)
    args = parser.parse_args()
    try:
        if not isinstance(args.bindings_package, dict):
            raise ValueError("resolved CUDA bindings package must be a JSON object")
        body = render_body(args.git_tag, args.repo_root, args.bindings_package)
    except ValueError as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(body)


if __name__ == "__main__":
    main()
