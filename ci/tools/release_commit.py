# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the source registry and SCM version for a pre-tag release rehearsal."""

from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from pathlib import Path

from setuptools_scm import get_version

from .bindings_config import load_config, parse_package_root
from .check_tagged_release_notes import COMPONENTS


def commit_version(source: Path, component: str, bindings_package: dict[str, object], commit_ref: str) -> str:
    source = source.resolve()
    sha = subprocess.check_output(  # noqa: S603 - fixed git command in the requested source tree
        ["git", "-C", str(source), "rev-parse", "HEAD"],  # noqa: S607 - runner-provided git
        text=True,
    ).strip()
    if sha != commit_ref:
        raise ValueError(f"release source HEAD {sha} does not match commit-ref {commit_ref}")
    # The metapackage uses the same describe selector as its bindings major.
    package = (
        parse_package_root(bindings_package["package_root"], "resolved package_root")
        if component in {"cuda-bindings", "cuda-python"}
        else COMPONENTS[component][0]
    )
    with (source / package / "pyproject.toml").open("rb") as stream:
        scm = tomllib.load(stream)["tool"]["setuptools_scm"]
    # Read only version configuration, without executing the source's setup.py
    # or generating a version file in the clean checkout.
    return get_version(root=str(source), git_describe_command=scm["git_describe_command"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("component", choices=sorted(COMPONENTS))
    parser.add_argument("commit_ref")
    args = parser.parse_args()
    package = load_config(args.source / "ci/versions.yml").package_for_release_status("current")
    record = {"package_root": package.package_root, "toolkit_version": package.toolkit_version}
    print("bindings-package=" + json.dumps(record, separators=(",", ":")))
    print("version=" + commit_version(args.source, args.component, record, args.commit_ref))


if __name__ == "__main__":
    main()
