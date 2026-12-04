# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the source registry and SCM version for a pre-tag release rehearsal."""

from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from pathlib import Path

from packaging.version import Version
from setuptools_scm import get_version

from .bindings_config import load_config, parse_package_root
from .check_tagged_release_notes import COMPONENTS


def git_output(source: Path, *args: str) -> str:
    return subprocess.check_output(  # noqa: S603 - fixed git commands in the requested source tree
        ["git", "-C", str(source), *args],  # noqa: S607 - runner-provided git
        text=True,
    ).strip()


def describe_command(source: Path, component: str, bindings_package: dict[str, object]) -> list[str]:
    # The metapackage uses the same describe selector as its bindings major.
    package = (
        parse_package_root(bindings_package["package_root"], "resolved package_root")
        if component in {"cuda-bindings", "cuda-python"}
        else COMPONENTS[component][0]
    )
    with (source / package / "pyproject.toml").open("rb") as stream:
        scm = tomllib.load(stream)["tool"]["setuptools_scm"]
    # The source declares its selector; the workflow revision owns the command.
    selector = (
        f"v{bindings_package['toolkit_version'].split('.', 1)[0]}.*"
        if component in {"cuda-bindings", "cuda-python"}
        else f"{COMPONENTS[component][1]}*[0-9]*"
    )
    command = ["git", "describe", "--dirty", "--tags", "--long", "--match", selector]
    if scm["git_describe_command"] != command:
        raise ValueError(f"{package} must use the standard SCM describe command with selector {selector!r}")
    return command


def commit_version(source: Path, component: str, bindings_package: dict[str, object], commit_ref: str) -> str:
    source = source.resolve()
    sha = git_output(source, "rev-parse", "HEAD")
    if sha != commit_ref:
        raise ValueError(f"release source HEAD {sha} does not match commit-ref {commit_ref}")
    # No setup.py execution or generated version file in the clean checkout.
    version = get_version(root=str(source), git_describe_command=describe_command(source, component, bindings_package))
    # Match cuda_python/setup.py: final versions use a compatible bindings pin,
    # allowing pip to prefer newer PyPI bindings over the staged commit wheels.
    if component == "cuda-python" and Version(version).base_version == version:
        raise ValueError(
            f"cuda-python version {version} uses a compatible bindings requirement; "
            "use git-tag instead of commit-ref to validate published dependencies"
        )
    return version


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
