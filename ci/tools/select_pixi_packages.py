# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select bindings packages for the Pixi source-build smoke job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath

from .bindings_config import BindingsConfig, BindingsPackage, load_config
from .compute_ci_plan import _changed_paths, select_source_work

PIXI_INPUTS = {"pixi.toml", "pixi.lock"}
SHARED_SOURCE_PATHS = {
    ".github/actions/setup-pixi/action.yml",
    ".github/workflows/ci-pixi-source-test.yml",
    ".github/workflows/ci.yml",
    "ci/pixi-version.env",
    "ci/tools/bindings_config.py",
    "ci/tools/compute_ci_plan.py",
    "ci/tools/select_pixi_packages.py",
    "ci/versions.yml",
    "cuda_core/build_hooks.py",
}


def _matches_source_gate(path: str, bindings_roots: set[str]) -> bool:
    root, _, relative = path.partition("/")
    filename = PurePosixPath(path).name
    if filename in {"AGENTS.md", "CLAUDE.md"} or (root in bindings_roots and relative.startswith("docs/")):
        return False
    return (
        filename in PIXI_INPUTS
        # Local path-dependency metadata also participates in the Pixi solve.
        or filename == "pyproject.toml"
        or path in SHARED_SOURCE_PATHS
        or path.startswith("cuda_core/tests/cython/")
        or (
            root in bindings_roots
            and (relative == "build_hooks.py" or relative.startswith(("cuda/bindings/", "tests/cython/")))
        )
    )


def select_pixi_packages(
    config: BindingsConfig,
    *,
    paths: list[str],
    linked_paths: set[str],
) -> list[BindingsPackage]:
    """Apply the Pixi path gate and select affected packages from the PR diff."""
    packages = config.package_roots
    roots = {package.package_root for package in packages}
    gated_paths = [path for path in paths if _matches_source_gate(path, roots)]
    if not gated_paths:
        return []

    # Once triggered, account for source impacts from the whole PR.
    selection = select_source_work(config, paths, linked_paths)
    targets = selection["builds"] | selection["tests"]
    selected_roots = {
        package.package_root
        for package in packages
        if ("pathfinder", None) in targets
        or ("core", package.cuda_variant) in targets
        or any((component, package.package_root) in targets for component in ("bindings", "python"))
    }
    # The wheel path selection deliberately ignores Pixi manifests and locks.
    for path in gated_paths:
        filename = PurePosixPath(path).name
        if filename in PIXI_INPUTS:
            local = {root for root in roots if path == f"{root}/{filename}"}
            selected_roots.update(local or roots)
    if not selected_roots:
        # A path can trigger Pixi even when the wheel planner ignores it.
        return list(packages)
    return [package for package in packages if package.package_root in selected_roots]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merge_base", help="merge base of the PR and its target branch")
    args = parser.parse_args()

    paths, linked_paths = _changed_paths(args.merge_base)
    selected = select_pixi_packages(load_config(), paths=paths, linked_paths=linked_paths)
    packages_json = json.dumps([package.to_dict() for package in selected], separators=(",", ":"))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"packages={packages_json}\n")
    if selected:
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
            summary.write("### Selected Pixi source builds\n")
            for package in selected:
                summary.write(f"- {package.package_root}: CUDA {package.cuda_major}, pixi {package.cuda_variant}\n")


if __name__ == "__main__":
    main()
