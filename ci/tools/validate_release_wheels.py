#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Validate downloaded release wheels against the requested release tag."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from packaging.tags import Tag
from packaging.utils import InvalidWheelFilename, parse_wheel_filename

from .bindings_config import wheel_python_versions
from .check_tagged_release_notes import COMPONENTS, parse_version_from_tag

_BINARY_DISTRIBUTIONS = frozenset({"cuda_bindings", "cuda_core"})
_VERSIONS_CONFIG = Path("ci/versions.yml")
_CI_WORKFLOW = Path(".github/workflows/ci.yml")


@dataclass(frozen=True, order=True)
class WheelTarget:
    interpreter: str
    abi: str
    platform: str

    def __str__(self) -> str:
        return f"{self.interpreter}-{self.abi}-{self.platform}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate that wheel versions match the release tag. "
            "Tagged releases reject dev/local wheel versions; commit dry-runs require the exact source SCM version."
        )
    )
    parser.add_argument("git_tag", help="Release git tag (for example: v13.0.0)")
    parser.add_argument("component", choices=[*sorted(COMPONENTS), "all"])
    parser.add_argument("wheel_dir", help="Directory containing wheel files")
    parser.add_argument(
        "--bindings-package",
        default="",
        help="normalized CUDA bindings package JSON from the release resolver",
    )
    parser.add_argument(
        "--release-source-root",
        type=Path,
        help="source tree whose CI build matrix produced the wheels",
    )
    parser.add_argument(
        "--commit-ref",
        default="",
        help="dry-run only: validate the exact source SCM version, allowing dev/local markers; git_tag must be empty",
    )
    return parser.parse_args()


def version_from_tag(
    tag: str,
    component: str,
    bindings_package: Mapping[str, object] | None = None,
) -> str:
    versions = {
        version
        for tag_component in (COMPONENTS if component == "all" else (component,))
        if (
            version := parse_version_from_tag(
                tag,
                tag_component,
                bindings_package if tag_component == "cuda-bindings" else None,
            )
        )
        is not None
    }
    if len(versions) == 1:
        return versions.pop()
    raise ValueError(
        "Unsupported git tag format "
        f"{tag!r} for component {component!r}; expected vX.Y.Z[.postN], "
        "cuda-core-vX.Y.Z[.postN], or cuda-pathfinder-vX.Y.Z[.postN]."
    )


def _release_python_versions(release_source_root: Path) -> list[str]:
    path = release_source_root / _VERSIONS_CONFIG
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return config["python"]["supported"]


def _release_platforms(release_source_root: Path) -> set[str]:
    path = release_source_root / _CI_WORKFLOW
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]

    platforms: set[str] = set()
    for value in jobs.values():
        if value.get("uses") != "./.github/workflows/build-wheel.yml":
            continue
        platform = value["with"]["host-platform"]
        if "${{" not in platform:
            platforms.add(platform)
        else:
            platforms.update(value["strategy"]["matrix"]["host-platform"])

    if not platforms:
        raise ValueError(f"could not find any build-wheel host platforms in {path}")
    return platforms


def _python_target(version: str) -> tuple[str, str]:
    free_threaded = version.endswith("t")
    digits = version.removesuffix("t").replace(".", "")
    if not digits.isdecimal():
        raise ValueError(f"unsupported Python build-matrix version: {version!r}")
    interpreter = f"cp{digits}"
    return interpreter, f"{interpreter}t" if free_threaded else interpreter


def _platform_target(platform: str) -> str:
    targets = {
        "linux-64": "manylinux-x86_64",
        "linux-aarch64": "manylinux-aarch64",
        "win-64": "win_amd64",
        "win-arm64": "win_arm64",
    }
    try:
        return targets[platform]
    except KeyError as error:
        raise ValueError(f"unsupported release build platform: {platform!r}") from error


def expected_binary_targets(
    release_source_root: Path,
    bindings_package: Mapping[str, object] | None,
) -> set[WheelTarget]:
    python_versions = _release_python_versions(release_source_root)
    platforms = _release_platforms(release_source_root)

    toolkit_version = ""
    if "win-arm64" in platforms:
        toolkit_version = None if bindings_package is None else bindings_package.get("toolkit_version")
        if not isinstance(toolkit_version, str):
            raise ValueError("resolved CUDA bindings package must supply toolkit_version for matrix validation")

    targets: set[WheelTarget] = set()
    for platform in sorted(platforms):
        for version in wheel_python_versions(toolkit_version, platform, python_versions):
            interpreter, abi = _python_target(version)
            targets.add(WheelTarget(interpreter, abi, _platform_target(platform)))
    return targets


def _normalized_platform(platform: str) -> str:
    if platform.startswith("manylinux") and platform.endswith("_x86_64"):
        return "manylinux-x86_64"
    if platform.startswith("manylinux") and platform.endswith("_aarch64"):
        return "manylinux-aarch64"
    return platform


def _wheel_target(tags: frozenset[Tag], wheel_name: str) -> WheelTarget:
    targets = {WheelTarget(tag.interpreter, tag.abi, _normalized_platform(tag.platform)) for tag in tags}
    if len(targets) != 1:
        raise ValueError(f"{wheel_name}: expected one wheel target, found {len(targets)}")
    return targets.pop()


def main() -> int:
    args = parse_args()
    try:
        bindings_package = json.loads(args.bindings_package) if args.bindings_package else None
        if bindings_package is not None and not isinstance(bindings_package, dict):
            raise ValueError("resolved CUDA bindings package must be a JSON object")
        if args.commit_ref:
            if args.git_tag or args.release_source_root is None or bindings_package is None or args.component == "all":
                raise ValueError(
                    "--commit-ref requires an empty git_tag, a source root, resolved bindings, and one component"
                )
            from .release_commit import commit_version

            expected_version = commit_version(
                args.release_source_root, args.component, bindings_package, args.commit_ref
            )
        else:
            expected_version = version_from_tag(args.git_tag, args.component, bindings_package)
        expected_targets = {
            distribution: (
                expected_binary_targets(args.release_source_root, bindings_package)
                if distribution in _BINARY_DISTRIBUTIONS and args.release_source_root is not None
                else {WheelTarget("py3", "none", "any")}
            )
            for distribution in (
                {component.replace("-", "_") for component in COMPONENTS}
                if args.component == "all"
                else {args.component.replace("-", "_")}
            )
        }
        binary_distributions = set(expected_targets) & _BINARY_DISTRIBUTIONS
        if binary_distributions and args.release_source_root is None:
            raise ValueError("--release-source-root is required to validate binary wheel matrices")
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    expected_distributions = set(expected_targets)
    wheel_dir = Path(args.wheel_dir)

    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        print(f"Error: No wheel files found in {wheel_dir}", file=sys.stderr)
        return 1

    seen_targets: dict[str, set[WheelTarget]] = {distribution: set() for distribution in expected_distributions}
    errors: list[str] = []

    for wheel in wheels:
        try:
            parsed_distribution, version, build, tags = parse_wheel_filename(wheel.name)
            distribution = str(parsed_distribution).replace("-", "_")
            target = _wheel_target(tags, wheel.name)
        except (InvalidWheelFilename, ValueError) as exc:
            errors.append(f"Invalid wheel filename {wheel.name!r}: {exc}")
            continue

        if distribution not in expected_distributions:
            errors.append(
                f"{wheel.name}: unexpected distribution {distribution!r} for component "
                f"{args.component!r}; expected one of: " + ", ".join(sorted(expected_distributions))
            )
            continue

        if build:
            errors.append(f"{wheel.name}: wheel build tags are not expected for a release")

        if target in seen_targets[distribution]:
            errors.append(f"{wheel.name}: duplicate wheel target {target} for {distribution}")
        seen_targets[distribution].add(target)

        if not args.commit_ref and (version.is_devrelease or version.local is not None):
            errors.append(
                f"{wheel.name}: wheel version {str(version)!r} contains dev/local markers "
                "(.dev or +), which is not allowed for release uploads."
            )

        if str(version) != expected_version:
            errors.append(
                f"{wheel.name}: wheel version {str(version)!r} does not match expected "
                f"source version {expected_version!r} from {args.commit_ref or args.git_tag!r}."
            )

    missing_distributions = sorted(distribution for distribution, targets in seen_targets.items() if not targets)
    if missing_distributions:
        errors.append("Missing expected component wheels in download set: " + ", ".join(missing_distributions))

    for distribution, expected in sorted(expected_targets.items()):
        missing = sorted(expected - seen_targets[distribution])
        unexpected = sorted(seen_targets[distribution] - expected)
        if missing:
            errors.append(f"Missing expected {distribution} wheel targets: " + ", ".join(map(str, missing)))
        if unexpected:
            errors.append(f"Unexpected {distribution} wheel targets: " + ", ".join(map(str, unexpected)))

    if errors:
        print("Wheel validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(
        "Validated release wheels for component "
        f"{args.component} at version {expected_version} from {args.commit_ref or args.git_tag}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
