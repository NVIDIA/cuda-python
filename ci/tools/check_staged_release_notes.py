# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check staged draft filenames and bindings/metapackage release-note pairs."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METAPACKAGE_NOTES = "cuda_python/docs/source/release"
RELEASE_NOTE = re.compile(r"(cuda_bindings_[^/]+|cuda_python)/docs/source/release/([0-9]+\.[0-9]+\.[0-9]+)-notes\.rst")
LOWERCASE_DRAFT_NOTE = re.compile(r"[0-9]+\.(?:x\.[Yy]|X\.y|[0-9]+\.x)-notes\.rst")


def _requires_pairing(version: str) -> bool:
    """Enforce pairing starting from releases 12.9.11 and 13.5.1."""
    major, minor, patch = map(int, version.split("."))
    return (major == 12 and (minor, patch) >= (9, 11)) or (major == 13 and (minor, patch) >= (5, 1)) or major >= 14


def _indexed_release_note_paths(repo_root: Path) -> list[str]:
    """Collect release-note paths from the Git index."""
    listing = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "git",
            "ls-files",
            "-z",
            "--",
            ":(glob)cuda_bindings_*/docs/source/release/*-notes.rst",
            f":(glob){METAPACKAGE_NOTES}/*-notes.rst",
            ":(glob)cuda_core/docs/source/release/*-notes.rst",
            ":(glob)cuda_pathfinder/docs/source/release/*-notes.rst",
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        check=True,
        encoding="utf-8",
    ).stdout
    return listing.split("\0")[:-1]


def _draft_placeholder_errors(paths: list[str]) -> list[str]:
    errors = []
    for path in paths:
        name = Path(path).name
        if LOWERCASE_DRAFT_NOTE.fullmatch(name):
            canonical_name = f"{name.removesuffix('-notes.rst').upper()}-notes.rst"
            errors.append(f"{path}: rename to {canonical_name} to use uppercase placeholders")
    return errors


def missing_release_note_pairs(paths: list[str]) -> list[str]:
    """Return missing release-note counterparts in the Git index."""
    indexed_release_notes: dict[str, tuple[str, str]] = {}
    for path in paths:
        if match := RELEASE_NOTE.fullmatch(path):
            package, version = match.groups()
            if _requires_pairing(version):
                indexed_release_notes[path] = package, version

    missing: set[str] = set()
    for package, version in indexed_release_notes.values():
        if package.startswith("cuda_bindings_"):
            counterpart = f"{METAPACKAGE_NOTES}/{version}-notes.rst"
            if counterpart not in indexed_release_notes:
                missing.add(counterpart)

    for package, version in indexed_release_notes.values():
        if package == "cuda_python":
            major = int(version.split(".", 1)[0])
            counterpart = f"cuda_bindings_{major}/docs/source/release/{version}-notes.rst"
            if counterpart not in indexed_release_notes:
                missing.add(counterpart)
    return sorted(missing)


def main() -> int:
    """Report invalid draft filenames and missing release-note pairs in the Git index."""
    paths = _indexed_release_note_paths(ROOT)
    errors = _draft_placeholder_errors(paths)
    errors.extend(f"{path}: add and stage the matching release note" for path in missing_release_note_pairs(paths))
    if not errors:
        return 0

    print("Release-note checks failed in the Git index:", file=sys.stderr)
    for error in errors:
        print(f"  - {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
