# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Archive a commit rehearsal with the selected component's SCM describe metadata."""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import tempfile
from pathlib import Path

from packaging.utils import parse_wheel_filename
from setuptools_scm import get_version

from .check_tagged_release_notes import COMPONENTS
from .release_commit import commit_version, describe_command, git_output


def archive_commit_source(
    source: Path,
    component: str,
    bindings_package: dict[str, object],
    commit_ref: str,
    output: Path,
    prefix: str,
    wheel_dir: Path,
) -> None:
    expected = commit_version(source, component, bindings_package, commit_ref)
    command = describe_command(source, component, bindings_package)
    describe = git_output(source, *command[1:])
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        original = temporary / "source.tar"
        git_output(source, "archive", "--format=tar", f"--prefix={prefix}/", f"--output={original}", "HEAD")
        metadata_name = f"{prefix}/.git_archival.txt"
        found_metadata = False
        with tarfile.open(original) as archive, tarfile.open(output, "w:gz") as result:
            for member in archive:
                content = archive.extractfile(member) if member.isfile() else None
                if member.name == metadata_name:
                    if content is None:
                        raise ValueError("archive SCM metadata must be a regular file")
                    # Preserve the source node/date; add the component-specific
                    # describe output that a tagless git archive otherwise loses.
                    lines = [
                        line for line in content.read().decode().splitlines() if not line.startswith("describe-name:")
                    ]
                    data = ("\n".join([*lines, f"describe-name: {describe}"]) + "\n").encode()
                    member.size = len(data)
                    content = io.BytesIO(data)
                    found_metadata = True
                result.addfile(member, content)
        if not found_metadata:
            raise ValueError("source archive has no .git_archival.txt")

        # Verify the saved archive, with no Git checkout or version override.
        with tarfile.open(output) as archive:
            archive.extractall(temporary / "unpacked", filter="data")
        unpacked = temporary / "unpacked" / prefix
        archived_version = get_version(root=str(unpacked))
        wheels = sorted(wheel_dir.glob("*.whl"))
        wheel_versions = {str(parse_wheel_filename(wheel.name)[1]) for wheel in wheels}
        if archived_version != expected or wheel_versions != {archived_version}:
            raise ValueError(
                f"archive version {archived_version!r} must match source {expected!r} "
                f"and validated wheel versions {sorted(wheel_versions)!r}"
            )
        print(f"Validated source archive at version {archived_version}: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("component", choices=sorted(COMPONENTS))
    parser.add_argument("commit_ref")
    parser.add_argument("output", type=Path)
    parser.add_argument("prefix")
    parser.add_argument("wheel_dir", type=Path)
    parser.add_argument("--bindings-package", required=True, type=json.loads)
    args = parser.parse_args()
    archive_commit_source(
        args.source, args.component, args.bindings_package, args.commit_ref, args.output, args.prefix, args.wheel_dir
    )


if __name__ == "__main__":
    main()
