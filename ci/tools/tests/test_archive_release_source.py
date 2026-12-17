# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import runpy
import shutil
import tarfile
from pathlib import Path

import pytest
import setuptools
from setuptools_scm import get_version

from ci.tools import archive_release_source, release_commit

ROOT = Path(__file__).resolve().parents[3]
SHA = "a" * 40


@pytest.mark.parametrize(
    "component,major,tag,expected",
    [
        ("cuda-bindings", "12", "v12.9.11", "12.9.12.dev7+gabcdef0"),
        ("cuda-bindings", "13", "v13.5.0", "13.5.1.dev7+gabcdef0"),
        ("cuda-python", "12", "v12.9.11", "12.9.12.dev7+gabcdef0"),
        ("cuda-python", "13", "v13.5.0", "13.5.1.dev7+gabcdef0"),
        ("cuda-core", "13", "cuda-core-v1.3.0", "1.3.1.dev7+gabcdef0"),
        ("cuda-pathfinder", "13", "cuda-pathfinder-v1.9.1", "1.9.2.dev7+gabcdef0"),
    ],
)
@pytest.mark.agent_authored(model="gpt-6")
def test_commit_archive_recovers_the_validated_wheel_version_without_git(
    tmp_path, monkeypatch, component, major, tag, expected
):
    source = tmp_path / "source"
    source.mkdir()
    record = {"package_root": f"cuda_bindings_{major}", "toolkit_version": f"{major}.5.0"}
    package = record["package_root"] if component in {"cuda-bindings", "cuda-python"} else component.replace("-", "_")
    package_dir = source / package
    package_dir.mkdir()
    selector = f"v{major}.*" if component in {"cuda-bindings", "cuda-python"} else f"{component}-v*[0-9]*"
    command = ["git", "describe", "--dirty", "--tags", "--long", "--match", selector]
    (package_dir / "pyproject.toml").write_text(f"[tool.setuptools_scm]\ngit_describe_command = {command!r}\n")
    if component == "cuda-python":
        (source / "cuda_python").mkdir()
        for name in ("setup.py", "pyproject.toml"):
            shutil.copyfile(ROOT / "cuda_python" / name, source / "cuda_python" / name)
    describe = f"{tag}-7-gabcdef0"
    metadata = f"node: {SHA}\nnode-date: 2026-01-01T00:00:00+00:00\nref-names: \n"
    # Stand in for the clean Git checkout's version using standard SCM metadata;
    # the simulated git archive below initially has no describe information.
    (source / ".git_archival.txt").write_text(metadata + f"describe-name: {describe}\n")

    def git_output(_source, *args):
        if args == ("rev-parse", "HEAD"):
            return SHA
        if args == tuple(command[1:]):
            return describe
        assert args[0] == "archive"
        output = next(value.removeprefix("--output=") for value in args if value.startswith("--output="))
        with tarfile.open(output, "w") as archive:
            for path in source.iterdir():
                if path.name != ".git_archival.txt":
                    archive.add(path, arcname=f"candidate/{path.name}")
            member = tarfile.TarInfo("candidate/.git_archival.txt")
            member.size = len(metadata.encode())
            archive.addfile(member, io.BytesIO(metadata.encode()))
        return ""

    monkeypatch.setattr(release_commit, "git_output", git_output)
    monkeypatch.setattr(archive_release_source, "git_output", git_output)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / f"{component.replace('-', '_')}-{expected}-py3-none-any.whl").touch()
    output = tmp_path / "candidate.tar.gz"
    archive_release_source.archive_commit_source(source, component, record, SHA, output, "candidate", wheels)

    with tarfile.open(output) as archive:
        archive.extractall(tmp_path / "unpacked", filter="data")
    unpacked = tmp_path / "unpacked" / "candidate"
    assert not (unpacked / ".git").exists()
    assert get_version(root=str(unpacked)) == expected
    if component == "cuda-python":
        captured = {}
        monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
        monkeypatch.setenv("CUDA_PYTHON_BUILD_MAJOR", major)
        monkeypatch.chdir(unpacked / "cuda_python")
        runpy.run_path(str(unpacked / "cuda_python" / "setup.py"))
        assert captured["version"] == expected
        assert f"cuda-bindings=={expected}" in captured["install_requires"]
