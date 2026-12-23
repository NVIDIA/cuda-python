# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import runpy
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("core_templates", [False, True])
@pytest.mark.agent_authored(model="GPT-6.2")
def test_autosummary_preserves_enum_members(tmp_path, core_templates):
    repo = Path(__file__).resolve().parents[3]
    extensions = repo / "cuda_python/docs/exts"
    templates = [str(repo / "cuda_core/docs/source/_templates")] if core_templates else []
    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        f"import sys\nsys.path[:0] = [{str(extensions)!r}, {str(source)!r}]\n"
        "extensions = ['sphinx.ext.autosummary', 'enum_documenter']\n"
        f"templates_path = {templates!r}\n"
        "autosummary_generate = True\n",
        encoding="utf-8",
    )
    (source / "example.py").write_text(
        '''
from enum import IntEnum

class Choice(IntEnum):
    """Available choices."""
    FIRST = 42
    SECOND = 100

Choice.FIRST.__doc__ = "First choice description."
Choice.SECOND.__doc__ = "Second choice description."

class Ordinary:
    """An ordinary class."""

    def method(self):
        """A regular method."""
''',
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "API\n===\n\n.. autosummary::\n   :toctree: generated/\n\n   example.Choice\n   example.Ordinary\n",
        encoding="utf-8",
    )
    output = tmp_path / "html"
    subprocess.run(  # noqa: S603 - trusted interpreter and test-generated paths
        [sys.executable, "-m", "sphinx", "-W", "-b", "html", str(source), str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    enum_html = (output / "generated/example.Choice.html").read_text(encoding="utf-8")
    assert "<strong>FIRST</strong>: 42" in enum_html
    assert "<strong>SECOND</strong>: 100" in enum_html
    assert "First choice description." in enum_html
    assert "Second choice description." in enum_html
    ordinary_html = (output / "generated/example.Ordinary.html").read_text(encoding="utf-8")
    assert "An ordinary class." in ordinary_html
    assert "method" in ordinary_html


@pytest.mark.parametrize("bindings_version", ["12", "13"])
@pytest.mark.agent_authored(model="GPT-6.2")
def test_bindings_default_role_does_not_leak(tmp_path, monkeypatch, bindings_version):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("SPHINX_CUDA_BINDINGS_VER", "13.5.1")
    monkeypatch.setenv("BUILD_PREVIEW", "0")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    config = runpy.run_path(str(repo / f"cuda_bindings_{bindings_version}/docs/source/conf.py"))
    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        f"default_role = {config.get('default_role')!r}\n",
        encoding="utf-8",
    )
    (source / "index.rst").write_text("API\n===\n\n.. toctree::\n\n   a\n   b\n", encoding="utf-8")
    (source / "a.rst").write_text(
        "C++ API\n=======\n\n.. default-role:: cpp:any\n\n.. cpp:class:: Foo\n\nSee `Foo`.\n",
        encoding="utf-8",
    )
    (source / "b.rst").write_text("Python API\n==========\n\nOutput is stored in `*pStr`.\n", encoding="utf-8")
    output = tmp_path / "html"
    subprocess.run(  # noqa: S603 - trusted interpreter and test-generated paths
        [sys.executable, "-m", "sphinx", "-W", "-j", "1", "-b", "html", str(source), str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'href="#_CPPv43Foo"' in (output / "a.html").read_text(encoding="utf-8")
    assert "<cite>*pStr</cite>" in (output / "b.html").read_text(encoding="utf-8")
