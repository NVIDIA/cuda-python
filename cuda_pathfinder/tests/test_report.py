# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the report printed by ``python -m cuda.pathfinder``."""

import re
import subprocess
import sys

import pytest

import cuda.pathfinder as pathfinder
from cuda.pathfinder import _report
from cuda.pathfinder._report import Row, Section


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_report_lists_each_component_with_where_it_was_found():
    sections = [
        Section(
            "Dynamic libraries",
            (
                Row("cudart", "/opt/cuda/lib64/libcudart.so.13", "CUDA_PATH"),
                Row("not_a_real_lib", miss_reason="No such file: libnot_a_real_lib.so"),
            ),
        ),
        Section("Binary utilities", (Row("nvcc", "/opt/cuda/bin/nvcc"),)),
    ]

    report = _report.format_report(sections, verbose=False)

    assert f"cuda.pathfinder {pathfinder.__version__}" in report
    assert "Dynamic libraries\n" in report
    assert "  cudart          CUDA_PATH  /opt/cuda/lib64/libcudart.so.13\n" in report
    assert "  not_a_real_lib  not found\n" in report
    assert "  nvcc  found  /opt/cuda/bin/nvcc\n" in report
    assert "No such file" not in report
    assert report.endswith("Found 2 of 3 components.")


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_verbose_report_adds_the_reason_for_a_miss():
    sections = [Section("Static libraries", (Row("cudadevrt", miss_reason="line one\n\nline two\n"),))]

    report = _report.format_report(sections, verbose=True)

    assert "  cudadevrt  not found\n      line one\n      line two\n" in report


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_report_escapes_control_characters_in_paths_and_reasons(monkeypatch):
    monkeypatch.setenv("CUDA_PATH", "/opt/cuda\x1b[2J")
    sections = [
        Section(
            "Dynamic libraries",
            (
                Row("cudart", "/opt/\rcuda/libcudart.so.13", "CUDA_PATH"),
                Row("nvrtc", miss_reason="listdir:\n    evil\x1b[1A.so\n"),
            ),
        )
    ]

    report = _report.format_report(sections, verbose=True)

    assert "\x1b" not in report
    assert "\r" not in report
    assert "  CUDA_PATH     /opt/cuda\\x1b[2J\n" in report
    assert "  cudart  CUDA_PATH  /opt/\\rcuda/libcudart.so.13\n" in report
    assert "  nvrtc   not found\n      listdir:\n          evil\\x1b[1A.so\n" in report


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_report_shows_the_environment_variables_that_steer_the_search(monkeypatch):
    monkeypatch.setenv("CUDA_PATH", "/opt/cuda")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setenv("CONDA_PREFIX", "")

    report = _report.format_report([], verbose=False)

    assert "  CUDA_PATH     /opt/cuda\n" in report
    assert "  CUDA_HOME     (not set)\n" in report
    assert "  CONDA_PREFIX  (not set)\n" in report


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_collect_sections_turns_hits_and_misses_into_rows(mocker):
    loaded = pathfinder.LoadedDL("/opt/cuda/lib64/libcudart.so.13", False, 1, "CUDA_PATH")

    def load(name):
        if name == "cudart":
            return loaded
        raise pathfinder.DynamicLibNotFoundError(f"cannot find {name}")

    mocker.patch.object(pathfinder, "load_nvidia_dynamic_lib", side_effect=load)
    mocker.patch.object(pathfinder, "locate_nvidia_header_directory", return_value=None)
    mocker.patch.object(pathfinder, "find_nvidia_binary_utility", return_value="/opt/cuda/bin/tool")
    mocker.patch.object(pathfinder, "locate_static_lib", side_effect=pathfinder.StaticLibNotFoundError("no static lib"))
    mocker.patch.object(
        pathfinder,
        "locate_bitcode_lib",
        return_value=pathfinder.LocatedBitcodeLib("device", "/opt/cuda/nvvm/libdevice/x.bc", "x.bc", "conda"),
    )

    libs, headers, binaries, static_libs, bitcode_libs = _report.collect_sections()

    rows = {row.name: row for row in libs.rows}
    assert rows["cudart"] == Row("cudart", "/opt/cuda/lib64/libcudart.so.13", "CUDA_PATH")
    assert rows["nvrtc"] == Row("nvrtc", miss_reason="cannot find nvrtc")
    assert [row.name for row in libs.rows] == sorted(rows)
    assert Row("cudart") in headers.rows
    assert Row("nvcc", "/opt/cuda/bin/tool") in binaries.rows
    assert static_libs.rows == (Row("cudadevrt", miss_reason="no static lib"),)
    assert Row("device", "/opt/cuda/nvvm/libdevice/x.bc", "conda") in bitcode_libs.rows


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_a_lookup_that_fails_becomes_an_error_row_and_the_report_goes_on(mocker):
    def load(name):
        if name == "cupti":
            raise RuntimeError("Failed to load DLL at C:\\cuda\\cupti64_13.dll: Windows error 126")
        raise pathfinder.DynamicLibNotFoundError(f"cannot find {name}")

    mocker.patch.object(pathfinder, "load_nvidia_dynamic_lib", side_effect=load)
    mocker.patch.object(pathfinder, "locate_nvidia_header_directory", side_effect=ChildProcessError("probe timed out"))
    mocker.patch.object(pathfinder, "find_nvidia_binary_utility", return_value=None)
    mocker.patch.object(pathfinder, "locate_static_lib", side_effect=pathfinder.StaticLibNotFoundError("no"))
    mocker.patch.object(pathfinder, "locate_bitcode_lib", side_effect=pathfinder.BitcodeLibNotFoundError("no"))

    sections = _report.collect_sections()
    report = _report.format_report(sections, verbose=False)

    libs = {row.name: row for row in sections[0].rows}
    assert libs["cupti"].is_error
    assert not libs["cudart"].is_error
    assert all(row.is_error for row in sections[1].rows)
    # An error is shown with its reason even without -v; a plain miss is not.
    # The column width follows the longest library name, which differs by platform.
    assert re.search(r"^  cupti +error$", report, flags=re.MULTILINE)
    assert "      RuntimeError: Failed to load DLL at C:\\cuda\\cupti64_13.dll: Windows error 126\n" in report
    assert "      ChildProcessError: probe timed out\n" in report
    assert "cannot find" not in report
    assert f" {1 + len(sections[1].rows)} failed with an error." in report


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_python_dash_m_prints_the_report_and_exits_zero(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "cuda.pathfinder"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        # Not the source tree: "-m" puts the working directory first on sys.path, and the
        # child must import the same installed package as this process.
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(f"cuda.pathfinder {pathfinder.__version__}\n")
    for title in ("Dynamic libraries", "Headers", "Binary utilities", "Static libraries", "Bitcode libraries"):
        assert f"\n{title}\n" in result.stdout
