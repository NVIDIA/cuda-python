# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import os
import sys

import pytest

from cuda.pathfinder._utils import platform_aware
from cuda.pathfinder._utils.platform_aware import LINUX, WINDOWS_ARM64, WINDOWS_X64, current_platform


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_current_platform_matches_the_running_interpreter():
    platform = current_platform()

    assert (platform.os == "windows") == (sys.platform == "win32")
    assert platform in (LINUX, WINDOWS_X64, WINDOWS_ARM64)
    assert current_platform() is platform


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize(
    ("platform", "os_name", "windows_arch"),
    [(LINUX, "linux", None), (WINDOWS_X64, "windows", "x64"), (WINDOWS_ARM64, "windows", "arm64")],
)
def test_named_platforms(platform, os_name, windows_arch):
    assert platform.os == os_name
    assert platform.windows_arch == windows_arch


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize(("platform", "windows_arch"), [(LINUX, "x64"), (WINDOWS_X64, None)])
def test_platform_rejects_an_architecture_that_does_not_fit_the_os(platform, windows_arch):
    with pytest.raises(ValueError, match="windows_arch"):
        dataclasses.replace(platform, windows_arch=windows_arch)


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_the_two_windows_platforms_differ_only_in_architecture():
    differing = {
        field.name
        for field in dataclasses.fields(WINDOWS_X64)
        if getattr(WINDOWS_X64, field.name) != getattr(WINDOWS_ARM64, field.name)
    }
    assert differing == {"windows_arch", "lib_arch_check"}


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_conda_root_is_the_library_directory_on_windows_only():
    prefix = os.path.join(os.sep, "envs", "demo")

    assert LINUX.conda_root(prefix) == prefix
    assert WINDOWS_X64.conda_root(prefix) == os.path.join(prefix, "Library")
    assert WINDOWS_ARM64.conda_root(prefix) == os.path.join(prefix, "Library")


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize(
    ("sys_platform", "python_arch", "expected"),
    [("linux", None, LINUX), ("win32", "x64", WINDOWS_X64), ("win32", "arm64", WINDOWS_ARM64)],
)
def test_detection_reads_the_interpreter(monkeypatch, sys_platform, python_arch, expected):
    monkeypatch.setattr(sys, "platform", sys_platform)
    monkeypatch.setattr("cuda.pathfinder._utils.windows_arch.windows_python_arch", lambda: python_arch)

    assert platform_aware._detect_current_platform() == expected
