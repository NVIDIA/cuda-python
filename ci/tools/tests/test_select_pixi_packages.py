# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protect source-build selection that could otherwise silently omit a root."""

import pytest

from ci.tools.bindings_config import BindingsConfig, BindingsPackage
from ci.tools.select_pixi_packages import select_pixi_packages

MAINTENANCE = BindingsPackage("maintenance_bindings", (12, 9, 1), "maintenance")
CURRENT = BindingsPackage("current_bindings", (13, 4, 2), "current")
CONFIG = BindingsConfig((CURRENT, MAINTENANCE), ("3.13",))


@pytest.mark.parametrize("package", CONFIG.package_roots, ids=lambda package: package.release_status)
@pytest.mark.parametrize("relative", ("cuda/bindings/driver.pyx", "pixi.lock"))
@pytest.mark.agent_authored(model="gpt-6")
def test_package_source_and_lock_changes_select_only_their_root(package, relative):
    selected = select_pixi_packages(CONFIG, paths=[f"{package.package_root}/{relative}"], linked_paths=set())

    assert selected == [package]


@pytest.mark.parametrize(
    "path",
    ("cuda_core/build_hooks.py", "cuda_python_test_helpers/pyproject.toml", ".github/workflows/ci.yml"),
)
@pytest.mark.agent_authored(model="gpt-6")
def test_shared_build_inputs_select_both_roots(path):
    selected = select_pixi_packages(CONFIG, paths=[path], linked_paths=set())

    assert selected == list(CONFIG.package_roots)


@pytest.mark.parametrize(
    "path",
    (
        f"{CURRENT.package_root}/docs/source/install.rst",
        f"{CURRENT.package_root}/cuda/bindings/AGENTS.md",
        "cuda_core/cuda/core/_device.pyx",
    ),
)
@pytest.mark.agent_authored(model="gpt-6")
def test_paths_outside_the_smoke_gate_skip_source_builds(path):
    assert select_pixi_packages(CONFIG, paths=[path], linked_paths=set()) == []


@pytest.mark.agent_authored(model="gpt-6")
def test_triggered_smoke_accounts_for_other_source_changes():
    selected = select_pixi_packages(
        CONFIG,
        paths=[f"{CURRENT.package_root}/pixi.toml", "cuda_core/cuda/core/_device.pyx"],
        linked_paths=set(),
    )

    assert selected == list(CONFIG.package_roots)


@pytest.mark.agent_authored(model="gpt-6")
def test_bindings_docs_do_not_select_another_root():
    selected = select_pixi_packages(
        CONFIG,
        paths=[f"{MAINTENANCE.package_root}/docs/source/install.rst", f"{CURRENT.package_root}/pixi.toml"],
        linked_paths=set(),
    )

    assert selected == [CURRENT]


@pytest.mark.agent_authored(model="gpt-6")
def test_gated_path_ignored_by_wheel_planner_selects_both_roots():
    selected = select_pixi_packages(
        CONFIG,
        paths=[f"{CURRENT.package_root}/cuda/bindings/README.md"],
        linked_paths=set(),
    )

    assert selected == list(CONFIG.package_roots)
