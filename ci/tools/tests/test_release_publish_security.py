# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from wheel.wheelfile import WheelFile


@pytest.mark.agent_authored(model="GPT-6")
def test_release_publishers_do_not_execute_repository_or_dependency_code():
    workflow = Path(__file__).resolve().parents[3] / ".github/workflows/release.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    docs = yaml.safe_load(workflow.with_name("build-docs.yml").read_text(encoding="utf-8"))["jobs"]["build"]
    for builder in (jobs["prepare-artifacts"], docs):
        assert "write" not in builder["permissions"].values()
    assert "environment" not in jobs["prepare-artifacts"]

    # These jobs can request the trusted-publishing identity. A venv would not
    # isolate dependency installation or repository code from that authority.
    allowed_actions = {"actions/download-artifact", "pypa/gh-action-pypi-publish"}
    for name in ("publish-testpypi", "publish-pypi"):
        for step in jobs[name]["steps"]:
            assert "run" not in step
            assert step["uses"].split("@", 1)[0] in allowed_actions


def _job_is_eligible(condition, context):
    # Evaluate the actual workflow expression using its boolean/comparison
    # subset. Unknown syntax fails explicitly instead of assuming eligibility.
    expression = condition.strip().removeprefix("${{").removesuffix("}}")
    tokens = "|".join(re.escape(variable) for variable in context)
    expression = re.sub(tokens, lambda match: repr(context[match.group()]), expression)
    expression = " ".join(expression.replace("&&", " and ").replace("||", " or ").split())

    def evaluate(node):
        match node:
            case ast.BoolOp(op=ast.And(), values=values):
                return all(evaluate(value) for value in values)
            case ast.BoolOp(op=ast.Or(), values=values):
                return any(evaluate(value) for value in values)
            case ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]):
                return evaluate(left) == evaluate(right)
            case ast.Compare(left=left, ops=[ast.NotEq()], comparators=[right]):
                return evaluate(left) != evaluate(right)
            case _:
                return ast.literal_eval(node)

    return evaluate(ast.parse(expression, mode="eval").body)


@pytest.mark.parametrize(
    "component,preparation,dependencies,cancelled,eligible",
    [
        ("cuda-python", "success", "success", False, True),
        ("cuda-python", "failure", "success", False, False),
        ("cuda-python", "success", "failure", False, False),
        ("cuda-python", "skipped", "success", False, False),
        ("cuda-python", "success", "skipped", False, False),
        ("cuda-core", "success", "skipped", False, True),
        ("cuda-core", "failure", "skipped", False, False),
        ("cuda-python", "success", "success", True, False),
        ("cuda-core", "success", "skipped", True, False),
    ],
)
@pytest.mark.agent_authored(model="gpt-6")
def test_release_docs_wait_for_wheel_and_dependency_validation(
    component, preparation, dependencies, cancelled, eligible
):
    workflow = Path(__file__).resolve().parents[3] / ".github/workflows/release.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]

    def ancestors(name):
        dependencies = jobs[name].get("needs", [])
        if isinstance(dependencies, str):
            dependencies = [dependencies]
        return set(dependencies).union(*(ancestors(dependency) for dependency in dependencies))

    assert {"prepare-artifacts", "test-cuda-python-dependencies"} <= ancestors("doc")
    assert (
        _job_is_eligible(
            jobs["doc"]["if"],
            {
                "!cancelled()": not cancelled,
                "github.repository_owner": "nvidia",
                "inputs.component": component,
                "needs.prepare-artifacts.result": preparation,
                "needs.test-cuda-python-dependencies.result": dependencies,
            },
        )
        is eligible
    )


@pytest.mark.parametrize("component", ["cuda-bindings", "cuda-python", "cuda-pathfinder", "cuda-core"])
@pytest.mark.agent_authored(model="GPT-6")
def test_testpypi_smoke_gates_production_upload(component):
    workflow = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "release.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]

    smoke_expected = component != "cuda-core"
    smoke_conditions = {"inputs.component": component, "inputs.release-action": "full-release"}
    for smoke_name, publish_name in (("verify-testpypi", "publish-testpypi"), ("verify-pypi", "publish-pypi")):
        smoke = jobs[smoke_name]
        assert _job_is_eligible(smoke["if"], smoke_conditions) == smoke_expected
        assert not _job_is_eligible(smoke["if"], {**smoke_conditions, "inputs.release-action": "dry-run"})
        assert publish_name in smoke["needs"]

    publish_pypi = jobs["publish-pypi"]
    assert "verify-testpypi" in publish_pypi["needs"]
    context = {
        **smoke_conditions,
        "!cancelled()": True,
        "needs.prepare-artifacts.result": "success",
        "needs.publish-testpypi.result": "success",
    }
    assert _job_is_eligible(publish_pypi["if"], {**context, "needs.verify-testpypi.result": "success"})
    assert _job_is_eligible(publish_pypi["if"], {**context, "needs.verify-testpypi.result": "failure"}) == (
        not smoke_expected
    )


@pytest.mark.agent_authored(model="GPT-6")
def test_testpypi_smoke_requires_target_index_wheel(tmp_path):
    workflow = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "release.yml"
    smoke = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["verify-testpypi"]
    download = next(step for step in smoke["steps"] if step.get("id") == "wheel")

    target = tmp_path / "target"
    other = tmp_path / "production"
    for index in (target, other):
        (index / "cuda-pathfinder").mkdir(parents=True)
    wheel_name = "cuda_pathfinder-1.2.3-py3-none-any.whl"
    wheel = other / "cuda-pathfinder" / wheel_name
    dist_info = "cuda_pathfinder-1.2.3.dist-info"
    with WheelFile(wheel, "w") as fixture:
        fixture.writestr(f"{dist_info}/METADATA", "Metadata-Version: 2.1\nName: cuda-pathfinder\nVersion: 1.2.3\n")
        fixture.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")

    page = f'<a href="{wheel_name}">{wheel_name}</a>'
    (other / "cuda-pathfinder" / "index.html").write_text(page, encoding="utf-8")
    target_page = target / "cuda-pathfinder" / "index.html"
    target_page.write_text("", encoding="utf-8")

    # Skip propagation delays while exercising the actual pip and workflow script.
    skip_sleep = tmp_path / "sleep"
    skip_sleep.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    skip_sleep.chmod(0o755)
    output = tmp_path / "output"
    env = {
        **os.environ,
        **download["env"],
        "PATH": os.pathsep.join((str(tmp_path), str(Path(sys.executable).parent), os.environ["PATH"])),
        "COMPONENT": "cuda-pathfinder",
        "VERSION": "1.2.3",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
        "INDEX_URL": target.as_uri(),
        "PIP_EXTRA_INDEX_URL": other.as_uri(),
    }
    bash = shutil.which("bash")
    assert bash is not None
    command = [bash, "--noprofile", "--norc", "-euo", "pipefail", "-c", download["run"]]
    missing = subprocess.run(command, env=env, check=False, capture_output=True, text=True)  # noqa: S603
    assert missing.returncode == 1
    assert f"Could not download cuda-pathfinder==1.2.3 from {target.as_uri()}" in missing.stdout
    assert not output.exists()

    target_page.write_text(page, encoding="utf-8")
    shutil.copyfile(wheel, target_page.parent / wheel_name)
    available = subprocess.run(command, env=env, check=False, capture_output=True, text=True)  # noqa: S603
    assert available.returncode == 0, available.stderr
    key, downloaded_path = output.read_text(encoding="utf-8").strip().split("=", 1)
    assert key == "path"
    assert Path(downloaded_path).read_bytes() == wheel.read_bytes()
