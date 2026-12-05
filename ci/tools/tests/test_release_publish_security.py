# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import re
from pathlib import Path

import pytest
import yaml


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


def _doc_is_eligible(condition, *, component, preparation, dependencies, cancelled):
    # Evaluate the actual workflow expression using its boolean/comparison
    # subset. Unknown syntax fails explicitly instead of assuming eligibility.
    context = {
        "!cancelled()": not cancelled,
        "github.repository_owner": "nvidia",
        "inputs.component": component,
        "needs.prepare-artifacts.result": preparation,
        "needs.test-cuda-python-dependencies.result": dependencies,
    }
    expression = condition.strip().removeprefix("${{").removesuffix("}}")
    expression = re.sub(
        r"!cancelled\(\)|github\.repository_owner|inputs\.component|needs\.[\w-]+\.result",
        lambda match: repr(context[match.group()]),
        expression,
    )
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
        _doc_is_eligible(
            jobs["doc"]["if"],
            component=component,
            preparation=preparation,
            dependencies=dependencies,
            cancelled=cancelled,
        )
        is eligible
    )
