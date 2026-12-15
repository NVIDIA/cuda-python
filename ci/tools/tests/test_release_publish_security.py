# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import hashlib
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import urllib.request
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


def _job_is_eligible(condition, context, *, all_ancestors_succeeded=True):
    # Evaluate the actual workflow expression using its boolean/comparison
    # subset. Unknown syntax fails explicitly instead of assuming eligibility.
    expression = condition.strip().removeprefix("${{").removesuffix("}}")
    # GitHub inserts success() when the expression omits a status function.
    if not all_ancestors_succeeded and not re.search(r"\b(?:success|failure|cancelled|always)\(\)", expression):
        return False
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
    smoke_conditions = {
        "inputs.component": component,
        "inputs.release-action": "full-release",
        "!cancelled()": True,
        "needs.check-release-notes.result": "success",
    }
    for smoke_name, publish_name in (("verify-testpypi", "publish-testpypi"), ("verify-pypi", "publish-pypi")):
        smoke = jobs[smoke_name]
        publisher_result = f"needs.{publish_name}.result"
        context = {**smoke_conditions, publisher_result: "success"}
        assert not _job_is_eligible(smoke["if"], {**context, "inputs.release-action": "dry-run"})
        assert publish_name in smoke["needs"]
        # Every component skips at least one ancestor (the metapackage dependency
        # tests or the Pathfinder draft). The publisher itself may still succeed.
        assert _job_is_eligible(smoke["if"], context, all_ancestors_succeeded=False) == smoke_expected
        for result in ("failure", "skipped"):
            assert not _job_is_eligible(smoke["if"], {**context, publisher_result: result})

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


@pytest.mark.parametrize(
    "component,job_name",
    [("cuda-python", "populate-paired-release-draft"), ("cuda-pathfinder", "finalize-pathfinder")],
)
@pytest.mark.agent_authored(model="GPT-6")
def test_github_release_jobs_allow_optional_skips_but_require_pypi(component, job_name):
    workflow = Path(__file__).resolve().parents[3] / ".github/workflows/release.yml"
    job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"][job_name]
    context = {
        "inputs.component": component,
        "inputs.release-action": "full-release",
        "!cancelled()": True,
        **{f"needs.{dependency}.result": "success" for dependency in job["needs"]},
    }
    assert _job_is_eligible(job["if"], context, all_ancestors_succeeded=False)
    assert not _job_is_eligible(job["if"], {**context, "needs.verify-pypi.result": "skipped"})


@pytest.mark.agent_authored(model="GPT-6")
def test_full_release_completion_detects_skipped_required_jobs():
    workflow = Path(__file__).resolve().parents[3] / ".github/workflows/release.yml"
    job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["check-full-release"]
    context = {
        "github.repository_owner": "nvidia",
        "inputs.component": "cuda-bindings",
        "inputs.release-action": "full-release",
        "!cancelled()": True,
        "needs.upload-archive.result": "success",
        "needs.verify-testpypi.result": "skipped",
        "needs.publish-pypi.result": "skipped",
        "needs.verify-pypi.result": "skipped",
        "needs.populate-paired-release-draft.result": "skipped",
        "needs.finalize-pathfinder.result": "skipped",
    }
    assert _job_is_eligible(job["if"], context, all_ancestors_succeeded=False)
    complete = job["steps"][0]["env"]["RELEASE_COMPLETE"]
    assert not _job_is_eligible(complete, context)
    for dependency in ("verify-testpypi", "publish-pypi", "verify-pypi"):
        context[f"needs.{dependency}.result"] = "success"
    assert _job_is_eligible(complete, context)


@pytest.mark.agent_authored(model="GPT-6")
def test_testpypi_release_retry_requires_matching_wheel_digests(tmp_path, monkeypatch):
    workflow = Path(__file__).resolve().parents[3] / ".github/workflows/release.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    verify = next(
        step for step in jobs["prepare-artifacts"]["steps"] if step["name"] == "Verify existing TestPyPI wheel digests"
    )
    script = tmp_path / "verify.py"
    script.write_text(verify["run"], encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RELEASE_COMPONENT", "cuda-bindings")
    monkeypatch.setenv("VERSION", "1.2.3")

    wheels = tmp_path / "release/wheels"
    wheels.mkdir(parents=True)
    wheel = wheels / "cuda_bindings-1.2.3-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    published = {"urls": [{"filename": wheel.name, "digests": {"sha256": hashlib.sha256(b"wheel").hexdigest()}}]}

    def open_testpypi(url, *, timeout):
        assert url == "https://test.pypi.org/pypi/cuda-bindings/1.2.3/json"
        return io.BytesIO(json.dumps(published).encode())

    monkeypatch.setattr(urllib.request, "urlopen", open_testpypi)
    runpy.run_path(str(script), run_name="__main__")

    wheel.write_bytes(b"different wheel with the same filename")
    with pytest.raises(SystemExit, match="TestPyPI files do not match"):
        runpy.run_path(str(script), run_name="__main__")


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
