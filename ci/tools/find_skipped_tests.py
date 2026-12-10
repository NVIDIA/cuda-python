#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Report tests that never run in CI and compare them with the source markers.

Analyzes one successful ci-nightly.yml run together with the successful ci.yml
run whose wheels and commit it tested, so both runs and the source tree come
from the same commit. Reports tests that were skipped in every wheel-based
test configuration across both runs; sdist-based test jobs are excluded. Test
ids are qualified by the package directory pytest ran in (e.g.
``cuda_bindings_12/tests/...``), so the two bindings majors are tracked
separately.

The result is compared with the ``@pytest.mark.known_to_never_run_in_ci`` markers in
the tested commit, giving two lists: never-run tests without a marker (new
gaps) and markers on tests that ran (stale markers).

Needs a GitHub token in GH_TOKEN or GITHUB_TOKEN (or a `gh` login), and a
git checkout of the repository.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# requests and urllib3 are dependencies of PyGithub.
import requests
from github import Auth, Github, GithubRetry
from github.Issue import Issue
from github.Repository import Repository
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

DEFAULT_REPO = "NVIDIA/cuda-python"
NIGHTLY_WORKFLOW = "ci-nightly.yml"
CI_WORKFLOW = "ci.yml"
# ci-nightly.yml's find-wheels job logs the ci.yml run whose wheels and commit
# the nightly tests.
NIGHTLY_SOURCE_JOB = "find-wheels"
NIGHTLY_SOURCE_LINE = re.compile(r"Found run ID: (?P<run_id>\d+) \(sha (?P<sha>[0-9a-f]+)\)")

# The pytest marker for a test that no CI configuration runs, on a test
# function or class: @pytest.mark.known_to_never_run_in_ci(reason=..., cases=[...]).
# Both arguments are optional; cases are fnmatch patterns that limit the
# marker to the parameter cases whose pytest id matches one of them.
MARKER_NAME = "known_to_never_run_in_ci"
MARKER_ARGUMENTS = ("reason", "cases")

SCOPE_NOTE = (
    "This report covers only the tests run in GitHub's CI: the analyzed nightly and the CI run it "
    "tested. A test that runs only elsewhere is listed as never run."
)

# Entries per list in the issue; the job summary always has the full lists.
ISSUE_LIST_LIMIT = 100
# Tests listed per stale marker.
STALE_EXAMPLES = 5

# The tracking issue is found by this hidden marker in its body; a second
# marker records the fingerprint of the report it shows.
ISSUE_MARKER = "<!-- cuda-python-never-run-tests -->"
ISSUE_FINGERPRINT = "<!-- cuda-python-never-run-tests-fingerprint:{} -->"
ISSUE_TITLE = "[CI] Tests that never run in CI"
ISSUE_LABELS = ["CI/CD", "test"]
ISSUE_INTRO = (
    "This issue tracks tests that never run in CI, and `@pytest.mark.known_to_never_run_in_ci` markers on "
    "tests that do run. It is updated after each successful scheduled nightly by "
    "`ci-never-run-tests.yml`, gets a comment when its contents change, and is closed automatically "
    "when there is nothing left to act on. Background: #2077."
)

# Retry server errors on reads only: a retried write could post twice.
GITHUB_RETRY = GithubRetry(allowed_methods=frozenset({"GET"}))
LOG_RETRY = Retry(total=4, backoff_factor=2, status_forcelist=(500, 502, 503, 504))

ANSI_ESCAPE = re.compile(r"\x1B\[[0-9;]*[A-Za-z]")
PYTEST_OUTCOMES = (
    "PASSED",
    "FAILED",
    "ERROR",
    "SKIPPED",
    "XFAIL",
    "XPASS",
    "SUBPASSED",
    "SUBFAILED",
    "SUBERROR",
    "SUBSKIPPED",
    "SUBXFAIL",
    "SUBXPASS",
)
# Free-threaded jobs interleave output from parallel threads: a node id can
# start mid-line or be printed twice in a row, several progress markers can
# precede the outcome, and the outcome can run into the next thread's output
# ("PASSEDPARALLEL PASSED", "PASSEDtests/..."). An id never extends across the
# start of another one, and one line can hold several results.
PYTEST_RESULT = re.compile(
    r"(tests/\S*?\.py::(?:(?!\stests/\S*?\.py::).)+?)\s+(?:\[\s*\d+%\]\s*)*(?:PARALLEL\s+)?"
    r"(" + "|".join(PYTEST_OUTCOMES) + r")(?=[\s(\[]|PARALLEL|tests/|$)"
)
# pytest prints "rootdir: <path>" when a session starts. The package directory
# in that path names the suite (and bindings major) of the results that follow;
# the group is empty for a third-party suite, e.g. numba-cuda's in nightly CI.
PYTEST_ROOTDIR = re.compile(r"\brootdir: (?:\S*?/(cuda_bindings_\d+|cuda_core|cuda_pathfinder|cuda_python)(?=/|\s|$))?")
# The nightly-cuda-core jobs also run the released cuda-core's tests, checked
# out from its tag into this directory by test-wheel-{linux,windows}.yml. They
# come from another commit, so they are treated like a third-party suite.
RELEASED_TESTS_DIR = "/cuda-core-released/"
# Scheduled CI repeats every test with pytest-repeat ("--count=5" in the job's
# PYTEST_ADDOPTS), which appends "-<i>-<count>" to each parameter id, or adds
# "[<i>-<count>]" to an unparametrized test.
PYTEST_REPEAT_COUNT = re.compile(r"--count[= ](\d+)")
# "##[group]Run <command>" opens each step of a job log.
GHA_STEP_START = re.compile(r"##\[group\]Run ")
# Parameter id pytest uses for an empty parameter set; not a real test.
EMPTY_PARAMETER_SET = "[NOTSET]"
# One test per suite that is always skipped. Each must be reported as skipped
# everywhere; its absence means that suite did not run or its log was not parsed.
CANARY_TESTS = (
    "cuda_bindings_12/tests/test_cuda.py::test_always_skip",
    "cuda_bindings_13/tests/test_cuda.py::test_always_skip",
    "cuda_core/tests/test_device.py::test_always_skip",
    "cuda_pathfinder/tests/test_load_nvidia_dynamic_lib.py::test_always_skip",
)
# A result id: the test function's node id, then optional parameter id in
# brackets, then optional subtest description, e.g.
# "cuda_core/tests/test_x.py::TestA::test_b[4-5] (device_index=0)".
TEST_ID = re.compile(r"(?P<function>[^\[\s]+)(?:\[(?P<params>.*?)\](?=\s|$))?")


class CheckerError(Exception):
    """The runs or sources cannot be analyzed; the message explains why."""


@dataclasses.dataclass(frozen=True)
class WorkflowRun:
    workflow_file: str
    run_id: int
    run_url: str
    head_sha: str
    created_at: str


@dataclasses.dataclass(frozen=True)
class LogResults:
    """Pytest results parsed from one job log, keyed by suite-qualified node id."""

    skipped: set[str]
    # Tests that ran, apart from a passing parent of subtests (see ``passed``).
    non_skipped: set[str]
    # Tests reported PASSED. Pytest reports a passing parent even when every
    # subtest skipped, so a pass is evidence of a run only for a test that
    # reports no subtest outcomes, in this log or any other: pytest-run-parallel
    # prints "PARALLEL PASSED" without the subtest lines. A test whose subtests
    # run only in such a job is therefore reported as never-run; that is
    # deliberate, because the opposite rule would silently hide real gaps.
    passed: set[str]
    # Tests that reported subtest outcomes.
    subtests: set[str]
    # Number of pytest sessions started in the log, for any project.
    pytest_sessions: int


@dataclasses.dataclass(frozen=True)
class ConfigResult:
    """The results of one configuration: the jobs of one caller job in one run."""

    workflow_file: str
    name: str
    jobs: int
    # Tests skipped in some job of the configuration and run in none.
    skipped: set[str]
    # As in LogResults, over the jobs of the configuration.
    non_skipped: set[str]
    passed: set[str]
    subtests: set[str]
    # Jobs whose results are missing: the log could not be downloaded, or it
    # shows no pytest session. Tests that only run in such a job look never-run.
    incomplete_jobs: list[str] = dataclasses.field(default_factory=list)

    @property
    def analyzed(self) -> bool:
        """False when the logs hold no cuda-python results, e.g. nightly-numba-cuda."""
        return bool(self.skipped or self.non_skipped or self.passed)


@dataclasses.dataclass(frozen=True)
class ConfigSummary:
    """What the report shows about one configuration."""

    workflow_file: str
    name: str
    jobs: int
    skipped: int
    analyzed: bool


@dataclasses.dataclass(frozen=True)
class Marker:
    """A known_to_never_run_in_ci marker and the test function or class it decorates."""

    path: str
    line: int
    # Node id of the test function or class, e.g.
    # "cuda_core/tests/test_x.py::TestA::test_b" or "cuda_core/tests/test_x.py::TestA".
    test: str
    reason: str = ""
    # fnmatch patterns for the parameter ids it covers; empty covers every case.
    cases: tuple[str, ...] = ()

    @property
    def location(self) -> str:
        return f"{self.path}:{self.line}"

    def describe(self) -> str:
        if not self.cases:
            return f"`{self.test}`"
        return f"`{self.test}` (cases: {', '.join(f'`{case}`' for case in self.cases)})"

    def covers(self, test_id: str) -> bool:
        match = TEST_ID.match(test_id)
        if match is None:
            return False
        # A marker on a class covers its test methods.
        function = match["function"]
        if function != self.test and not function.startswith(f"{self.test}::"):
            return False
        if not self.cases:
            return True
        params = match["params"]
        return params is not None and any(fnmatch.fnmatchcase(params, case) for case in self.cases)


@dataclasses.dataclass(frozen=True)
class StaleMarker:
    marker: Marker
    # Tests the marker covers that ran in at least one configuration.
    ran: list[str]


@dataclasses.dataclass(frozen=True)
class Comparison:
    # Never-run tests that no marker covers.
    new_gaps: list[str]
    # Markers covering a test that ran.
    stale: list[StaleMarker]
    # Markers covering no test that any configuration reported.
    dangling: list[Marker]
    # Never-run tests, each with the markers that cover it.
    never_run: dict[str, list[Marker]]


@dataclasses.dataclass
class Report:
    runs: list[WorkflowRun] = dataclasses.field(default_factory=list)
    # The commit that every analyzed run tested.
    commit: str = ""
    configs: list[ConfigSummary] = dataclasses.field(default_factory=list)
    comparison: Comparison | None = None
    # Problems that make the report unreliable, including incomplete results;
    # the check fails, and the tracking issue stays open.
    failures: list[str] = dataclasses.field(default_factory=list)

    @property
    def actionable(self) -> bool:
        if self.failures:
            return True
        return self.comparison is not None and bool(self.comparison.new_gaps or self.comparison.stale)

    def fingerprint(self) -> str:
        """Identify the actionable content, ignoring run ids and line numbers."""
        state: dict[str, object] = {"failures": self.failures}
        if self.comparison is not None:
            state["new_gaps"] = self.comparison.new_gaps
            state["stale"] = [[item.marker.test, list(item.marker.cases), item.ran] for item in self.comparison.stale]
        encoded = json.dumps(state, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> Report:
        data = json.loads(text)

        def marker(item: dict) -> Marker:
            return Marker(**{**item, "cases": tuple(item["cases"])})

        comparison = None
        if data["comparison"] is not None:
            saved = data["comparison"]
            comparison = Comparison(
                new_gaps=saved["new_gaps"],
                stale=[StaleMarker(marker=marker(item["marker"]), ran=item["ran"]) for item in saved["stale"]],
                dangling=[marker(item) for item in saved["dangling"]],
                never_run={test: [marker(item) for item in found] for test, found in saved["never_run"].items()},
            )
        return cls(
            runs=[WorkflowRun(**run) for run in data["runs"]],
            commit=data["commit"],
            configs=[ConfigSummary(**config) for config in data["configs"]],
            comparison=comparison,
            failures=data["failures"],
        )


def run_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    git_exe = shutil.which("git")
    if not git_exe:
        raise RuntimeError("Could not find 'git' executable in PATH")
    return subprocess.run(  # noqa: S603
        [git_exe, *args],
        capture_output=True,
        text=True,
        check=check,
    )


def github_token() -> str:
    """A token from the environment, or else from a local `gh` login."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    gh_exe = shutil.which("gh")
    if not gh_exe:
        raise RuntimeError("Set GH_TOKEN or GITHUB_TOKEN, or log in with the GitHub CLI (`gh auth login`)")
    return subprocess.run([gh_exe, "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603


def open_repo(name: str) -> Repository:
    return Github(auth=Auth.Token(github_token()), retry=GITHUB_RETRY, per_page=100).get_repo(name)


class LogFetcher:
    """Downloads job logs, retrying server errors."""

    def __init__(self, repo: Repository) -> None:
        self.repo = repo
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=LOG_RETRY))

    def fetch(self, job_id: int) -> str | None:
        # logs_url() returns a short-lived signed URL that needs no token.
        response = self.session.get(self.repo.get_workflow_job(job_id).logs_url(), timeout=120)
        if not response.ok:
            return None
        return response.text


def get_run(repo: Repository, run_id: int, expected_workflow: str) -> WorkflowRun:
    """Return a run of the expected workflow, which must have succeeded."""
    run = repo.get_workflow_run(run_id)
    workflow_file = Path(run.path).name
    if workflow_file != expected_workflow:
        raise CheckerError(f"Run {run_id} is a {workflow_file} run, not {expected_workflow}.")
    if run.conclusion != "success":
        raise CheckerError(f"The {expected_workflow} run concluded {run.conclusion!r}, not 'success'.")
    return WorkflowRun(
        workflow_file=workflow_file,
        run_id=run.id,
        run_url=run.html_url,
        head_sha=run.head_sha,
        created_at=run.created_at.isoformat(),
    )


def find_tested_ci_run(repo: Repository, logs: LogFetcher, nightly_run_id: int) -> tuple[int, str]:
    """Return the ci.yml run id and abbreviated commit a nightly run tested."""
    jobs = [job for job in repo.get_workflow_run(nightly_run_id).jobs() if job.name == NIGHTLY_SOURCE_JOB]
    if len(jobs) != 1:
        raise CheckerError(f"The {NIGHTLY_WORKFLOW} run has {len(jobs)} `{NIGHTLY_SOURCE_JOB}` jobs, not 1.")
    log = logs.fetch(jobs[0].id)
    if log is None:
        raise CheckerError(f"The log of the {NIGHTLY_WORKFLOW} `{NIGHTLY_SOURCE_JOB}` job could not be downloaded.")
    matches = {(int(match["run_id"]), match["sha"]) for match in NIGHTLY_SOURCE_LINE.finditer(log)}
    if len(matches) != 1:
        raise CheckerError(
            f"The {NIGHTLY_WORKFLOW} `{NIGHTLY_SOURCE_JOB}` log names {len(matches)} {CI_WORKFLOW} runs, not 1."
        )
    return matches.pop()


def latest_nightly_run_id(repo: Repository) -> int:
    """Return the latest successful scheduled nightly run on main."""
    runs = repo.get_workflow(NIGHTLY_WORKFLOW).get_runs(branch="main", event="schedule", status="success")
    if runs.totalCount == 0:
        raise CheckerError(f"No successful scheduled {NIGHTLY_WORKFLOW} run on main was found.")
    return runs[0].id


def select_runs(repo: Repository, logs: LogFetcher, nightly_run_id: int | None) -> tuple[WorkflowRun, WorkflowRun]:
    """Return a successful nightly run and the successful CI run it tested."""
    if nightly_run_id is None:
        nightly_run_id = latest_nightly_run_id(repo)
    nightly = get_run(repo, nightly_run_id, NIGHTLY_WORKFLOW)
    ci_run_id, ci_sha = find_tested_ci_run(repo, logs, nightly.run_id)
    ci = get_run(repo, ci_run_id, CI_WORKFLOW)
    if not ci.head_sha.startswith(ci_sha):
        raise CheckerError(f"The nightly tested {ci_sha}, but its {CI_WORKFLOW} run built {ci.head_sha}.")
    return nightly, ci


def is_test_config_job(job_name: str) -> bool:
    """True if the job appears to be a wheel-based test configuration."""
    lower = job_name.lower()
    if "sdist" in lower or "check status" in lower or "check job status" in lower:
        return False
    # The matrix-setup job of each reusable test workflow runs no tests.
    if job_name.endswith(" / compute-matrix"):
        return False
    return job_name.startswith(("Test ", "Nightly "))


def strip_repeat(node_id: str, count: int) -> str:
    """Remove the pytest-repeat suffix, so repeats are one test across runs."""
    if count < 2:
        return node_id
    suffix = re.search(rf"(\[|-)\d+-{count}\]$", node_id)
    if suffix is None:
        return node_id
    if suffix.group(1) == "[":
        return node_id[: suffix.start()]
    return node_id[: suffix.start()] + "]"


def parse_log(text: str) -> LogResults:
    """Parse the pytest results in one job log.

    Each node id is qualified by the package directory of the pytest session
    it ran in (e.g. ``cuda_bindings_12/tests/test_x.py::test_y``), so the same
    test in two bindings roots is tracked separately.
    """
    skipped: set[str] = set()
    non_skipped: set[str] = set()
    passed: set[str] = set()
    subtests: set[str] = set()
    sessions = 0
    suite = ""
    repeat_count = 1

    for raw_line in text.splitlines():
        line = ANSI_ESCAPE.sub("", raw_line).replace("\\", "/")
        if repeat := PYTEST_REPEAT_COUNT.search(line):
            repeat_count = int(repeat.group(1))
        if GHA_STEP_START.search(line):
            suite = ""
            continue
        if rootdir := PYTEST_ROOTDIR.search(line):
            sessions += 1
            suite = rootdir.group(1) or ""
            if RELEASED_TESTS_DIR in line:
                suite = ""
            continue
        # Only results from a cuda-python package's own pytest session count.
        if not suite:
            continue

        for result in PYTEST_RESULT.finditer(line):
            node_id, outcome = result.groups()
            node_id = strip_repeat(node_id, repeat_count)
            if node_id.endswith(EMPTY_PARAMETER_SET):
                continue
            test_id = f"{suite}/{node_id}"
            match outcome:
                case "SKIPPED" | "SUBSKIPPED":
                    skipped.add(test_id)
                case "PASSED":
                    passed.add(test_id)
                case _:
                    non_skipped.add(test_id)
            if outcome.startswith("SUB"):
                subtests.add(test_id)

    return LogResults(skipped, non_skipped, passed, subtests, pytest_sessions=sessions)


def load_configs(repo: Repository, logs: LogFetcher, run: WorkflowRun) -> list[ConfigResult]:
    """Parse the logs of a run's test jobs, grouped by configuration."""
    print(f"Loading jobs for {run.workflow_file} run {run.run_id}...", file=sys.stderr)
    grouped: dict[str, list[tuple[int, str]]] = {}
    for job in repo.get_workflow_run(run.run_id).jobs():
        # Only consider jobs that actually executed and finished. Skipped or
        # cancelled jobs include the still-templated job name (e.g. when a
        # reusable workflow was skipped before matrix expansion), which would
        # otherwise show up as a bogus configuration.
        if job.conclusion not in ("success", "failure") or not is_test_config_job(job.name):
            continue
        # Reusable-workflow jobs look like "<caller> / <called>"; group by caller.
        grouped.setdefault(job.name.split(" / ", 1)[0], []).append((job.id, job.name))

    configs = []
    for name, jobs in sorted(grouped.items()):
        print(f"  Analyzing {name} ({len(jobs)} job(s))...", file=sys.stderr)
        skipped: set[str] = set()
        non_skipped: set[str] = set()
        passed: set[str] = set()
        subtests: set[str] = set()
        incomplete_jobs: list[str] = []
        for job_id, job_name in jobs:
            text = logs.fetch(job_id)
            if text is None:
                incomplete_jobs.append(f"`{run.workflow_file} / {job_name}`: its log could not be downloaded")
                continue
            results = parse_log(text)
            skipped |= results.skipped
            non_skipped |= results.non_skipped
            passed |= results.passed
            subtests |= results.subtests
            if results.pytest_sessions == 0:
                incomplete_jobs.append(f"`{run.workflow_file} / {job_name}`: its log shows no pytest session")
        configs.append(
            ConfigResult(
                workflow_file=run.workflow_file,
                name=name,
                jobs=len(jobs),
                # A sharded test may appear in only some of the jobs.
                skipped=skipped - non_skipped - (passed - subtests),
                non_skipped=non_skipped,
                passed=passed,
                subtests=subtests,
                incomplete_jobs=incomplete_jobs,
            )
        )
    return configs


def parse_markers(path: str, source: str) -> tuple[list[Marker], list[str]]:
    """Find the known_to_never_run_in_ci markers in one test module, and any malformed ones."""
    tree = ast.parse(source, filename=path)
    markers: list[Marker] = []
    errors: list[str] = []
    # The marker attribute nodes that decorate a test function or class.
    decorating: set[int] = set()

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            test = f"{prefix}::{child.name}"
            for decorator in child.decorator_list:
                call = None
                target = decorator
                if isinstance(decorator, ast.Call):
                    call, target = decorator, decorator.func
                if not (isinstance(target, ast.Attribute) and target.attr == MARKER_NAME):
                    continue
                decorating.add(id(target))
                arguments: dict[str, object] = {}
                if call is not None:
                    try:
                        arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
                    except ValueError:
                        errors.append(f"`{path}:{decorator.lineno}`: `{MARKER_NAME}` arguments must be literals")
                        continue
                    if call.args or not set(arguments) <= set(MARKER_ARGUMENTS):
                        errors.append(
                            f"`{path}:{decorator.lineno}`: `{MARKER_NAME}` takes only the keyword arguments "
                            + ", ".join(f"`{name}`" for name in MARKER_ARGUMENTS)
                        )
                        continue
                cases = arguments.get("cases", ())
                if not isinstance(cases, (list, tuple)) or not all(isinstance(case, str) for case in cases):
                    errors.append(f"`{path}:{decorator.lineno}`: `cases` must be a list of strings")
                    continue
                # An empty list would cover every case; omitting `cases` says that.
                if "cases" in arguments and not cases:
                    errors.append(f"`{path}:{decorator.lineno}`: `cases` must not be empty; omit it to mark every case")
                    continue
                markers.append(
                    Marker(
                        path=path,
                        line=decorator.lineno,
                        test=test,
                        reason=str(arguments.get("reason", "")),
                        cases=tuple(cases),
                    )
                )
            if isinstance(child, ast.ClassDef):
                visit(child, test)

    visit(tree, path)
    # Any other use, e.g. in pytestmark or pytest.param(marks=...), is not
    # read, so it must not pass silently.
    errors += [
        f"`{path}:{node.lineno}`: `{MARKER_NAME}` is only read as a decorator on a test function or class"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == MARKER_NAME and id(node) not in decorating
    ]
    return markers, errors


def read_markers(commit: str, fetch_remote: str | None) -> tuple[list[Marker], list[str]]:
    """Find the markers in the test modules of one commit."""
    if run_git("cat-file", "-e", f"{commit}^{{commit}}", check=False).returncode != 0:
        if fetch_remote is None:
            raise CheckerError(f"Commit {commit} is not in the local repository; fetch it first.")
        # A shallow CI checkout needs only the commit itself; a full clone
        # must not be made shallow.
        depth = []
        if run_git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
            depth = ["--depth=1"]
        run_git("fetch", "--quiet", *depth, fetch_remote, commit)
    result = run_git("grep", "-l", "-w", "-F", MARKER_NAME, commit, "--", "*.py", check=False)
    # git grep exits 1 when nothing matches.
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed: {result.stderr.strip()}")
    markers: list[Marker] = []
    errors: list[str] = []
    for entry in result.stdout.splitlines():
        path = entry.removeprefix(f"{commit}:")
        found, problems = parse_markers(path, run_git("show", f"{commit}:{path}").stdout)
        markers += found
        errors += problems
    return markers, errors


def compare_markers(markers: list[Marker], never_run: set[str], ran: set[str]) -> Comparison:
    covering = {test_id: [marker for marker in markers if marker.covers(test_id)] for test_id in sorted(never_run)}
    new_gaps = [test_id for test_id, found in covering.items() if not found and test_id not in CANARY_TESTS]
    stale: list[StaleMarker] = []
    dangling: list[Marker] = []
    for marker in markers:
        ran_tests = sorted(test_id for test_id in ran if marker.covers(test_id))
        if ran_tests:
            stale.append(StaleMarker(marker=marker, ran=ran_tests))
        elif not any(marker in found for found in covering.values()):
            dangling.append(marker)
    return Comparison(new_gaps=new_gaps, stale=stale, dangling=dangling, never_run=covering)


def evaluate(report: Report, results: list[ConfigResult], markers: list[Marker]) -> None:
    """Compare the parsed results with the markers and record any problems."""
    # Every job of the analyzed runs finished, so missing results make the
    # report incomplete: a test that ran only in such a job would look never-run.
    report.failures += [f"Results are incomplete for job {job}." for r in results for job in r.incomplete_jobs]
    report.configs = [ConfigSummary(r.workflow_file, r.name, r.jobs, len(r.skipped), r.analyzed) for r in results]
    # Configurations without cuda-python results would make every test look
    # never-run, so only the others count. A narrow configuration (e.g.
    # nightly-pytorch) does not count either way for tests it does not run.
    active = [r for r in results if r.analyzed]
    if not active:
        report.failures.append("No configuration reported any cuda-python pytest results.")
        return
    subtests = set().union(*(r.subtests for r in active))
    ran = set().union(*(r.non_skipped for r in active)) | (set().union(*(r.passed for r in active)) - subtests)
    never_run = set().union(*(r.skipped for r in active)) - ran
    report.failures += [
        f"The canary `{canary}` was not reported as skipped everywhere, "
        "so that suite did not run or its log was not parsed."
        for canary in CANARY_TESTS
        if canary not in never_run
    ]
    report.comparison = compare_markers(markers, never_run, ran)
    report.failures += [
        f"`{marker.location}` marks {marker.describe()}, which no configuration reported. "
        "The test may have been renamed, or its cases may not match."
        for marker in report.comparison.dangling
    ]


def find(repo: Repository, nightly_run_id: int | None, fetch_remote: str | None) -> Report:
    """Analyze a nightly run and the CI run it tested."""
    logs = LogFetcher(repo)
    try:
        nightly, ci = select_runs(repo, logs, nightly_run_id)
        print(f"Analyzing {NIGHTLY_WORKFLOW} run {nightly.run_id} and {CI_WORKFLOW} run {ci.run_id}", file=sys.stderr)
        print(f"  at commit {ci.head_sha}", file=sys.stderr)
        markers, marker_errors = read_markers(ci.head_sha, fetch_remote)
    except CheckerError as error:
        return Report(failures=[str(error)])
    report = Report(runs=[ci, nightly], commit=ci.head_sha, failures=marker_errors)
    evaluate(report, load_configs(repo, logs, ci) + load_configs(repo, logs, nightly), markers)
    return report


def bullets(entries: list[str], limit: int | None) -> list[str]:
    lines = [f"- {entry}" for entry in entries[:limit]]
    if len(lines) < len(entries):
        lines.append(f"- ... and {len(entries) - len(lines)} more; see the job summary.")
    return lines


def list_section(title: str, hint: str, entries: list[str], limit: int | None) -> list[str]:
    lines = [f"### {title} ({len(entries)})", ""]
    if entries:
        lines += [hint, "", *bullets(entries, limit)]
    else:
        lines.append("_None._")
    return [*lines, ""]


def describe_location(marker: Marker) -> str:
    if marker.reason:
        return f"`{marker.location}` ({marker.reason})"
    return f"`{marker.location}`"


def describe_stale(item: StaleMarker) -> str:
    ran = ", ".join(f"`{test_id}`" for test_id in item.ran[:STALE_EXAMPLES])
    if len(item.ran) > STALE_EXAMPLES:
        ran += f", and {len(item.ran) - STALE_EXAMPLES} more"
    return f"`{item.marker.location}` marks {item.marker.describe()}; ran: {ran}"


def render_sections(report: Report, limit: int | None) -> str:
    """Markdown shared by the issue and the job summary."""
    lines: list[str] = [SCOPE_NOTE, ""]
    if report.runs:
        lines += ["**Analyzed runs:**", ""]
        lines += [
            f"- `{run.workflow_file}`: [run {run.run_id}]({run.run_url}) ({run.created_at})" for run in report.runs
        ]
        lines += [f"- Commit: `{report.commit}`", ""]
    if report.failures:
        lines += ["### Checker failures", "", *bullets(report.failures, limit), ""]
    if report.comparison is not None:
        lines += list_section(
            "Never-run tests without a marker",
            f"Enable each test in a CI configuration, or mark it with `@pytest.mark.{MARKER_NAME}(reason=...)` "
            "(with `cases=[...]` for some parameter cases only).",
            [f"`{test_id}`" for test_id in report.comparison.new_gaps],
            limit,
        )
        lines += list_section(
            "Markers on tests that ran",
            "Remove each marker, or narrow it with `cases=[...]`.",
            [describe_stale(item) for item in report.comparison.stale],
            limit,
        )
    return "\n".join(lines)


def render_summary(report: Report) -> str:
    lines = ["## Never-run tests", "", render_sections(report, limit=None)]
    if report.comparison is not None:
        never_run = report.comparison.never_run
        lines += [f"### All tests skipped in every configuration ({len(never_run)})", ""]
        for test_id, found in never_run.items():
            marked = ", ".join(describe_location(marker) for marker in found) or "**no marker**"
            lines.append(f"- `{test_id}`: {marked}")
        lines.append("")
    for analyzed, title in ((True, "Configurations analyzed"), (False, "Configurations without cuda-python results")):
        configs = [config for config in report.configs if config.analyzed == analyzed]
        if configs:
            lines += [f"### {title} ({len(configs)})", ""]
            lines += [f"- `{c.workflow_file}` / `{c.name}` ({c.jobs} job(s), {c.skipped} skipped)" for c in configs]
            lines.append("")
    return "\n".join(lines)


def write(report: Report, summary_file: Path | None) -> None:
    summary = render_summary(report)
    if summary_file is None:
        sys.stdout.write(summary)
        return
    # Append, so that $GITHUB_STEP_SUMMARY can be passed directly.
    with summary_file.open("a") as file:
        file.write(summary)


@dataclasses.dataclass(frozen=True)
class IssueAction:
    # "create", "update", "comment" or "close".
    kind: str
    body: str = ""


def plan_issue_update(open_issue_body: str | None, report: Report, run_url: str | None) -> list[IssueAction]:
    """Decide how to bring the tracking issue up to date with the report.

    The issue is opened when there is something to act on, gets a comment only
    when the report's fingerprint changes, and is closed when it is empty.
    """
    fingerprint = ISSUE_FINGERPRINT.format(report.fingerprint())
    sections = render_sections(report, limit=ISSUE_LIST_LIMIT)
    footer = []
    if run_url:
        footer = ["", f"_From [this run]({run_url})._"]
    body = "\n".join([ISSUE_MARKER, fingerprint, ISSUE_INTRO, "", sections, *footer])
    if open_issue_body is None:
        if report.actionable:
            return [IssueAction("create", body)]
        return []
    # Comment before storing the new fingerprint in the body, so that a failed
    # comment is retried by the next run instead of being skipped as sent.
    if not report.actionable:
        closing = ["### Nothing left to act on", "", sections, "", "Closing this issue automatically.", *footer]
        return [IssueAction("comment", "\n".join(closing)), IssueAction("update", body), IssueAction("close")]
    if fingerprint in open_issue_body:
        return [IssueAction("update", body)]
    changed = "\n".join(["### The report changed", "", sections, *footer])
    return [IssueAction("comment", changed), IssueAction("update", body)]


def find_open_issue(repo: Repository) -> Issue | None:
    """Return the open tracking issue, if any."""
    issues = [
        issue
        for issue in repo.get_issues(state="open")
        # Reading pull_request fetches the issue again, so check the body first.
        if ISSUE_MARKER in (issue.body or "") and issue.pull_request is None
    ]
    if len(issues) > 1:
        print(f"warning: {len(issues)} open tracking issues; updating #{issues[-1].number}", file=sys.stderr)
    # Issues are listed newest first; keep updating the oldest.
    if issues:
        return issues[-1]
    return None


def post(repo: Repository, report: Report, run_url: str | None, dry_run: bool) -> None:
    """Bring the tracking issue up to date with the report."""
    # A re-run or a dispatch for an older nightly must not replace the report
    # of a newer one. A report without runs (the checker crashed) still posts.
    nightly = [run.run_id for run in report.runs if run.workflow_file == NIGHTLY_WORKFLOW]
    if nightly and nightly[0] != (latest := latest_nightly_run_id(repo)):
        print(f"Not updating the tracking issue: run {latest} is the latest scheduled nightly.", file=sys.stderr)
        if not dry_run:
            return
    issue = find_open_issue(repo)
    open_body = None
    target = "a new issue"
    if issue is not None:
        open_body = issue.body
        target = f"issue #{issue.number}"
    actions = plan_issue_update(open_body, report, run_url)
    if not actions:
        print("Nothing to report, and no open tracking issue.", file=sys.stderr)
    for action in actions:
        print(f"{action.kind}: {target}", file=sys.stderr)
        if dry_run:
            if action.body:
                print(action.body + "\n")
            continue
        match action.kind:
            case "create":
                created = repo.create_issue(title=ISSUE_TITLE, body=action.body, labels=ISSUE_LABELS)
                print(f"Opened issue #{created.number}.", file=sys.stderr)
            case "update":
                issue.edit(body=action.body)
            case "comment":
                issue.create_comment(action.body)
            case "close":
                issue.edit(state="closed", state_reason="completed")
            case _:
                raise ValueError(f"unknown issue action {action.kind!r}")


def default_run_url() -> str | None:
    """The URL of the current GitHub Actions run, when running in one."""
    try:
        return "{GITHUB_SERVER_URL}/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}".format(**os.environ)
    except KeyError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    find_command = commands.add_parser("find", help="analyze the runs and save the results as JSON")
    write_command = commands.add_parser("write", help="write the markdown report from saved results")
    post_command = commands.add_parser("post", help="update the tracking issue from saved results")
    run_command = commands.add_parser("run", help="find, write and post in one call")

    for command in (find_command, post_command, run_command):
        command.add_argument("--repo", default=DEFAULT_REPO, help=f"owner/repo (default: {DEFAULT_REPO})")
    for command in (find_command, run_command):
        command.add_argument(
            "--nightly-run-id",
            type=int,
            help=f"{NIGHTLY_WORKFLOW} run to analyze (default: the latest successful scheduled run on main)",
        )
        command.add_argument(
            "--fetch-remote", help="git remote to fetch the tested commit from if it is not available locally"
        )
    for command in (write_command, run_command):
        command.add_argument(
            "--summary-file",
            type=Path,
            help="append the markdown report to this file, e.g. $GITHUB_STEP_SUMMARY (default: stdout)",
        )
    for command in (post_command, run_command):
        command.add_argument(
            "--run-url",
            default=default_run_url(),
            help="link to show in the issue (default: the current GitHub Actions run, if any)",
        )
        command.add_argument(
            "--dry-run", action="store_true", help="print what would change in the issue instead of changing it"
        )
    find_command.add_argument("--results", type=Path, required=True, help="save the results here")
    run_command.add_argument("--results", type=Path, help="also save the results here")
    for command in (write_command, post_command):
        command.add_argument("--results", type=Path, required=True, help="results saved by `find`")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = None
    if args.command != "write":
        repo = open_repo(args.repo)

    crash = None
    match args.command:
        case "find" | "run":
            try:
                report = find(repo, args.nightly_run_id, args.fetch_remote)
            except Exception as error:
                if args.command == "find":
                    raise
                # `run` still reports the crash, then re-raises it below.
                crash = error
                report = Report(failures=[f"The checker crashed: `{type(error).__name__}: {error}`"])
            if args.results is not None:
                args.results.write_text(report.to_json())
        case "write" | "post":
            report = Report.from_json(args.results.read_text())

    if args.command in ("write", "run"):
        write(report, args.summary_file)
    if args.command in ("post", "run"):
        post(repo, report, args.run_url, args.dry_run)
    if crash is not None:
        raise crash

    for failure in report.failures:
        print(f"error: {failure}", file=sys.stderr)
    if report.failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
