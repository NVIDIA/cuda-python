# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the parts of find_skipped_tests.py whose mistakes would only show
as a wrong report: log parsing and the comparison with the source markers."""

import textwrap

import pytest

from ci.tools.find_skipped_tests import (
    CANARY_TESTS,
    ConfigResult,
    Report,
    evaluate,
    parse_log,
    parse_markers,
    plan_issue_update,
)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_parse_log_attributes_results_to_the_suite_that_ran_them():
    log = textwrap.dedent(
        """\
        ##[group]Run run-tests bindings
        rootdir: /__w/cuda-python/cuda-python/cuda_bindings_12
        tests/test_a.py::test_x PASSED
        ##[group]Run run-tests bindings
        rootdir: /__w/cuda-python/cuda-python/cuda_bindings_13
        tests/test_a.py::test_x SKIPPED (no GPU)
        ##[group]Run numba-cuda tests
        rootdir: /__w/numba-cuda
        tests/test_a.py::test_x FAILED
        ##[group]Run released cuda-core tests
        rootdir: /__w/cuda-python/cuda-python/cuda-core-released/cuda_core
        tests/test_a.py::test_x SKIPPED (removed on main)
        """
    )
    results = parse_log(log)
    assert results.non_skipped | results.passed == {"cuda_bindings_12/tests/test_a.py::test_x"}
    assert results.skipped == {"cuda_bindings_13/tests/test_a.py::test_x"}
    assert results.pytest_sessions == 4


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_parse_log_reads_interleaved_free_threaded_output():
    log = (
        "rootdir: C:\\a\\cuda-python\\cuda_core\n"
        "tests\\test_a.py::test_x tests\\test_a.py::test_y [ 50%] PARALLEL PASSED"
        "PARALLEL SKIPPEDtests\\test_a.py::test_z SKIPPED\n"
    )
    results = parse_log(log)
    assert results.non_skipped | results.passed == {"cuda_core/tests/test_a.py::test_y"}
    assert results.skipped == {"cuda_core/tests/test_a.py::test_z"}


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_parse_log_merges_pytest_repeat_copies_of_a_test():
    log = textwrap.dedent(
        """\
          PYTEST_ADDOPTS: "--count=5"
        rootdir: /w/cuda_pathfinder
        tests/test_a.py::test_x[1-5] PASSED
        tests/test_a.py::test_load[nvcudla-2-5] SKIPPED (not installed)
        tests/test_a.py::test_load[nvrtc-5-5] PASSED
        """
    )
    results = parse_log(log)
    assert results.non_skipped | results.passed == {
        "cuda_pathfinder/tests/test_a.py::test_x",
        "cuda_pathfinder/tests/test_a.py::test_load[nvrtc]",
    }
    assert results.skipped == {"cuda_pathfinder/tests/test_a.py::test_load[nvcudla]"}


MODULE = textwrap.dedent(
    """\
    import pytest


    @pytest.mark.known_to_never_run_in_ci
    def test_unscoped():
        pass


    @pytest.mark.known_to_never_run_in_ci(reason="needs two GPUs", cases=["b*", "c"])
    @pytest.mark.parametrize("x", ["a", "b1", "c"])
    def test_scoped(x):
        pass


    @pytest.mark.known_to_never_run_in_ci
    class TestGroup:
        def test_method(self):
            pass


    @pytest.mark.known_to_never_run_in_ci
    def test_renamed():
        pass
    """
)
PATH = "cuda_core/tests/test_mod.py"


def config(skipped, non_skipped, passed=(), subtests=()):
    return ConfigResult(
        workflow_file="ci.yml",
        name="Test linux-64",
        jobs=1,
        skipped=set(skipped),
        non_skipped=set(non_skipped),
        passed=set(passed),
        subtests=set(subtests),
    )


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_markers_are_read_from_test_decorators():
    markers, errors = parse_markers(PATH, MODULE)
    assert errors == []
    assert {(marker.test, marker.reason, marker.cases) for marker in markers} == {
        (f"{PATH}::test_unscoped", "", ()),
        (f"{PATH}::test_scoped", "needs two GPUs", ("b*", "c")),
        (f"{PATH}::TestGroup", "", ()),
        (f"{PATH}::test_renamed", "", ()),
    }


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_malformed_markers_are_errors():
    source = textwrap.dedent(
        """\
        import pytest

        CASES = ["a"]
        pytestmark = pytest.mark.known_to_never_run_in_ci


        @pytest.mark.known_to_never_run_in_ci(cases=CASES)
        def test_a():
            pass


        @pytest.mark.known_to_never_run_in_ci("needs MIG")
        def test_b():
            pass


        @pytest.mark.parametrize("x", [pytest.param(1, marks=pytest.mark.known_to_never_run_in_ci)])
        def test_c(x):
            pass


        @pytest.mark.known_to_never_run_in_ci(cases="nvcudla")
        def test_d():
            pass


        @pytest.mark.known_to_never_run_in_ci(cases=[])
        def test_e():
            pass
        """
    )
    markers, errors = parse_markers(PATH, source)
    assert markers == []
    # pytestmark, a non-literal argument, a positional argument, a mark on a
    # parameter, cases that is not a list, and an empty cases list (which would
    # cover every case) are each reported, not ignored.
    assert len(errors) == 6


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_comparison_reports_gaps_stale_and_dangling_markers():
    markers, _ = parse_markers(PATH, MODULE)
    report = Report()
    results = [
        config(
            skipped={
                *CANARY_TESTS,
                f"{PATH}::test_unscoped",
                f"{PATH}::test_scoped[b1]",
                f"{PATH}::test_scoped[c]",
                f"{PATH}::TestGroup::test_method",
                f"{PATH}::test_unmarked",
            },
            non_skipped={f"{PATH}::test_scoped[a]"},
        ),
        config(skipped=set(), non_skipped={f"{PATH}::TestGroup::test_method"}),
    ]
    evaluate(report, results, markers)
    # `write` and `post` work from the saved results.
    report = Report.from_json(report.to_json())
    assert report.comparison.new_gaps == [f"{PATH}::test_unmarked"]
    assert [(item.marker.test, item.ran) for item in report.comparison.stale] == [
        (f"{PATH}::TestGroup", [f"{PATH}::TestGroup::test_method"])
    ]
    assert [marker.test for marker in report.comparison.dangling] == [f"{PATH}::test_renamed"]
    # The dangling marker is a checker failure; the canaries were present.
    assert len(report.failures) == 1
    assert "test_renamed" in report.failures[0]


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_missing_canary_of_one_suite_is_a_failure():
    report = Report()
    evaluate(report, [config(skipped=set(CANARY_TESTS[1:]), non_skipped=set())], [])
    assert len(report.failures) == 1
    assert CANARY_TESTS[0] in report.failures[0]


def report_with(failures=(), gaps=()):
    report = Report(failures=list(failures))
    evaluate(report, [config(skipped={*CANARY_TESTS, *gaps}, non_skipped=set())], [])
    return report


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize(
    ("open_issue", "previous", "current", "expected"),
    [
        # Nothing to act on and no issue: stay quiet.
        (False, None, report_with(), []),
        (False, None, report_with(gaps=["cuda_core/tests/t.py::test_a"]), ["create"]),
        # Same report as the issue shows: refresh the body silently.
        (
            True,
            report_with(gaps=["cuda_core/tests/t.py::test_a"]),
            report_with(gaps=["cuda_core/tests/t.py::test_a"]),
            ["update"],
        ),
        # Changed report: notify watchers, then store the new fingerprint, so a
        # failed comment is not skipped as already sent by the next run.
        (
            True,
            report_with(gaps=["cuda_core/tests/t.py::test_a"]),
            report_with(failures=["The canary was missing."]),
            ["comment", "update"],
        ),
        (True, report_with(gaps=["cuda_core/tests/t.py::test_a"]), report_with(), ["comment", "update", "close"]),
    ],
)
def test_issue_is_opened_commented_only_on_change_and_closed_when_empty(open_issue, previous, current, expected):
    open_body = None
    if open_issue:
        open_body = plan_issue_update(None, previous, "https://example.invalid/run/1")[0].body
    actions = plan_issue_update(open_body, current, "https://example.invalid/run/2")
    assert [action.kind for action in actions] == expected


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_a_parent_pass_is_not_a_run_when_the_test_reports_subtests_in_any_job():
    # Pytest reports a passing parent even when every subtest skipped, and
    # pytest-run-parallel prints "PARALLEL PASSED" without the subtest lines.
    serial = parse_log(
        textwrap.dedent(
            """\
            rootdir: /w/cuda_core
            tests/test_a.py::test_sub SUBSKIPPED(device_index=0) [ 50%]
            tests/test_a.py::test_sub PASSED [ 50%]
            tests/test_a.py::test_plain SKIPPED [100%]
            """
        )
    )
    parallel = parse_log(
        textwrap.dedent(
            """\
            rootdir: /w/cuda_core
            tests/test_a.py::test_sub PARALLEL PASSED [ 50%]
            tests/test_a.py::test_plain PARALLEL PASSED [100%]
            """
        )
    )
    report = Report()
    evaluate(
        report,
        [
            config(CANARY_TESTS, ()),
            *(config(log.skipped, log.non_skipped, log.passed, log.subtests) for log in (serial, parallel)),
        ],
        [],
    )
    assert report.comparison.new_gaps == ["cuda_core/tests/test_a.py::test_sub"]
