# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stop the run, and let CI resume it, when the driver is stuck in OOM (NVBugs 7092346).

On Windows (WDDM and MCDM), a host pinned memory pool that has had device
access granted can leave the process in a permanent error state: later driver
calls return ``CUDA_ERROR_OUT_OF_MEMORY`` even though no resource is exhausted,
and ``cuCtxSynchronize`` and ``cuMemGetInfo`` fail the same way. The state is
per process and the test that trips it is arbitrary, so marking tests xfail
would hide real failures and name the wrong tests (issue #3472).

This module detects that state after a failing test and makes pytest stop with
:data:`STICKY_OOM_EXIT_CODE`. ``ci/tools/run-tests`` then starts a fresh process
that skips the tests which already finished. Both halves are inert outside
Windows, and in a process that is healthy the probe returns False, so a
genuine out-of-memory failure still fails the run.

Remove this module and its wiring once the fixed driver is the minimum CI
driver.
"""

import os
import pathlib

from cuda.bindings import driver
from cuda_python_test_helpers import IS_WINDOWS

from .contexts import current_context_handle

# Not a pytest exit code (0-5) and not a signal. Mirrored in ci/tools/run-tests.
STICKY_OOM_EXIT_CODE = 75
DONE_FILE_ENV = "CUDA_CORE_TEST_DONE_FILE"
# Mirrored in ci/tools/run-tests.
FAILED_SUFFIX = ".failed"
OOM_MARKER = "CUDA_ERROR_OUT_OF_MEMORY"

_OOM = driver.CUresult.CUDA_ERROR_OUT_OF_MEMORY


def is_affected_platform():
    """True where NVBugs 7092346 can occur.

    Linux is unaffected. TCC is unaffected too, but a healthy process never
    passes :func:`process_is_stuck_in_oom`, so no driver-model check is needed.
    """
    return IS_WINDOWS


def process_is_stuck_in_oom():
    """True if context-wide calls return OOM, which a genuine allocation failure never does.

    Needs a current context; returns False without one, so the next failing
    test (the cascade produces many) gets another chance. Never changes the
    current context. A broken probe raises rather than reporting a healthy
    driver; ``cuCtxGetCurrent`` still succeeds in the stuck state.
    """
    if current_context_handle() == 0:
        return False
    (sync_err,) = driver.cuCtxSynchronize()
    mem_err = driver.cuMemGetInfo()[0]
    return sync_err == _OOM and mem_err == _OOM


def _exception_is_oom(exc):
    # Pytest can group multiple teardown errors. Retry only if all of them are OOMs.
    if isinstance(exc, BaseExceptionGroup):
        return all(_exception_is_oom(child) for child in exc.exceptions)
    return OOM_MARKER in str(exc)


def is_oom_failure(report, call):
    """Classify a failed phase from its exception, not its rendered traceback."""
    return report.failed and call.excinfo is not None and _exception_is_oom(call.excinfo.value)


def record_failed(nodeid):
    """List a failed test in ``<resume file>.failed``, if CI asked for a resume file.

    ``ci/tools/run-tests`` fails the run if this file is not empty, even if the
    last attempt passes.
    """
    path = os.environ.get(DONE_FILE_ENV)
    if path:
        with open(path + FAILED_SUFFIX, "a", encoding="utf-8") as f:
            f.write(nodeid + "\n")


def record_finished(nodeid, failed=False):
    """Append a finished test to the resume file, if CI asked for one.

    A failed test is also listed in the ``.failed`` file (see :func:`record_failed`).
    """
    path = os.environ.get(DONE_FILE_ENV)
    if path:
        # The failure first: if this raises, the test is not finished and reruns.
        if failed:
            record_failed(nodeid)
        with open(path, "a", encoding="utf-8") as f:
            f.write(nodeid + "\n")


def finished_nodeids():
    """Node IDs that earlier attempts of this run finished; empty on a first attempt."""
    path = os.environ.get(DONE_FILE_ENV)
    if not path or not pathlib.Path(path).is_file():
        return set()
    return {line.strip() for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}
