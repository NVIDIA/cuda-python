# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""DriverLog error notes: driver log messages attached to a failed call's CUDAError."""

import re

import pytest
from helpers.child_processes import run_child
from helpers.misc import run_in_threads

from cuda.bindings import driver
from cuda.core import CUDAError, Device, LaunchConfig, Program, launch
from cuda.core._utils import version
from cuda.core._utils.version import driver_version
from cuda.core.utils import DriverLog

pytestmark = [
    pytest.mark.thread_unsafe(reason="toggles the process-wide error note switch"),
    pytest.mark.skipif(driver_version() < (12, 9, 0), reason="driver log callbacks require CUDA driver 12.9"),
]

TITLE = "CUDA driver log"


class Matches(str):
    """A str that equals any string matching a regex, so it works inside list comparisons."""

    def __new__(cls, pattern):
        obj = super().__new__(cls, pattern)
        obj._regex = re.compile(pattern)
        return obj

    def __eq__(self, other):
        return isinstance(other, str) and self._regex.fullmatch(other) is not None

    def __ne__(self, other):
        return not self == other

    __hash__ = str.__hash__


# Exact driver log messages are not part of the CUDA ABI and may change across
# driver releases; update these patterns if a newer driver rewords them.
# Some drivers misspell "corresponding" in this message ("correspsonding"), so match only the prefix and suffix.
R1025 = Matches(r"One or more of block dimensions of \(1025,1,1\) exceeds .* maximum value of \(1024,1024,64\)")
# Some drivers log the per-thread-default-stream variant of the entry point ("cuLaunchKernelEx_ptsz").
RET = Matches(r"Returning 1 \(CUDA_ERROR_INVALID_VALUE\) from cuLaunchKernelEx(_ptsz)?")
M0 = "Requested 0 byte allocation"
MRET = "Returning 1 (CUDA_ERROR_INVALID_VALUE) from cuMemAlloc_v2"
BAD = LaunchConfig(grid=1, block=1025)
BAD65 = LaunchConfig(grid=1, block=(1, 1, 65))


def notes(call):
    """The notes of the CUDAError that call() raises, [] if none."""
    with pytest.raises(CUDAError) as e:
        call()
    return getattr(e.value, "__notes__", [])


def other_library_fails():
    """A driver call from another library (cuda.bindings) that fails and logs (M0, MRET)."""
    err, _ = driver.cuMemAlloc(0)
    assert err == driver.CUresult.CUDA_ERROR_INVALID_VALUE


def make_fail(config):
    dev = Device()
    stream = dev.create_stream()
    kernel = Program('extern "C" __global__ void k() {}', "c++").compile("cubin").get_kernel("k")
    return stream, lambda: launch(stream, config, kernel)


@pytest.fixture
def fail(init_cuda):
    """A cuda.core call that fails. Error notes are enabled and this thread's buffer is empty."""
    log = DriverLog()
    stream, call = make_fail(BAD)
    log.enable_error_note()
    log.error_note_buffer_size = 10
    try:
        notes(call)  # drains this thread's buffer
        yield call
    finally:
        log.disable_error_note()
        log.error_note_buffer_size = 10
        stream.close()


def _off_by_default_child():
    Device().set_current()
    log = DriverLog()
    stream, fail = make_fail(BAD)
    assert not log.error_note_enabled
    assert log.error_note_buffer_size == 10
    assert notes(fail) == []
    log.enable_error_note()
    assert log.error_note_enabled
    assert notes(fail) == [TITLE, R1025, RET]
    log.disable_error_note()
    stream.close()


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_off_by_default_then_enabled():
    # A fresh process: the switch is process-wide.
    run_child(_off_by_default_child)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_other_library_messages_are_attached(fail):
    other_library_fails()
    assert notes(fail) == [TITLE, M0, MRET, R1025, RET]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_success_keeps_the_buffer(fail, init_cuda):
    other_library_fails()
    init_cuda.sync()  # a cuda.core call that succeeds
    assert notes(fail) == [TITLE, M0, MRET, R1025, RET]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_failure_clears_the_buffer(fail):
    assert notes(fail) == [TITLE, R1025, RET]
    assert notes(fail) == [TITLE, R1025, RET]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_buffer_keeps_the_newest_lines(fail):
    log = DriverLog()
    log.error_note_buffer_size = 2
    assert log.error_note_buffer_size == 2
    other_library_fails()
    assert notes(fail) == [TITLE, R1025, RET]  # M0, MRET dropped
    log.error_note_buffer_size = 1
    assert notes(fail) == [TITLE, RET]
    # Wrap around and drain in oldest-first order (4 lines into 3 slots).
    log.error_note_buffer_size = 3
    other_library_fails()
    assert notes(fail) == [TITLE, MRET, R1025, RET]
    # Grow while wrapped: keeps buffered lines in order.
    other_library_fails()
    other_library_fails()
    log.error_note_buffer_size = 5
    assert notes(fail) == [TITLE, MRET, M0, MRET, R1025, RET]
    # Shrink while wrapped: keeps the newest lines in order.
    log.error_note_buffer_size = 4
    other_library_fails()
    other_library_fails()
    other_library_fails()
    log.error_note_buffer_size = 3
    assert notes(fail) == [TITLE, MRET, R1025, RET]


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize("n", [0, -1, 1001])
def test_buffer_size_must_be_in_range(n):
    log = DriverLog()
    with pytest.raises(ValueError, match="between 1 and 1000"):
        log.error_note_buffer_size = n
    assert log.error_note_buffer_size == 10


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_disable_and_enable_are_idempotent(fail):
    log = DriverLog()
    log.disable_error_note()
    log.disable_error_note()
    assert not log.error_note_enabled
    assert notes(fail) == []
    log.enable_error_note()
    log.enable_error_note()
    assert log.error_note_enabled
    assert notes(fail) == [TITLE, R1025, RET]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_instances_share_the_settings(fail):
    a, b = DriverLog(), DriverLog()
    a.error_note_buffer_size = 3
    assert b.error_note_buffer_size == 3
    a.disable_error_note()
    assert not b.error_note_enabled


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_enable_raises_on_a_driver_older_than_12_9(fail, monkeypatch):
    log = DriverLog()
    log.disable_error_note()
    monkeypatch.setattr(version, "driver_version", lambda: (12, 8, 0))
    with pytest.raises(NotImplementedError, match="12.9"):
        log.enable_error_note()
    assert not log.error_note_enabled
    assert notes(fail) == []


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_enable_covers_threads_created_later(fail, init_cuda):
    result = []

    def other_thread():
        Device(init_cuda.device_id).set_current()
        stream, fail65 = make_fail(BAD65)
        result.append(notes(fail65))
        stream.close()

    run_in_threads([other_thread])
    assert result[0][0] == TITLE
    assert result[0][-1] == RET
    assert notes(fail) == [TITLE, R1025, RET]  # nothing from the other thread


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_disable_covers_other_threads(fail):
    DriverLog().disable_error_note()
    result = []
    run_in_threads([lambda: result.append(notes(fail))])
    assert result == [[]]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_each_thread_has_its_own_buffer(fail, init_cuda):
    def other_thread():
        Device(init_cuda.device_id).set_current()
        other_library_fails()

    run_in_threads([other_thread])
    assert notes(fail) == [TITLE, R1025, RET]


def test_unknown_attribute_raises():
    log = DriverLog()
    with pytest.raises(AttributeError):
        log.error_note_buffersize = 50


def test_thread_exit_with_buffered_lines(fail, init_cuda):
    def worker():
        Device(init_cuda.device_id).set_current()
        other_library_fails()  # leaves lines buffered on thread exit

    run_in_threads([worker, worker])
    assert notes(fail) == [TITLE, R1025, RET]


def _exit_with_buffered_lines_child():
    Device().set_current()
    DriverLog().enable_error_note()
    other_library_fails()  # leaves lines buffered and callback registered on exit


def test_process_exit_with_buffered_lines():
    run_child(_exit_with_buffered_lines_child)
