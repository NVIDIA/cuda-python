# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import threading

import pytest

from cuda.bindings import driver
from cuda.core import Device, Program, ProgramOptions
from cuda.core._utils.cuda_utils import CUDAError, _log_driver_messages, _parse_driver_log, handle_return
from cuda.core._utils.version import driver_version
from cuda.core.utils import register, unregister

pytestmark = pytest.mark.skipif(driver_version() < (12, 9, 0), reason="the driver log needs a 12.9 or newer driver")

MODEL = "claude-opus-5-5"
NOT_FOUND = "Kernel (no_such_kernel) cannot be found in library"


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def logger(request):
    log = logging.getLogger(f"cuda.driver.test.{request.node.name}")
    log.propagate = False
    log.setLevel(logging.DEBUG)
    handler = ListHandler()
    log.addHandler(handler)
    yield log, handler.records
    log.removeHandler(handler)


@pytest.fixture
def object_code(init_cuda):
    options = ProgramOptions(arch=f"sm_{Device().arch}")
    code = Program('extern "C" __global__ void ABC() { }', "c++", options=options).compile("cubin")
    code.get_kernel("ABC")  # load the module so later failures come from the lookup only
    return code


@pytest.fixture(autouse=True)
def always_unregister():
    yield
    unregister()


def fail(object_code):
    """Make a cuda.core driver call that fails and logs NOT_FOUND."""
    with pytest.raises(CUDAError, match="CUDA_ERROR_NOT_FOUND") as exc_info:
        object_code.get_kernel("no_such_kernel")
    return exc_info.value


def messages(records):
    return [r.getMessage() for r in records]


def driver_log_notes(exc):
    return [n for n in getattr(exc, "__notes__", []) if n.startswith("driver log: ")]


@pytest.mark.agent_authored(model=MODEL)
def test_logger_receives_failing_call_messages(object_code, logger):
    log, records = logger
    register(log)
    exc = fail(object_code)
    assert NOT_FOUND in messages(records)
    assert any(m.startswith("Returning 500") for m in messages(records))
    assert all(r.levelno == logging.ERROR for r in records)
    assert driver_log_notes(exc) == []  # logger mode attaches no notes


@pytest.mark.agent_authored(model=MODEL)
def test_logger_level_mapping(object_code, logger):
    log, records = logger
    register(log, cuda_error_as=logging.INFO)
    fail(object_code)
    assert records
    assert all(r.levelno == logging.INFO for r in records)


@pytest.mark.agent_authored(model=MODEL)
def test_successful_call_logs_nothing(object_code, logger):
    log, records = logger
    register(log)
    object_code.get_kernel("ABC")
    Device().sync()
    assert records == []


@pytest.mark.agent_authored(model=MODEL)
def test_successful_call_reports_same_thread_messages(object_code, logger):
    # Design 3.3: another library's failing call on this thread is reported by
    # the thread's next cuda.core call, even one that succeeds.
    log, records = logger
    register(log)
    err, _ = driver.cuDeviceGet(9999)  # cuda.bindings, not cuda.core
    assert err != driver.CUresult.CUDA_SUCCESS
    assert records == []
    Device().sync()
    assert any(m.startswith("Parameter ordinal must be between") for m in messages(records))


@pytest.mark.agent_authored(model=MODEL)
def test_handle_return_attaches_notes(init_cuda):
    register(None)
    with pytest.raises(CUDAError) as exc_info:
        handle_return(driver.cuDeviceGet(9999))
    notes = driver_log_notes(exc_info.value)
    assert len(notes) == 1
    assert notes[0].startswith("driver log: Parameter ordinal must be between")


@pytest.mark.agent_authored(model=MODEL)
def test_messages_before_register_are_excluded(object_code, logger):
    log, records = logger
    fail(object_code)
    register(log)
    Device().sync()
    assert records == []


@pytest.mark.agent_authored(model=MODEL)
def test_unregistered_thread_reports_nothing(object_code, logger):
    log, records = logger
    register(log)
    unregister()
    exc = fail(object_code)
    assert records == []
    assert driver_log_notes(exc) == []


@pytest.mark.agent_authored(model=MODEL)
def test_register_and_unregister_are_idempotent(object_code, logger):
    log, records = logger
    unregister()  # not registered: no effect
    register(log)
    register(None)  # already registered: keeps the logger
    exc = fail(object_code)
    assert NOT_FOUND in messages(records)
    assert driver_log_notes(exc) == []
    unregister()
    unregister()


@pytest.mark.agent_authored(model=MODEL)
def test_other_threads_messages_are_excluded(object_code, logger):
    log, records = logger
    register(log)

    def other():
        Device(0).set_current()
        fail(object_code)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    Device().sync()  # drains the log, which holds only the other thread's lines
    assert records == []


@pytest.mark.agent_authored(model=MODEL)
def test_concurrent_threads_get_their_own_messages(object_code):
    n = 4
    barrier = threading.Barrier(n)
    results = [None] * n

    def worker(i):
        Device(0).set_current()
        log = logging.getLogger(f"cuda.driver.test.worker{i}")
        log.propagate = False
        handler = ListHandler()
        log.addHandler(handler)
        register(log)
        try:
            barrier.wait()
            for _ in range(5):
                fail(object_code)
        finally:
            unregister()
            log.removeHandler(handler)
        results[i] = messages(handler.records)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for got in results:
        assert got.count(NOT_FOUND) == 5


@pytest.mark.agent_authored(model=MODEL)
def test_notes_mode_attaches_reason(object_code):
    register(None)
    exc = fail(object_code)
    assert driver_log_notes(exc) == [f"driver log: {NOT_FOUND}"]  # the Returning line is excluded


@pytest.mark.agent_authored(model=MODEL)
def test_no_notes_without_register(object_code):
    exc = fail(object_code)
    assert driver_log_notes(exc) == []


@pytest.mark.agent_authored(model=MODEL)
def test_notes_mode_excludes_other_threads(object_code):
    register(None)

    def other():
        Device(0).set_current()
        fail(object_code)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    with pytest.raises(CUDAError) as exc_info:
        object_code.get_kernel("other_kernel")
    assert driver_log_notes(exc_info.value) == ["driver log: Kernel (other_kernel) cannot be found in library"]


@pytest.mark.agent_authored(model=MODEL)
def test_parse_driver_log():
    lines = b"[10:00:00.000][42][CUDA][E] bad value\n[10:00:00.001][42][CUDA][W] slow path\n"
    assert _parse_driver_log(lines) == [("E", "bad value"), ("W", "slow path")]


@pytest.mark.agent_authored(model=MODEL)
def test_warning_level_mapping(object_code, logger):
    log, records = logger
    register(log, cuda_error_as=logging.CRITICAL, cuda_warn_as=logging.INFO)
    _log_driver_messages(b"[t][1][CUDA][W] slow path\n[t][1][CUDA][E] bad value\n")
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "slow path"),
        (logging.CRITICAL, "bad value"),
    ]
