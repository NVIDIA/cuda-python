# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# DIAGNOSTIC ONLY. Do not merge. Looks for the Windows stall where
# ``Thread.join(timeout)`` returns only when the worker exits.

import faulthandler
import tempfile
import threading
import time

import pytest

BUDGET_S = 240  # stop looping after this long
STUCK_S = 8  # how long a "stuck" worker waits
STALL_S = 1.5  # a join this much past its timeout counts as a stall


def _one_round(timeout, shape, dump_file):
    release = threading.Event()
    errors = []

    def fails():
        errors.append(ValueError("worker failed"))

    def stuck():
        release.wait(STUCK_S)

    targets = {"single": [stuck], "fails+stuck": [fails, stuck], "stuck+quick": [stuck, lambda: None]}[shape]
    threads = [threading.Thread(target=t) for t in targets]
    m0, p0, w0 = time.monotonic(), time.perf_counter(), time.time()
    dump_file.seek(0)
    dump_file.truncate()
    faulthandler.dump_traceback_later(STALL_S + timeout + 0.5, repeat=False, file=dump_file, exit=False)
    try:
        for t in threads:
            t.start()
        m1 = time.monotonic()
        join_marks = []
        for t in threads:
            a = time.monotonic()
            t.join(timeout)
            join_marks.append((round(time.monotonic() - a, 3), t.is_alive()))
        m2 = time.monotonic()
    finally:
        faulthandler.cancel_dump_traceback_later()
        release.set()
        for t in threads:
            t.join(STUCK_S + 5)
    total = m2 - m1
    start_s = m1 - m0
    stalled = total > timeout * len(threads) + STALL_S or start_s > STALL_S
    if not stalled:
        return None
    dump_file.flush()
    dump_file.seek(0)
    return {
        "shape": shape,
        "timeout": timeout,
        "start_s": round(start_s, 3),
        "join_s": round(total, 3),
        "joins(elapsed,alive_after)": join_marks,
        "monotonic_delta": round(m2 - m0, 3),
        "perf_counter_delta": round(time.perf_counter() - p0, 3),
        "wall_delta": round(time.time() - w0, 3),
        "dump": dump_file.read(),
    }


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.thread_unsafe(reason="diagnostic stress loop; must run once")
def test_join_timeout_stall_diagnostic():
    stalls = []
    rounds = 0
    deadline = time.monotonic() + BUDGET_S
    with tempfile.TemporaryFile("w+") as dump_file:
        while time.monotonic() < deadline:
            for shape in ("single", "fails+stuck", "stuck+quick"):
                for timeout in (0.05, 0.1, 0.2):
                    result = _one_round(timeout, shape, dump_file)
                    rounds += 1
                    if result is not None:
                        stalls.append(result)
            if stalls:
                break
    print(f"DIAG rounds={rounds} stalls={len(stalls)}")
    assert not stalls, f"join(timeout) stalled in {len(stalls)} of {rounds} rounds: {stalls[:3]}"
