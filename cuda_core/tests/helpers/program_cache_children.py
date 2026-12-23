# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for test_program_cache_multiprocess.py.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

from cuda.core.utils import FileStreamProgramCache


def worker_write(root: str, key: bytes, payload: bytes) -> None:
    with FileStreamProgramCache(root) as cache:
        cache[key] = payload


def worker_write_many(root: str, base: int, n: int) -> None:
    with FileStreamProgramCache(root) as cache:
        for i in range(n):
            key = f"proc-{base}-key-{i}".encode()
            cache[key] = f"payload-{base}-{i}".encode()


def worker_reader(root: str, key: bytes, expected: bytes, rounds: int, result_queue) -> None:
    """Hit ``cache.get(key)`` ``rounds`` times and report (hits, mismatches).

    A mismatch means a read returned non-``None`` but the bytes differed
    from ``expected`` -- that's the torn-file case the cache must never
    expose.
    """
    hits = 0
    mismatches = 0
    for _ in range(rounds):
        with FileStreamProgramCache(root) as cache:
            got = cache.get(key)
            if got is None:
                continue
            hits += 1
            if got != expected:
                mismatches += 1
    result_queue.put((hits, mismatches))
