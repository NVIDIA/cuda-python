# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for host-memory tests (test_memory.py).

Defined here rather than in the test module so that multiprocessing.spawn
can import them regardless of the working directory.
"""

from cuda.bindings import driver
from helpers.contexts import assert_no_cuda_warning


def _host_only_child_main(mr_cls):
    """Allocate and free host-only memory in a process that never initialized CUDA."""
    # Warnings do not cross processes: check for a CUDAWarning here, where a
    # failed assertion becomes a non-zero exit code for the parent to see.
    with assert_no_cuda_warning():
        buf = mr_cls().allocate(64)
        assert buf.is_host_accessible
        buf.close()
    err, _ = driver.cuCtxGetCurrent()
    assert err == driver.CUresult.CUDA_ERROR_NOT_INITIALIZED, err
