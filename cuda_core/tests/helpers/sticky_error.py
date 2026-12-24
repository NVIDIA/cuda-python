# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stop the run when a sticky CUDA error has poisoned the process (issue #3637).

A kernel fault such as ``CUDA_ERROR_LAUNCH_FAILED`` or ``CUDA_ERROR_ILLEGAL_ADDRESS``
leaves the CUDA context unusable. The driver documents it: "any further CUDA work
will return the same error. To continue using CUDA, the process must be terminated
and relaunched." Nothing in the test session noticed, so one failed launch was
followed by hundreds of tests failing with the same error, which buried the test
that actually failed, and by a segmentation fault in a later test.

After a failing test phase whose exception names one of these errors,
:func:`poisoning_error_name` asks the driver whether the current context really
returns one. Only then does ``conftest.py`` stop pytest, so a test that merely
mentions an error code in its message cannot end the run.
"""

from cuda.bindings import driver

from .contexts import current_context_handle

# Driver errors whose ``cuda.bindings.driver.CUresult`` documentation says the process
# must be relaunched ("must be terminated and relaunched") or the context destroyed
# (CUDA_ERROR_ASSERT). Names rather than enum members: a failing test is classified
# from its message, and a member may be absent from older bindings.
STICKY_ERROR_NAMES = (
    "CUDA_ERROR_CONTAINED",
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_LAUNCH_TIMEOUT",
    "CUDA_ERROR_ASSERT",
    "CUDA_ERROR_HARDWARE_STACK_ERROR",
    "CUDA_ERROR_ILLEGAL_INSTRUCTION",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_INVALID_ADDRESS_SPACE",
    "CUDA_ERROR_INVALID_PC",
    "CUDA_ERROR_LAUNCH_FAILED",
    "CUDA_ERROR_TENSOR_MEMORY_LEAK",
    "CUDA_ERROR_MPS_CLIENT_TERMINATED",
    "CUDA_ERROR_EXTERNAL_DEVICE",
)


def sticky_error_name(exc):
    """Name of the sticky CUDA error that ``exc`` reports, or None.

    For a group of errors, the first child that reports one.
    """
    if isinstance(exc, BaseExceptionGroup):
        for child in exc.exceptions:
            name = sticky_error_name(child)
            if name is not None:
                return name
        return None
    text = str(exc)
    for name in STICKY_ERROR_NAMES:
        if name in text:
            return name
    return None


def poisoning_error_name():
    """Name of the sticky error the current context returns for all work, or None.

    ``cuCtxSynchronize`` is the probe: a poisoned context returns the sticky error
    although nothing is pending, which an ordinary failure never does. Needs a
    current context; returns None without one, so the next failing test (the cascade
    produces many) gets another chance. Never changes the current context. The query
    for the current context can itself report the sticky error, and then that is the
    answer. Any other failure of the query raises rather than reporting a healthy driver.
    """
    try:
        has_context = current_context_handle() != 0
    except Exception as exc:
        name = sticky_error_name(exc)
        if name is None:
            raise
        return name
    if not has_context:
        return None
    (err,) = driver.cuCtxSynchronize()
    name = getattr(err, "name", None)
    return name if name in STICKY_ERROR_NAMES else None
