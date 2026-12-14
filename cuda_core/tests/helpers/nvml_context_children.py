# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process helpers for NVML context tests (system/test_nvml_context.py).

These functions are ``multiprocessing.spawn`` targets, so each one checks NVML
state in a fresh process. They live here so a spawned child can import them
under ``--import-mode=importlib``.
"""

from cuda.core.system import _nvml_context

UNINITIALIZED = 0
INITIALIZED = 1


def uninitialized_child():
    assert _nvml_context._get_nvml_state() == UNINITIALIZED


def is_initialized_child():
    _nvml_context.initialize()
    assert _nvml_context._get_nvml_state() == INITIALIZED
    assert _nvml_context.is_initialized() is True


def validate_child():
    _nvml_context.initialize()
    assert _nvml_context.validate() is None
