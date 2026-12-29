# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from cuda_python_test_helpers.arch_check import skip_if_nvml_unsupported

pytestmark = skip_if_nvml_unsupported

from platform import uname

import pytest
from helpers.child_processes import run_child
from helpers.nvml_context_children import is_initialized_child, uninitialized_child, validate_child


def test_uninitialized():
    run_child(uninitialized_child)


def test_is_initialized():
    run_child(is_initialized_child)


@pytest.mark.skipif("microsoft-standard" in uname().release, reason="Probably a WSL system")
def test_no_wsl():
    assert "microsoft-standard" not in uname().release


@pytest.mark.skipif("microsoft-standard" not in uname().release, reason="Probably a non-WSL system")
def test_wsl():
    assert "microsoft-standard" in uname().release


def test_validate():
    run_child(validate_child)
