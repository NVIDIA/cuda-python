# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Test that a warning is emitted when ManagedMemoryResource is created on a
platform without concurrent managed memory access.

No CI platform supports managed memory pools without concurrent managed access,
so the warning tests make Device.properties report no concurrent managed access.
"""

import sys
import warnings
from contextlib import closing

import pytest
from helpers.memory import create_managed_memory_resource_or_skip

import cuda.bindings
from cuda.core import Device, ManagedMemoryResource, ManagedMemoryResourceOptions
from cuda.core._memory._managed_memory_resource import reset_concurrent_access_warning
from cuda.core._utils.cuda_utils import CUDAError

_cuda_major = int(cuda.bindings.__version__.split(".")[0])

requires_cuda_13 = pytest.mark.skipif(
    _cuda_major < 13,
    reason="ManagedMemoryResource requires CUDA 13.0 or later",
)


def _make_managed_mr(device_id):
    """Create a ManagedMemoryResource with an explicit device preference."""
    return create_managed_memory_resource_or_skip(
        options=ManagedMemoryResourceOptions(preferred_location=device_id),
        xfail_device=device_id,
    )


@pytest.fixture
def device_without_concurrent_managed_access(init_cuda):
    """Return a device that lacks concurrent managed access, or skip."""
    device = Device()
    device.set_current()

    if not device.properties.memory_pools_supported:
        pytest.skip("Device does not support memory pools")

    if device.properties.concurrent_managed_access:
        pytest.skip("Device supports concurrent managed access; warning not applicable")

    return device


class _PropertiesWithoutConcurrentManagedAccess:
    """Device properties that report no concurrent managed access and delegate everything else."""

    concurrent_managed_access = False

    def __init__(self, properties):
        self._properties = properties

    def __getattr__(self, name):
        return getattr(self._properties, name)


@pytest.fixture
def faked_no_concurrent_managed_access(init_cuda, monkeypatch):
    """Make the warning check see no concurrent managed access, on any device with memory pools.

    Only the property value is faked: creating the resource, the warning and
    its once-per-process lock run for real.
    """
    device = Device()
    device.set_current()

    if not device.properties.memory_pools_supported:
        pytest.skip("Device does not support memory pools")

    properties = Device.properties
    monkeypatch.setattr(
        Device,
        "properties",
        property(lambda self: _PropertiesWithoutConcurrentManagedAccess(properties.__get__(self))),
    )
    reset_concurrent_access_warning()
    try:
        yield device
    finally:
        reset_concurrent_access_warning()


@requires_cuda_13
def test_default_pool_error_without_concurrent_access(device_without_concurrent_managed_access):
    """ManagedMemoryResource() raises RuntimeError when the default pool doesn't support managed."""
    try:
        with pytest.raises(RuntimeError, match="does not support managed allocations"):
            ManagedMemoryResource()
    except CUDAError as e:
        # nvbugs5815123: on some Windows machines the driver fails to reserve VA
        # for the default managed pool lookup and returns CUDA_ERROR_OUT_OF_MEMORY
        # instead of CUDA_ERROR_NOT_SUPPORTED, so the RuntimeError is never raised.
        if sys.platform == "win32" and "CUDA_ERROR_OUT_OF_MEMORY" in str(e):
            pytest.xfail("default managed pool lookup ran out of VA on Windows (nvbugs5815123)")
        raise


@requires_cuda_13
@pytest.mark.thread_unsafe(reason="the patched Device.properties and the warning flag are process-wide")
def test_warning_emitted(faked_no_concurrent_managed_access):
    """ManagedMemoryResource emits a warning when concurrent managed access is unsupported."""
    dev_id = faked_no_concurrent_managed_access.device_id

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with closing(_make_managed_mr(dev_id)):
            pass

        concurrent_warnings = [
            warning for warning in w if "concurrent managed memory access" in str(warning.message).lower()
        ]
        assert len(concurrent_warnings) == 1
        assert concurrent_warnings[0].category is UserWarning
        assert "segfault" in str(concurrent_warnings[0].message).lower()


@requires_cuda_13
@pytest.mark.thread_unsafe(reason="the patched Device.properties and the warning flag are process-wide")
def test_warning_emitted_only_once(faked_no_concurrent_managed_access):
    """Warning fires only once even when multiple ManagedMemoryResources are created."""
    dev_id = faked_no_concurrent_managed_access.device_id

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # Close the first managed pool before creating the second: managed
        # pools cannot be capped with max_size, so holding two open at once
        # can exhaust host virtual address space on VA-constrained platforms.
        with closing(_make_managed_mr(dev_id)):
            pass
        with closing(_make_managed_mr(dev_id)):
            pass

        concurrent_warnings = [
            warning for warning in w if "concurrent managed memory access" in str(warning.message).lower()
        ]
        assert len(concurrent_warnings) == 1
