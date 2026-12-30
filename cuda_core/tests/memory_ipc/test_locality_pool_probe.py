# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from multiprocessing import reduction

import pytest
from helpers import IS_LINUX, supports_ipc_mempool
from helpers.child_processes import run_child
from helpers.constants import POOL_SIZE
from helpers.locality_pool_probe import probe_imported_pool, report_pool_location

from cuda.bindings import driver
from cuda.core._utils.cuda_utils import handle_return


@pytest.mark.skipif(not IS_LINUX, reason="probe uses Linux POSIX file descriptor IPC")
@pytest.mark.thread_unsafe
@pytest.mark.agent_authored(model="gpt-6.2-sol")
def test_locality_domain_pool_location_id(init_cuda, capfd):
    """Log the raw IDs across processes without assuming an encoding."""
    device_id = init_cuda.device_id
    driver_version = handle_return(driver.cuDriverGetVersion())
    attr = getattr(driver.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT", None)
    if driver_version < 13040 or attr is None:
        pytest.skip("locality domains need CUDA 13.4+ driver and bindings")
    count = handle_return(driver.cuDeviceGetAttribute(attr, device_id))
    if count < 2:
        pytest.skip(f"device {device_id} exposes {count} locality domain(s)")
    if not supports_ipc_mempool(device_id):
        pytest.skip(f"device {device_id} does not support POSIX FD memory pool IPC")

    handle_type = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    with capfd.disabled():
        print(f"locality-pool-probe: driver={driver_version} device={device_id} domains={count}", flush=True)
        for domain in range(count):
            props = driver.CUmemPoolProps()
            props.allocType = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            props.handleTypes = handle_type
            props.maxSize = POOL_SIZE
            props.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
            props.location.localized.deviceId = device_id
            props.location.localized.localityDomainId = domain

            print(f"locality-pool-probe create: requested_domain={domain} input_id={props.location.id}", flush=True)
            pool = handle_return(driver.cuMemPoolCreate(props))
            try:
                report_pool_location(pool, "export", domain)
                fd = handle_return(driver.cuMemPoolExportToShareableHandle(pool, handle_type, 0))
                try:
                    run_child(probe_imported_pool, reduction.DupFd(fd), device_id, domain)
                finally:
                    os.close(fd)
            finally:
                handle_return(driver.cuMemPoolDestroy(pool))
