# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

from cuda.bindings import driver
from cuda.core import Device
from cuda.core._utils.cuda_utils import handle_return


def report_pool_location(pool, stage, domain):
    attr = driver.CUmemPool_attribute
    location_type = handle_return(driver.cuMemPoolGetAttribute(pool, attr.CU_MEMPOOL_ATTR_LOCATION_TYPE))
    location_id = handle_return(driver.cuMemPoolGetAttribute(pool, attr.CU_MEMPOOL_ATTR_LOCATION_ID))
    domain_id = handle_return(driver.cuMemPoolGetAttribute(pool, attr.CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID))
    print(
        f"locality-pool-probe {stage}: requested_domain={domain} "
        f"LOCATION_TYPE={location_type} LOCATION_ID={location_id} "
        f"(0x{location_id & 0xFFFFFFFF:08x}) LOCALITY_DOMAIN_ID={domain_id}",
        flush=True,
    )


def probe_imported_pool(fd_token, device_id, domain):
    fd = fd_token.detach()
    try:
        Device(device_id).set_current()
        try:
            handle_type = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            pool = handle_return(driver.cuMemPoolImportFromShareableHandle(fd, handle_type, 0))
            try:
                report_pool_location(pool, "import", domain)
            finally:
                handle_return(driver.cuMemPoolDestroy(pool))
        finally:
            handle_return(driver.cuCtxPopCurrent())
    finally:
        os.close(fd)
