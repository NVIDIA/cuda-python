# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe: which ways of putting a host-located allocation into a CUDA graph does
this driver accept?  Pure cuda.bindings; no cuda.core involved.

Usage: python probe_graph_host_alloc.py [device_ordinal]

TEMPORARY EXPERIMENT for NVIDIA/cuda-python#3588; not meant to merge.
"""

import platform
import sys

from cuda.bindings import driver as cu

OK = cu.CUresult.CUDA_SUCCESS
T = cu.CUmemLocationType
A = cu.CUdevice_attribute
MB = 1 << 20


def call(r):
    err, *v = r
    if len(v) == 1:
        return err, v[0]
    return err, v


def ok(r):
    err, v = call(r)
    if err != OK:
        raise RuntimeError(err)
    return v


ok(cu.cuInit(0))
ordinal = 0
if len(sys.argv) > 1:
    ordinal = int(sys.argv[1])
dev = ok(cu.cuDeviceGet(ordinal))
ctx = ok(cu.cuDevicePrimaryCtxRetain(dev))
ok(cu.cuCtxSetCurrent(ctx))

name = ok(cu.cuDeviceGetName(128, dev)).split(b"\0")[0].decode()
drv = ok(cu.cuDriverGetVersion())
print(
    f"PROBE device={name!r} driver_api={drv // 1000}.{(drv % 1000) // 10} os={platform.system()} {platform.release()}"
)
for attr in (
    "MEMORY_POOLS_SUPPORTED",
    "HOST_MEMORY_POOLS_SUPPORTED",
    "HOST_NUMA_MEMORY_POOLS_SUPPORTED",
    "HOST_NUMA_ID",
    "INTEGRATED",
    "PAGEABLE_MEMORY_ACCESS",
    "PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES",
    "CONCURRENT_MANAGED_ACCESS",
    "TCC_DRIVER",
    "HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED",
    "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED",
):
    full = f"CU_DEVICE_ATTRIBUTE_{attr}"
    if hasattr(A, full):
        err, v = call(cu.cuDeviceGetAttribute(getattr(A, full), dev))
        if err == OK:
            print(f"ATTR {attr}={v}")
        else:
            print(f"ATTR {attr}=<{err.name}>")


def pool_props(alloc_type, loc_type, loc_id):
    p = cu.CUmemPoolProps()
    p.allocType = alloc_type
    p.handleTypes = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
    p.location.type = loc_type
    p.location.id = loc_id
    return p


def dev_access():
    d = cu.CUmemAccessDesc()
    d.location.type = T.CU_MEM_LOCATION_TYPE_DEVICE
    d.location.id = int(dev)
    d.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    return d


PINNED = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
MANAGED = getattr(cu.CUmemAllocationType, "CU_MEM_ALLOCATION_TYPE_MANAGED", None)

LOCS = [
    ("DEVICE", T.CU_MEM_LOCATION_TYPE_DEVICE, int(dev)),
    ("HOST/0", T.CU_MEM_LOCATION_TYPE_HOST, 0),
    ("HOST/-1", T.CU_MEM_LOCATION_TYPE_HOST, -1),
    ("HOST_NUMA/0", T.CU_MEM_LOCATION_TYPE_HOST_NUMA, 0),
    ("HOST_NUMA_CURRENT/0", T.CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT, 0),
]
ALLOC_TYPES = [("PINNED", PINNED)]
if MANAGED is not None:
    ALLOC_TYPES.append(("MANAGED", MANAGED))


def row(kind, what, err, extra=""):
    print(f"RESULT {kind:<34} {what:<34} {err}{extra}")


# 1. Baseline: can a pool with this location be created, and can it be
#    allocated from eagerly (outside any graph)?
s = ok(cu.cuStreamCreate(0))
pools = {}
for an, at in ALLOC_TYPES:
    for ln, lt, lid in LOCS:
        key = f"{an} {ln}"
        err, pool = call(cu.cuMemPoolCreate(pool_props(at, lt, lid)))
        row("cuMemPoolCreate", key, err.name)
        if err != OK:
            continue
        pools[key] = pool
        err, ptr = call(cu.cuMemAllocFromPoolAsync(MB, pool, s))
        extra = ""
        if err == OK:
            e2, _ = call(cu.cuMemsetD8Async(ptr, 1, MB, s))
            e3 = cu.cuStreamSynchronize(s)[0]
            extra = f" (memset {e2.name}, sync {e3.name})"
            cu.cuMemFreeAsync(ptr, s)
            cu.cuStreamSynchronize(s)
        row("eager cuMemAllocFromPoolAsync", key, err.name, extra)


def try_graph_launch(g):
    """Instantiate + launch + sync; returns status string."""
    err, ge = call(cu.cuGraphInstantiate(g, 0))
    if err != OK:
        return f"instantiate {err.name}"
    e1 = cu.cuGraphLaunch(ge, s)[0]
    e2 = cu.cuStreamSynchronize(s)[0]
    cu.cuGraphExecDestroy(ge)
    return f"launch {e1.name}, sync {e2.name}"


# 2. Explicit graph node, legacy entry point (CUDA_MEM_ALLOC_NODE_PARAMS v1).
# 3. Explicit graph node, cuGraphAddNode (CUgraphNodeParams / v2 params).
for an, at in ALLOC_TYPES:
    for ln, lt, lid in LOCS:
        for with_access in (False, True):
            key = f"{an} {ln}"
            if with_access:
                key += " +devRW"
            # v1
            g = ok(cu.cuGraphCreate(0))
            p = cu.CUDA_MEM_ALLOC_NODE_PARAMS()
            p.poolProps = pool_props(at, lt, lid)
            p.bytesize = MB
            if with_access:
                p.accessDescs = [dev_access()]
                p.accessDescCount = 1
            err, node = call(cu.cuGraphAddMemAllocNode(g, None, 0, p))
            extra = ""
            if err == OK:
                fe, _ = call(cu.cuGraphAddMemFreeNode(g, [node], 1, p.dptr))
                extra = f" (free node {fe.name}; {try_graph_launch(g)})"
            row("cuGraphAddMemAllocNode", key, err.name, extra)
            cu.cuGraphDestroy(g)
            # v2 via cuGraphAddNode
            g = ok(cu.cuGraphCreate(0))
            np_ = cu.CUgraphNodeParams()
            np_.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEM_ALLOC
            np_.alloc.poolProps = pool_props(at, lt, lid)
            np_.alloc.bytesize = MB
            if with_access:
                np_.alloc.accessDescs = [dev_access()]
                np_.alloc.accessDescCount = 1
            try:
                err, node = call(cu.cuGraphAddNode(g, None, None, 0, np_))  # 13.x signature
            except TypeError:
                err, node = call(cu.cuGraphAddNode(g, None, 0, np_))  # 12.x signature
            extra = ""
            if err == OK:
                extra = f" ({try_graph_launch(g)})"
            row("cuGraphAddNode(MEM_ALLOC)", key, err.name, extra)
            cu.cuGraphDestroy(g)

# 4. Stream capture of an allocation from an explicit pool.
for key, pool in pools.items():
    cs = ok(cu.cuStreamCreate(0))
    ok(cu.cuStreamBeginCapture(cs, cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED))
    err, ptr = call(cu.cuMemAllocFromPoolAsync(MB, pool, cs))
    if err == OK:
        cu.cuMemFreeAsync(ptr, cs)
    errc, g = call(cu.cuStreamEndCapture(cs))
    extra = f" (end capture {errc.name}"
    if errc == OK and err == OK:
        extra += f"; {try_graph_launch(g)}"
    extra += ")"
    row("captured cuMemAllocFromPoolAsync", key, err.name, extra)
    if errc == OK:
        cu.cuGraphDestroy(g)
    cu.cuStreamDestroy(cs)

# 5. Stream capture of cuMemAllocAsync with the host-location default pool
#    (cuMemGetDefaultMemPool exists from 13.0).
if hasattr(cu, "cuMemGetDefaultMemPool"):
    for an, at in ALLOC_TYPES:
        for ln, lt, lid in LOCS[1:]:
            loc = cu.CUmemLocation()
            loc.type = lt
            loc.id = lid
            err, pool = call(cu.cuMemGetDefaultMemPool(loc, at))
            key = f"{an} {ln}"
            if err != OK:
                row("cuMemGetDefaultMemPool", key, err.name)
                continue
            cs = ok(cu.cuStreamCreate(0))
            ok(cu.cuStreamBeginCapture(cs, cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED))
            err, ptr = call(cu.cuMemAllocFromPoolAsync(MB, pool, cs))
            if err == OK:
                cu.cuMemFreeAsync(ptr, cs)
            errc, g = call(cu.cuStreamEndCapture(cs))
            row("captured alloc from default pool", key, err.name, f" (end capture {errc.name})")
            if errc == OK:
                cu.cuGraphDestroy(g)
            cu.cuStreamDestroy(cs)

for p in pools.values():
    cu.cuMemPoolDestroy(p)
print("PROBE done")
