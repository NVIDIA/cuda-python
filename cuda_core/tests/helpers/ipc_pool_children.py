# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for memory pool imports: pool kind, location and NUMA checks, and concurrent imports.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

import contextlib
import functools
import threading

import pytest

from cuda.bindings import driver
from cuda.core import (
    Buffer,
    Device,
    DeviceMemoryResource,
    PinnedMemoryResource,
)
from cuda.core._memory import _memory_pool
from cuda.core._memory._buffer import _live_owned_mempool_count
from cuda.core._memory._pinned_memory_resource import _deep_reduce_pinned_memory_resource
from helpers.constants import CHILD_THREADS
from helpers.contexts import assert_no_cuda_warning
from helpers.memory import (
    child_device_keeping_pool_count,
    drain_on_exit,
    enter_imported_pool,
    import_pool_resource,
    pool_access_by_device,
)
from helpers.misc import run_in_threads


def ipc_concurrent_import_child(queue):
    device = Device()
    device.set_current()
    mr = queue.get()
    descriptor = queue.get()

    # One descriptor for every thread is enough: the mutex is taken before the
    # pointer cache is consulted, so a thread that would have been a cache hit
    # still blocks on the lock while holding the GIL.
    barrier = threading.Barrier(CHILD_THREADS)

    def importer():
        # A current context, so the import succeeds and nothing is reported.
        Device().set_current()
        barrier.wait()
        Buffer.from_ipc_descriptor(mr, descriptor, stream=device.default_stream).close()

    try:
        run_in_threads([importer] * CHILD_THREADS, barrier=barrier)
    finally:
        # Drain the imported frees before the exporter frees its allocation.
        device.sync()


def _other_class(mr_type):
    return DeviceMemoryResource if mr_type is PinnedMemoryResource else PinnedMemoryResource


def _assert_import_raises(mr_type, device, alloc_handle):
    # Releasing the rejected import cannot raise; a failed cuMemPoolDestroy
    # surfaces only as a CUDAWarning.
    with assert_no_cuda_warning(), pytest.raises(TypeError):
        import_pool_resource(_other_class(mr_type), device, alloc_handle)


def child_mismatched_import_raises(mr_type, alloc_handle, descriptor):
    with child_device_keeping_pool_count() as (device, baseline):
        stream = device.default_stream

        # Neither handle has a registered resource in this process: a raw file
        # descriptor carries no UUID, and nothing has imported the UUID yet.
        _assert_import_raises(mr_type, device, int(alloc_handle))
        _assert_import_raises(mr_type, device, alloc_handle)
        assert _live_owned_mempool_count() == baseline

        # The rejected imports did not register the UUID, so the matching class imports it.
        with contextlib.ExitStack() as stack:
            drain_on_exit(stack, stream)
            mr = enter_imported_pool(stack, mr_type, device, alloc_handle)
            buffer = stack.enter_context(Buffer.from_ipc_descriptor(mr, descriptor, stream=stream))
            buffer.fill(7, stream=stream)


def child_rejected_import_keeps_existing_import(mr_type, alloc_handle, descriptor):
    device = Device()
    device.set_current()
    stream = device.default_stream

    # The driver returns the same pool for every import in a process, so the
    # rejected import must not destroy the pool or revoke any device's access
    # to it, including peer access and while a buffer from it is alive.
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        mr = enter_imported_pool(stack, mr_type, device, int(alloc_handle))
        if mr_type is DeviceMemoryResource:
            mr.peer_accessible_by = [
                dev
                for dev in Device.get_all_devices()
                if dev.device_id != device.device_id and dev.can_access_peer(device)
            ]
        buffer = stack.enter_context(Buffer.from_ipc_descriptor(mr, descriptor, stream=stream))
        access = pool_access_by_device(mr)
        assert access[device.device_id] == driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        _assert_import_raises(mr_type, device, int(alloc_handle))
        assert pool_access_by_device(mr) == access

        buffer.fill(7, stream=stream)


def child_imported_numa_id(alloc_handle, numa_id):
    device = Device()
    device.set_current()
    with contextlib.ExitStack() as stack:
        mr = enter_imported_pool(stack, PinnedMemoryResource, device, alloc_handle)
        assert mr.numa_id == numa_id


def child_unpickled_numa_id(mr, numa_id):
    # The resource was unpickled while the child's arguments were loaded.
    with contextlib.closing(mr):
        assert mr.numa_id == numa_id


def _without_location_query():
    # Stand in for a 13.0 or 13.1 driver, as test_program_compile_cache.py does
    # for _program: MP_location_query_available reads driver_version from the
    # _memory_pool module on every import. The monkeypatch fixture cannot reach a
    # spawned child, and this process exits after the test.
    _memory_pool.driver_version = lambda: (13, 1, 0)


# A node that the tests cannot confuse with the pool's actual node or with
# Cython's zero initialization. Without a location query nothing checks it
# against the pool.
CLAIMED_NUMA_ID = 7


def child_import_with_numa_id_without_location_query(alloc_handle):
    _without_location_query()
    device = Device()
    device.set_current()

    # A raw file descriptor carries no UUID, so each import is a separate resource.
    with contextlib.ExitStack() as stack:
        omitted = enter_imported_pool(stack, PinnedMemoryResource, device, int(alloc_handle))
        with pytest.raises(RuntimeError):
            _ = omitted.numa_id
        given = enter_imported_pool(stack, PinnedMemoryResource, device, int(alloc_handle), CLAIMED_NUMA_ID)
        assert given.numa_id == CLAIMED_NUMA_ID


def child_pickle_numa_id(conn, alloc_handle, numa_id):
    _without_location_query()
    device = Device()
    device.set_current()

    with contextlib.ExitStack() as stack:
        # Receiving the resource unpickles it, which imports the pool without a
        # location query. The patch above has to come first, so the resource
        # cannot be an argument of run_child, which unpickles before this runs.
        mr = stack.enter_context(contextlib.closing(conn.recv()))
        assert mr.numa_id == numa_id

        # An imported resource sends on only a node it knows. The reducer is
        # called directly because a third process would need the same patch.
        unknown = enter_imported_pool(stack, PinnedMemoryResource, device, int(alloc_handle))
        assert _deep_reduce_pinned_memory_resource(unknown)[1][1] is None

        known = enter_imported_pool(stack, PinnedMemoryResource, device, int(alloc_handle), CLAIMED_NUMA_ID)
        assert _deep_reduce_pinned_memory_resource(known)[1][1] == CLAIMED_NUMA_ID


def child_registered_import_applies_numa_id(alloc_handle):
    _without_location_query()
    with child_device_keeping_pool_count() as (device, _baseline), contextlib.ExitStack() as stack:
        mr = enter_imported_pool(stack, PinnedMemoryResource, device, alloc_handle)
        with pytest.raises(RuntimeError):
            _ = mr.numa_id
        # The handle's UUID is now registered, so the resource is returned, and
        # it takes the node that its first import lacked.
        assert PinnedMemoryResource.from_allocation_handle(alloc_handle, numa_id=CLAIMED_NUMA_ID) is mr
        assert mr.numa_id == CLAIMED_NUMA_ID
        assert PinnedMemoryResource.from_allocation_handle(alloc_handle, numa_id=CLAIMED_NUMA_ID) is mr
        with pytest.raises(ValueError):
            PinnedMemoryResource.from_allocation_handle(alloc_handle, numa_id=CLAIMED_NUMA_ID + 1)
        assert PinnedMemoryResource.from_allocation_handle(alloc_handle) is mr
        assert mr.numa_id == CLAIMED_NUMA_ID


def child_concurrent_numa_ids_agree(alloc_handle):
    _without_location_query()
    with child_device_keeping_pool_count() as (device, _baseline), contextlib.ExitStack() as stack:
        mr = enter_imported_pool(stack, PinnedMemoryResource, device, alloc_handle)
        barrier = threading.Barrier(CHILD_THREADS)
        adopted = []

        def importer(numa_id):
            barrier.wait()
            try:
                PinnedMemoryResource.from_allocation_handle(alloc_handle, numa_id=numa_id)
            except ValueError:
                return
            adopted.append(numa_id)

        # Each thread names a different node for a resource whose node is unknown.
        run_in_threads(
            [functools.partial(importer, CLAIMED_NUMA_ID + i) for i in range(CHILD_THREADS)],
            barrier=barrier,
            timeout=60,
        )
        # Exactly one node wins, and no import that named another node succeeds.
        assert adopted == [mr.numa_id]


def child_numa_id_is_checked_against_driver(alloc_handle):
    with child_device_keeping_pool_count() as (device, _baseline):
        first = import_pool_resource(PinnedMemoryResource, device, int(alloc_handle))
        node = first.numa_id
        # Imports of one pool share a native owner that releases the driver's
        # references only when the last import closes. Close the first so that the
        # rejected import below is the last one and its release happens in the capture.
        first.close()
        # Releasing the rejected import cannot raise; a failed cuMemPoolDestroy
        # surfaces only as a CUDAWarning.
        with assert_no_cuda_warning(), pytest.raises(ValueError):
            PinnedMemoryResource.from_allocation_handle(int(alloc_handle), numa_id=node + 1)

        with contextlib.ExitStack() as stack:
            matching = enter_imported_pool(stack, PinnedMemoryResource, device, int(alloc_handle), node)
            assert matching.numa_id == node


def child_matching_import(mr_type, alloc_handle, descriptor):
    device = Device()
    device.set_current()
    stream = device.default_stream

    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        # The raw file descriptor and the IPCAllocationHandle are the two import paths.
        from_fd = enter_imported_pool(stack, mr_type, device, int(alloc_handle))
        from_handle = enter_imported_pool(stack, mr_type, device, alloc_handle)
        assert isinstance(from_fd, mr_type)
        assert isinstance(from_handle, mr_type)

        buffer = stack.enter_context(Buffer.from_ipc_descriptor(from_fd, descriptor, stream=stream))
        buffer.fill(7, stream=stream)


def child_import_without_location_query(mr_type, alloc_handle, descriptor):
    _without_location_query()
    device = Device()
    device.set_current()
    stream = device.default_stream

    # Importing with the exporter's class must not need the location query. A
    # wrong-class import is not tested here: without the pool kind check it
    # runs the other class's initialization on the wrong kind of pool, which
    # can fail on some topologies (a pinned import of a device pool grants
    # every device access, which needs peer access; #3540).
    with contextlib.ExitStack() as stack:
        drain_on_exit(stack, stream)
        mr = enter_imported_pool(stack, mr_type, device, int(alloc_handle))
        buffer = stack.enter_context(Buffer.from_ipc_descriptor(mr, descriptor, stream=stream))
        buffer.fill(7, stream=stream)
