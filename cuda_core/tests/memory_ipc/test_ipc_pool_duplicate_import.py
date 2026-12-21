# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Imports of one memory pool in one process share ownership (#3510).

The driver returns the same ``CUmemoryPool`` for every import of a pool in a
process, and the pool's access settings are shared by all of them. Releasing
one import used to revoke device access for the pool (the nvbug 5698116
workaround), which broke the imports that were still open; for a pinned pool
the next device access failed with ``CUDA_ERROR_INVALID_VALUE``. All imports
now share one owner, which revokes access and destroys the pool only when the
last of them is released.
"""

import contextlib
import multiprocessing as mp
import sys

import helpers
import pytest
from helpers.child_processes import run_child
from helpers.ipc_pool_ownership_children import (
    child_close_both_imports_with_outstanding_buffer,
    child_close_one_import,
    child_concurrent_uuid_imports,
    child_dead_registry_entry_is_removed,
    child_gc_during_registration_allows_registry_lookup,
    child_lookups_race_registrations,
    child_register_interrupted_at_every_key_use,
    child_register_reentered_by_gc,
    child_reimport_after_release_with_pending_free,
    child_reimport_races_last_release,
    child_shared_handle_keeps_its_uuid_object,
)

NBYTES = 64
NBYTES = 64

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


class TestIpcPoolDuplicateImport:
    """Repeat imports of one pool in a process share the pool and its access settings."""

    @pytest.fixture(autouse=True)
    def _set_start_method(self):
        # Ensure spawn is used for multiprocessing
        with contextlib.suppress(RuntimeError):
            mp.set_start_method("spawn", force=True)

    @pytest.fixture
    def exported_buffer(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        stream = ipc_device.default_stream
        buffer = ipc_pool_memory_resource.allocate(NBYTES, stream=stream)
        stream.sync()
        yield buffer
        buffer.close(stream)

    @pytest.mark.imported_ipc_device_access
    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_closing_one_import_keeps_the_other_usable(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_close_one_import,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )

    @pytest.mark.imported_ipc_device_access
    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_closing_both_imports_with_an_outstanding_buffer(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_close_both_imports_with_outstanding_buffer,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_reimport_racing_the_last_release_keeps_access(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_reimport_races_last_release,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_registration_reentered_from_garbage_collection(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        run_child(
            child_register_reentered_by_gc, type(ipc_pool_memory_resource), ipc_pool_memory_resource.allocation_handle
        )

    @pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="requires CPython 3.11's allocation-triggered GC")
    @pytest.mark.agent_authored(model="gpt-6.2-sol")
    def test_gc_during_registration_allows_registry_lookup(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        run_child(
            child_gc_during_registration_allows_registry_lookup,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
        )

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    @pytest.mark.parametrize("shared_handle", [False, True], ids=["separate_handles", "shared_handle"])
    @pytest.mark.parametrize("case", ["keep", "close", "fail"])
    def test_registration_interrupted_at_every_use_of_its_key(
        self, ipc_device, ipc_pool_memory_resource, case, shared_handle
    ):
        ipc_device.set_current()
        run_child(
            child_register_interrupted_at_every_key_use,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            case,
            shared_handle,
        )

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_registry_entry_of_a_dropped_resource_is_removed(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        run_child(
            child_dead_registry_entry_is_removed,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
        )

    @pytest.mark.agent_authored(model="claude-fable-5-2")
    def test_shared_handle_keeps_its_uuid_object_after_its_first_owner(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        run_child(
            child_shared_handle_keeps_its_uuid_object,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
        )

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_lookups_racing_registrations_find_registered_resources(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        run_child(
            child_lookups_race_registrations, type(ipc_pool_memory_resource), ipc_pool_memory_resource.allocation_handle
        )

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_concurrent_imports_of_one_uuid_share_a_resource(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        run_child(
            child_concurrent_uuid_imports, type(ipc_pool_memory_resource), ipc_pool_memory_resource.allocation_handle
        )

    # Releasing the last import of a pool with unsynchronized frees pending
    # leaves the driver holding the pool (#3514); the next import must still
    # grant device access.
    @pytest.mark.imported_ipc_device_access
    @pytest.mark.parametrize("import_path", ["single", "raw_handle", "concurrent_uuid"])
    @pytest.mark.agent_authored(model="claude-sonnet-5-5")
    def test_reimport_after_release_with_pending_free(
        self, ipc_device, ipc_pool_memory_resource, exported_buffer, import_path
    ):
        # The child holds the free with a LatchKernel. Check what it needs here:
        # a skip raised in the child would surface as a child failure.
        if helpers.CUDA_INCLUDE_PATH is None:
            pytest.skip("LatchKernel needs the CUDA headers")
        if ipc_device.compute_capability.major < 7:
            pytest.skip("__nanosleep is only available starting Volta (sm70)")
        run_child(
            child_reimport_after_release_with_pending_free,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
            import_path,
        )
