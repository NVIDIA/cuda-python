# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Importing a memory pool with the class of the other pool kind raises (#3502).

``DeviceMemoryResource.from_allocation_handle`` used to accept the handle of a
pinned (host) pool, and ``PinnedMemoryResource.from_allocation_handle`` the
handle of a device pool, unless the resource was already registered in the
importing process. The import now checks the pool's location before the
resource is registered. The check needs a CUDA 13 build of cuda.core and a
13.2 or later driver; with either missing, imports behave as before.
"""

import contextlib
import multiprocessing as mp

import pytest
from helpers.child_processes import run_child
from helpers.constants import POOL_SIZE
from helpers.ipc_pool_children import (
    child_concurrent_numa_ids_agree,
    child_import_with_numa_id_without_location_query,
    child_import_without_location_query,
    child_imported_numa_id,
    child_matching_import,
    child_mismatched_import_raises,
    child_numa_id_is_checked_against_driver,
    child_pickle_numa_id,
    child_registered_import_applies_numa_id,
    child_rejected_import_keeps_existing_import,
    child_unpickled_numa_id,
)
from helpers.memory import (
    pool_test_stream,
    skip_if_host_numa_pinned_memory_unsupported,
    skip_if_pool_location_query_unsupported,
)

from cuda.core import (
    PinnedMemoryResource,
    PinnedMemoryResourceOptions,
)

NBYTES = 64

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


NUMA_SYSFS = "/sys/devices/system/node"


def _parse_node_list(text):
    """The node IDs in a sysfs node list such as ``0,2-3``."""
    nodes = set()
    for node_range in text.strip().split(","):
        if node_range:
            first, _, last = node_range.partition("-")
            nodes.update(range(int(first), int(last or first) + 1))
    return nodes


def _nonzero_host_numa_node(sysfs=NUMA_SYSFS):
    """The first NUMA node other than 0 that has host memory, or None.

    A node with memory but no CPUs may be GPU memory, as on Grace systems, and
    cuMemPoolCreate rejects it as a host NUMA location (#3650).
    """
    try:
        with open(f"{sysfs}/has_memory") as f_memory, open(f"{sysfs}/has_cpu") as f_cpu:
            with_memory = _parse_node_list(f_memory.read())
            with_cpu = _parse_node_list(f_cpu.read())
    except FileNotFoundError:
        return None
    return min((node for node in with_memory & with_cpu if node > 0), default=None)


class _IpcPoolFixtures:
    @pytest.fixture(autouse=True)
    def _set_start_method(self):
        # Ensure spawn is used for multiprocessing
        with contextlib.suppress(RuntimeError):
            mp.set_start_method("spawn", force=True)

    @pytest.fixture
    def exported_buffer(self, ipc_device, ipc_pool_memory_resource):
        ipc_device.set_current()
        stream = pool_test_stream(ipc_device)
        buffer = ipc_pool_memory_resource.allocate(NBYTES, stream=stream)
        stream.sync()
        yield buffer
        buffer.close(stream)


@pytest.mark.imported_ipc_device_access
class TestIpcPoolMatchingImport(_IpcPoolFixtures):
    """Importing a pool with the exporter's class works whether or not the pool's kind can be checked."""

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_matching_import_works(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_matching_import,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )


@pytest.mark.imported_ipc_device_access
class TestIpcPoolImportWithoutLocationQuery(_IpcPoolFixtures):
    """With a driver before 13.2, importing with the exporter's class works without the pool kind check."""

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_import_without_location_query(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_import_without_location_query,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )


class TestIpcPoolKind(_IpcPoolFixtures):
    """An import checks that the pool's kind matches the requested class."""

    @pytest.fixture(autouse=True)
    def _require_pool_location_query(self):
        skip_if_pool_location_query_unsupported()

    @pytest.mark.imported_ipc_device_access
    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_mismatched_import_raises(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_mismatched_import_raises,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )

    @pytest.mark.imported_ipc_device_access
    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_rejected_import_keeps_existing_import(self, ipc_pool_memory_resource, exported_buffer):
        run_child(
            child_rejected_import_keeps_existing_import,
            type(ipc_pool_memory_resource),
            ipc_pool_memory_resource.allocation_handle,
            exported_buffer.ipc_descriptor,
        )

    @pytest.mark.known_to_never_run_in_ci(reason="needs a host NUMA node other than 0 with memory and CPUs")
    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_imported_pinned_resource_reports_numa_id(self, ipc_device):
        skip_if_host_numa_pinned_memory_unsupported(ipc_device)
        # An imported resource used to report 0, so node 0 cannot tell the two apart.
        numa_id = _nonzero_host_numa_node()
        if numa_id is None:
            pytest.skip("needs a host NUMA node other than 0 with memory and CPUs")
        ipc_device.set_current()
        mr = PinnedMemoryResource(PinnedMemoryResourceOptions(max_size=POOL_SIZE, ipc_enabled=True, numa_id=numa_id))
        with contextlib.closing(mr):
            assert mr.numa_id == numa_id
            run_child(child_imported_numa_id, mr.allocation_handle, numa_id)
            # Unpickling the resource is the other import path.
            run_child(child_unpickled_numa_id, mr, numa_id)

    @pytest.mark.agent_authored(model="claude-sonnet-5-5")
    def test_numa_id_is_checked_against_driver(self, ipc_pinned_memory_resource):
        run_child(child_numa_id_is_checked_against_driver, ipc_pinned_memory_resource.allocation_handle)


class TestPinnedImportNumaId(_IpcPoolFixtures):
    """Without a location query, an imported pinned pool's node comes from the caller or the pickle (#3508)."""

    @pytest.mark.agent_authored(model="claude-sonnet-5-5")
    def test_import_uses_given_numa_id(self, ipc_pinned_memory_resource):
        run_child(child_import_with_numa_id_without_location_query, ipc_pinned_memory_resource.allocation_handle)

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_pickle_numa_id(self, ipc_pinned_memory_resource):
        mr = ipc_pinned_memory_resource
        parent_conn, child_conn = mp.Pipe()
        with parent_conn, child_conn:
            parent_conn.send(mr)
            run_child(child_pickle_numa_id, child_conn, mr.allocation_handle, mr.numa_id)

    @pytest.mark.agent_authored(model="claude-sonnet-5-5")
    def test_registered_import_applies_numa_id(self, ipc_pinned_memory_resource):
        run_child(child_registered_import_applies_numa_id, ipc_pinned_memory_resource.allocation_handle)

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    def test_concurrent_imports_agree_on_numa_id(self, ipc_pinned_memory_resource):
        run_child(child_concurrent_numa_ids_agree, ipc_pinned_memory_resource.allocation_handle)

    @pytest.mark.agent_authored(model="claude-opus-5-5")
    @pytest.mark.parametrize(("numa_id", "error"), [(-1, ValueError), (2**40, ValueError), (1.75, TypeError)])
    def test_invalid_numa_id_raises(self, numa_id, error):
        # Rejected before the handle is used or CUDA is initialized.
        with pytest.raises(error):
            PinnedMemoryResource.from_allocation_handle(0, numa_id=numa_id)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize(
    ("has_memory", "has_cpu", "expected"),
    [
        ("0-1", "0", None),  # GH200: CPU memory at node 0, GPU memory at node 1
        ("0-9", "0", None),  # GH200 with MIG nodes
        ("0-1", "0-1", 1),  # two-socket host
        ("0,2-3", "0,3", 3),  # the CPU-less node 2 is skipped
        ("0", "0", None),
    ],
)
def test_nonzero_host_numa_node(tmp_path, has_memory, has_cpu, expected):
    (tmp_path / "has_memory").write_text(has_memory + "\n")
    (tmp_path / "has_cpu").write_text(has_cpu + "\n")
    assert _nonzero_host_numa_node(str(tmp_path)) == expected


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_nonzero_host_numa_node_without_sysfs(tmp_path):
    assert _nonzero_host_numa_node(str(tmp_path)) is None
