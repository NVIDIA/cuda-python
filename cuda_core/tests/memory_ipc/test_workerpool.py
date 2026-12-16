# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import multiprocessing as mp
import pickle
from itertools import cycle

import pytest
from helpers.buffers import PatternGen
from helpers.ipc_buffer_children import (
    descriptor_pool_init_worker,
    descriptor_pool_process_buffer,
    pool_process_buffer,
    registry_pool_init_worker,
    registry_pool_process_buffer,
)

NBYTES = 64
NWORKERS = 2
NMRS = 3
NTASKS = 20

# these tests spawn new processes and files which fails for very many threads;
# child processes and IPC fixtures are shared across workers (#2784); cap at two threads
pytestmark = pytest.mark.parallel_threads_limit(2)


class TestIpcWorkerPool:
    """
    Map a function over shared buffers using a worker pool to distribute work.

    This demonstrates the simplest interface, though not the most efficient
    one.  Each buffer transfer involes a deep transfer of the associated memory
    resource (duplicates are ignored on the receiving end).
    """

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("nmrs", (1, NMRS))
    def test_main(self, ipc_device, ipc_memory_resource_factory, nmrs):
        device = ipc_device
        mrs = [ipc_memory_resource_factory() for _ in range(nmrs)]
        buffers = []
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = device.create_stream()

        try:
            buffers = [mr.allocate(NBYTES, stream=stream) for mr, _ in zip(cycle(mrs), range(NTASKS))]
            stream.sync()

            with mp.Pool(NWORKERS) as pool:
                pool.map(pool_process_buffer, buffers)

            pgen = PatternGen(device, NBYTES, stream=stream)
            for buffer in buffers:
                pgen.verify_buffer(buffer, seed=True)
        finally:
            for buffer in buffers:
                buffer.close()
            stream.sync()


class TestIpcWorkerPoolUsingIPCDescriptors:
    """
    Test buffer sharing using IPC descriptors.

    The memory resources are passed to subprocesses at startup. Buffers are
    passed by their handles and reconstructed using the corresponding resource.
    """

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("nmrs", (1, NMRS))
    def test_main(self, ipc_device, ipc_memory_resource_factory, nmrs):
        device = ipc_device
        mrs = [ipc_memory_resource_factory() for _ in range(nmrs)]
        buffers = []
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = device.create_stream()

        try:
            buffers = [mr.allocate(NBYTES, stream=stream) for mr, _ in zip(cycle(mrs), range(NTASKS))]
            stream.sync()

            with mp.Pool(NWORKERS, initializer=descriptor_pool_init_worker, initargs=(mrs,)) as pool:
                pool.starmap(
                    descriptor_pool_process_buffer,
                    [(mrs.index(buffer.memory_resource), buffer.ipc_descriptor) for buffer in buffers],
                )

            pgen = PatternGen(device, NBYTES, stream=stream)
            for buffer in buffers:
                pgen.verify_buffer(buffer, seed=True)
        finally:
            for buffer in buffers:
                buffer.close()
            stream.sync()


class TestIpcWorkerPoolUsingRegistry:
    """
    Test buffer sharing using the memory resource registry.

    The memory resources are passed to subprocesses at startup, which
    implicitly registers them. Buffers are passed via serialization and matched
    to the corresponding memory resource through the registry. This is more
    complicated than the simple example (first, above) but passes buffers more
    efficiently.
    """

    # Pool-only: plain pickle cannot carry the file descriptors of a
    # VirtualMemoryResource buffer, and VMM has no registry.
    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize("nmrs", (1, NMRS))
    def test_main(self, ipc_device, ipc_pool_memory_resource_factory, nmrs):
        device = ipc_device
        mrs = [ipc_pool_memory_resource_factory() for _ in range(nmrs)]
        buffers = []
        # Own stream: the shared legacy default stream can hang libcuda when tests run in threads.
        stream = device.create_stream()

        try:
            buffers = [mr.allocate(NBYTES, stream=stream) for mr, _ in zip(cycle(mrs), range(NTASKS))]
            stream.sync()

            with mp.Pool(NWORKERS, initializer=registry_pool_init_worker, initargs=(mrs,)) as pool:
                pool.starmap(registry_pool_process_buffer, [(device, pickle.dumps(buffer)) for buffer in buffers])

            pgen = PatternGen(device, NBYTES, stream=stream)
            for buffer in buffers:
                pgen.verify_buffer(buffer, seed=True)
        finally:
            for buffer in buffers:
                buffer.close()
            stream.sync()
