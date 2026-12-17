# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for the IPC error tests (memory_ipc/test_errors.py).

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

import pickle

from cuda.core import Buffer, Device
from helpers.child_processes import CHILD_TIMEOUT_SEC

NBYTES = 64


def run_error_child(action, pipe, device, mr):
    """Child process that pushes IPC errors to a shared pipe for testing.

    ``action(queue, device, mr)`` is the scenario's child half.
    """
    device.set_current()
    try:
        action(pipe[0], device, mr)
    except Exception as e:
        exc_info = type(e), str(e)
    else:
        exc_info = None, None
    # An import rejected after mapping (an oversized descriptor) enqueues the
    # free of its mapping; drain it before the exporter frees its allocation.
    device.sync()
    pipe[1].put(exc_info)


def import_oversized_descriptor(queue, device, mr):
    oversized = queue.get(timeout=CHILD_TIMEOUT_SEC)
    Buffer.from_ipc_descriptor(mr, oversized, stream=device.default_stream)


def allocate_from_imported_mr(queue, device, mr):
    mr = queue.get(timeout=CHILD_TIMEOUT_SEC)
    buffer = mr.allocate(NBYTES, stream=device.default_stream)
    buffer.close()


def import_with_wrong_mr(queue, device, mr):
    mr, buffer_desc = queue.get(timeout=CHILD_TIMEOUT_SEC)
    Buffer.from_ipc_descriptor(mr, buffer_desc, stream=device.default_stream).close()


def import_buffer_as_descriptor(queue, device, mr):
    buffer = queue.get(timeout=CHILD_TIMEOUT_SEC)
    Buffer.from_ipc_descriptor(mr, buffer, stream=device.default_stream)


def unpickle_dangling_buffer(queue, device, mr):
    Device().set_current()
    buffer_s = queue.get(timeout=CHILD_TIMEOUT_SEC)
    pickle.loads(buffer_s)  # noqa: S301
