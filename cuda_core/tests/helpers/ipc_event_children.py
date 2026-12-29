# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process targets for IPC-enabled events.

``multiprocessing`` spawn pickles each target by module name. Test modules are
named relative to the rootdir under ``--import-mode=importlib``, so a child
cannot import them; the targets live here, on the ``helpers`` import path.
"""

from cuda.core import (
    Device,
)
from helpers.buffers import make_scratch_buffer, prefix_view
from helpers.child_processes import (
    receive_with_timeout,
)

NBYTES = 64


def event_ipc_child(conn, log):
    log.prefix = " child: "
    device = Device()
    device.set_current()
    stream2 = device.create_stream()
    twos = make_scratch_buffer(device, 2, NBYTES)
    buffer = receive_with_timeout(conn)
    log("got buffer")
    log("ready")
    conn.send("ready")
    e = receive_with_timeout(conn)
    log(f"got event ({hex(e.handle)})")
    stream2.wait(e)
    log("enqueuing copy on stream2")
    prefix_view(buffer, NBYTES).copy_from(twos, stream=stream2)
    log("signaling parent")
    conn.send(None)
    # Free the imported buffer after the copy; the sync drains both before
    # the exporter frees its allocation.
    buffer.close(stream2)
    log("waiting")
    stream2.sync()
    log("done")


def event_properties_child(conn):
    device = Device()
    device.set_current()

    # Get the event. The parent keeps the original alive until the child exits.
    e = receive_with_timeout(conn)
    e.sync()

    # Send its properties.
    conn.send(
        {
            "ipc_descriptor": e.ipc_descriptor,
            "is_ipc_enabled": e.is_ipc_enabled,
            "is_timing_enabled": e.is_timing_enabled,
            "is_blocking_sync": e.is_blocking_sync,
            "device": e.device,
            "context": e.context,
            "is_done": e.is_done,
        }
    )
