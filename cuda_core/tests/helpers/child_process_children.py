# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simple child-process targets used to test helpers.child_processes itself.

Defined here rather than in test_child_processes.py so that multiprocessing.spawn
can import them regardless of the working directory.
"""

import threading


def _write_arguments(path, *args):
    path.write_text(repr(args))


def _exit_failure():
    raise SystemExit(7)


def _wait_forever(ready):
    ready.set()
    threading.Event().wait()


def _echo_once(connection):
    connection.send(connection.recv())


def _exit_failure_with_connection(connection):
    raise SystemExit(7)


def _exit_without_sending(connection):
    pass


def _wait_forever_with_connection(connection, ready):
    _wait_forever(ready)
