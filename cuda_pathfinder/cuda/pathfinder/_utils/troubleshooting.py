# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pointer from a not-found error message to the troubleshooting page."""

from typing import Final

TROUBLESHOOTING_URL: Final = "https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/troubleshooting.html"


def with_troubleshooting_hint(message: str) -> str:
    """Return *message* followed by a line that points to the troubleshooting page."""
    return f"{message.rstrip()}\nFor help, see {TROUBLESHOOTING_URL}"
