# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Binary file I/O between the filesystem and host or CUDA device memory."""

from ._batch import read_batch, write_batch
from ._file import open_file
from ._iterator import iter_files

__all__ = ["configure", "iter_files", "open_file", "read_batch", "write_batch"]


def configure(*, allow_compat_mode: bool) -> None:
    """Set whether cuFile can fall back to compatibility mode in this process.

    By default, cuFile allows fallback according to its deployment settings.
    Call before any client initializes cuFile. The setter requires cuFile 1.14
    or newer and overrides the corresponding environment and JSON settings.
    """
    from cuda.bindings import cufile

    cufile.set_parameter_bool(cufile.BoolConfigParameter.PROPERTIES_ALLOW_COMPAT_MODE, allow_compat_mode)
