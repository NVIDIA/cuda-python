# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cuda.bindings import utils
from cuda.bindings._version import __version__

# TEMPORARY: touch cuda_bindings_13 so CI builds the bindings Cython-test artifacts (PR #3659 nightly check). Drop before merge.
