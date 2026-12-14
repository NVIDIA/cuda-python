# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``python -m cuda.pathfinder``: report which CUDA components are found, and where."""

import sys

from cuda.pathfinder._report import main

sys.exit(main())
