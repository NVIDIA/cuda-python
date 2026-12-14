# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base classes of the errors that ``cuda.pathfinder`` lookups raise.

The concrete error classes live next to the lookup that raises them. They
keep the built-in base classes they had before these bases existed
(``RuntimeError``, ``ValueError``), so existing ``except`` clauses still work.
"""


class PathfinderError(Exception):
    """Base class of every error that a ``cuda.pathfinder`` lookup raises on purpose."""


class UnknownNameError(PathfinderError, ValueError, RuntimeError):
    """The requested name is not one that ``cuda.pathfinder`` knows.

    Raised for an unknown library, header, binary utility, static library or
    bitcode library name.
    """
