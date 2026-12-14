# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base classes of the named errors that ``cuda.pathfinder`` lookups raise.

The concrete error classes live next to the lookup that raises them. They
keep the built-in base classes they had before these bases existed
(``RuntimeError``, ``ValueError``), so existing ``except`` clauses still work.
"""


class PathfinderError(Exception):
    """Base class of the errors that say what a ``cuda.pathfinder`` lookup could not provide.

    It covers an unknown name, a component that is not available on this
    platform, a component that was not found, and an unsupported Python
    architecture on Windows.

    Other failures are not covered and keep their own types, mostly
    ``RuntimeError``: a library that was found but could not be loaded, a
    failed CUDA Toolkit root probe, invalid Nsight registry data, and a
    Windows machine architecture that cannot be determined.
    """


class UnknownNameError(PathfinderError):
    """The requested name is not one that ``cuda.pathfinder`` knows.

    Raised for an unknown library, header, binary utility, static library or
    bitcode library name. Each lookup raises a subclass that also has the
    built-in base that lookup raised before this class existed, and no other,
    so the order of existing ``except`` clauses still decides the same way.
    """
