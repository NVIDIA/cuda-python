# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public error classes share two base classes and keep their old ones."""

import pytest

import cuda.pathfinder as pathfinder


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize(
    ("error_type", "bases_kept"),
    [
        (pathfinder.DynamicLibNotFoundError, (RuntimeError,)),
        (pathfinder.DynamicLibNotAvailableError, (pathfinder.DynamicLibNotFoundError, RuntimeError)),
        (pathfinder.DynamicLibUnknownError, (pathfinder.DynamicLibNotFoundError, RuntimeError)),
        (pathfinder.StaticLibNotFoundError, (RuntimeError,)),
        (pathfinder.BitcodeLibNotFoundError, (RuntimeError,)),
        (pathfinder.UnsupportedArchError, (RuntimeError,)),
        (pathfinder.UnsupportedBinaryError, ()),
        (pathfinder.UnknownNameError, ()),
    ],
)
def test_every_public_error_is_a_pathfinder_error_and_keeps_its_old_bases(error_type, bases_kept):
    assert issubclass(error_type, pathfinder.PathfinderError)
    for base in bases_kept:
        assert issubclass(error_type, base)


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize(
    ("lookup", "old_error_type", "message"),
    [
        (
            pathfinder.load_nvidia_dynamic_lib,
            pathfinder.DynamicLibUnknownError,
            "Unknown library name: 'not_a_real_name'",
        ),
        (pathfinder.find_nvidia_header_directory, RuntimeError, "Unknown header name: 'not_a_real_name'"),
        (pathfinder.locate_nvidia_header_directory, RuntimeError, "Unknown header name: 'not_a_real_name'"),
        (
            pathfinder.find_nvidia_binary_utility,
            pathfinder.UnsupportedBinaryError,
            "'not_a_real_name' is not supported",
        ),
        (pathfinder.find_static_lib, ValueError, "Unknown static library: 'not_a_real_name'"),
        (pathfinder.locate_static_lib, ValueError, "Unknown static library: 'not_a_real_name'"),
        (pathfinder.find_bitcode_lib, ValueError, "Unknown bitcode library: 'not_a_real_name'"),
        (pathfinder.locate_bitcode_lib, ValueError, "Unknown bitcode library: 'not_a_real_name'"),
    ],
)
def test_every_lookup_raises_unknown_name_error_for_an_unknown_name(lookup, old_error_type, message):
    with pytest.raises(pathfinder.UnknownNameError, match=message) as exc_info:
        lookup("not_a_real_name")

    assert isinstance(exc_info.value, old_error_type)
    # No built-in base was added: an existing chain of except clauses picks the same handler as before.
    builtin_bases = {base for base in (ValueError, RuntimeError) if isinstance(exc_info.value, base)}
    assert builtin_bases == {base for base in (ValueError, RuntimeError) if issubclass(old_error_type, base)}
