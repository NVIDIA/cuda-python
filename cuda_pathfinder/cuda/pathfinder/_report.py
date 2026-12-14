# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The report printed by ``python -m cuda.pathfinder``.

It runs every public finder for every supported name and prints one line per
component: where it was found and its path, or that it was not found.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import cuda.pathfinder as pathfinder
from cuda.pathfinder._dynamic_libs.supported_nvidia_libs import ALL_AVAILABLE_LIBNAMES
from cuda.pathfinder._headers.header_descriptor import HEADER_DESCRIPTORS
from cuda.pathfinder._utils.platform_aware import current_platform

_ENV_VARS = ("CUDA_PATH", "CUDA_HOME", "CONDA_PREFIX")
_NOT_FOUND = "not found"
# Shown for a hit when the finder does not say where the component was found.
_FOUND = "found"
# Shown when a lookup failed for a reason other than "not found", for example
# a library that was found but could not be loaded.
_ERROR = "error"


@dataclass(frozen=True)
class Row:
    """The outcome of looking for one component."""

    name: str
    abs_path: str | None = None
    # Where the component was found; empty when the finder does not say.
    found_via: str = ""
    # Why the component was not found; empty for a hit or when the finder gives no reason.
    miss_reason: str = ""
    # The lookup raised something other than its not-found error; miss_reason holds it.
    is_error: bool = False


@dataclass(frozen=True)
class Section:
    title: str
    rows: tuple[Row, ...]


def _library_row(name: str) -> Row:
    try:
        loaded = pathfinder.load_nvidia_dynamic_lib(name)
    except pathfinder.DynamicLibNotFoundError as exc:
        return Row(name, miss_reason=str(exc))
    return Row(name, loaded.abs_path, loaded.found_via)


def _header_row(name: str) -> Row:
    located = pathfinder.locate_nvidia_header_directory(name)
    if located is None:
        return Row(name)
    return Row(name, located.abs_path, located.found_via)


def _binary_row(name: str) -> Row:
    return Row(name, pathfinder.find_nvidia_binary_utility(name))


def _static_lib_row(name: str) -> Row:
    try:
        located = pathfinder.locate_static_lib(name)
    except pathfinder.StaticLibNotFoundError as exc:
        return Row(name, miss_reason=str(exc))
    return Row(name, located.abs_path, located.found_via)


def _bitcode_lib_row(name: str) -> Row:
    try:
        located = pathfinder.locate_bitcode_lib(name)
    except pathfinder.BitcodeLibNotFoundError as exc:
        return Row(name, miss_reason=str(exc))
    return Row(name, located.abs_path, located.found_via)


def _row_or_error(name: str, row_for: Callable[[str], Row]) -> Row:
    # The report's job is to say what happened to every component, so one
    # failed lookup becomes a row that shows the error instead of ending the report.
    try:
        return row_for(name)
    except (RuntimeError, OSError) as exc:
        return Row(name, miss_reason=f"{type(exc).__name__}: {exc}", is_error=True)


def _section(title: str, names: Iterable[str], row_for: Callable[[str], Row]) -> Section:
    return Section(title, tuple(_row_or_error(name, row_for) for name in sorted(names)))


def collect_sections() -> tuple[Section, ...]:
    """Look for every supported component on this machine."""
    platform_now = current_platform()
    header_names = (name for name, desc in HEADER_DESCRIPTORS.items() if desc.on(platform_now).ships)
    return (
        _section("Dynamic libraries", ALL_AVAILABLE_LIBNAMES, _library_row),
        _section("Headers", header_names, _header_row),
        _section("Binary utilities", pathfinder.SUPPORTED_BINARY_UTILITIES, _binary_row),
        _section("Static libraries", pathfinder.SUPPORTED_STATIC_LIBS, _static_lib_row),
        _section("Bitcode libraries", pathfinder.SUPPORTED_BITCODE_LIBS, _bitcode_lib_row),
    )


def _printable(text: str) -> str:
    """Escape control and other non-printable characters, so that a path or
    an environment value cannot change how the terminal shows the report."""
    return "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in text)


def _format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    """Left-align *rows* in columns, indented by two spaces."""
    rows = [[_printable(cell) for cell in row] for row in rows]
    widths = [max(len(row[col]) for row in rows) for col in range(len(rows[0]))]
    return ["  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def _status(row: Row) -> str:
    if row.abs_path:
        return row.found_via or _FOUND
    return _ERROR if row.is_error else _NOT_FOUND


def _indented(text: str, prefix: str) -> list[str]:
    return [prefix + _printable(line) for line in text.split("\n") if line.strip()]


def format_report(sections: Sequence[Section], *, verbose: bool) -> str:
    """Render *sections* as the text that ``python -m cuda.pathfinder`` prints."""
    lines = [
        f"cuda.pathfinder {pathfinder.__version__}",
        f"Python {platform.python_version()} ({sys.platform}, {platform.machine()})",
        "",
        "Environment",
        *_format_table([(var, os.environ.get(var) or "(not set)") for var in _ENV_VARS]),
    ]
    found = total = errors = 0
    for section in sections:
        lines += ["", section.title]
        table = _format_table([(row.name, _status(row), row.abs_path or "") for row in section.rows])
        for row, line in zip(section.rows, table):
            lines.append(line)
            if (verbose or row.is_error) and row.miss_reason:
                lines += _indented(row.miss_reason, "      ")
        found += sum(1 for row in section.rows if row.abs_path)
        errors += sum(1 for row in section.rows if row.is_error)
        total += len(section.rows)
    summary = f"Found {found} of {total} components."
    if errors:
        summary += f" {errors} failed with an error."
    lines += ["", summary]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cuda.pathfinder",
        description="Report which CUDA components cuda.pathfinder finds on this machine, and where.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "for a component that was not found, also print why;"
            " this can list the files in the directories that were searched"
        ),
    )
    args = parser.parse_args(argv)
    sys.stdout.write(format_report(collect_sections(), verbose=args.verbose) + "\n")
    return 0
