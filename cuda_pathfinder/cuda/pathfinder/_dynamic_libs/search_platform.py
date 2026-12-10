# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Platform-specific rules for filesystem search steps.

The goal is to keep :mod:`search_steps` platform-agnostic: it should not branch
on the OS. Instead, it works on a :class:`SearchContext`
that this module resolves for the target platform.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePath
from typing import ClassVar, Literal, NoReturn

from cuda.pathfinder._dynamic_libs.lib_descriptor import LibDescriptor
from cuda.pathfinder._dynamic_libs.load_dl_common import DynamicLibNotFoundError
from cuda.pathfinder._utils.find_sub_dirs import find_sub_dirs_all_sitepackages
from cuda.pathfinder._utils.found_via import FOUND_VIA_SITE_PACKAGES
from cuda.pathfinder._utils.platform_aware import Platform
from cuda.pathfinder._utils.windows_arch import windows_pe_matches_arch


@dataclass(frozen=True, slots=True)
class FindResult:
    """A library file located on disk (not yet loaded)."""

    abs_path: str
    found_via: str
    #: Lets callers ask ``result.found`` of either result type.
    found: ClassVar[Literal[True]] = True


@dataclass(frozen=True, slots=True)
class NotFound:
    """Why a search missed: the text for the final not-found error."""

    error_messages: tuple[str, ...] = ()
    attachments: tuple[str, ...] = ()
    found: ClassVar[Literal[False]] = False

    def __add__(self, other: NotFound) -> NotFound:
        return NotFound(self.error_messages + other.error_messages, self.attachments + other.attachments)


@dataclass(frozen=True, slots=True)
class SearchContext:
    """One library's search inputs, resolved for one target platform.

    Build one with :func:`search_context`.
    """

    desc: LibDescriptor
    #: ``None`` on Linux; ``"x64"`` or ``"arm64"`` on Windows.
    windows_arch: str | None
    #: Whether the library ships for the target platform.
    is_available: bool
    #: File names of the library on the target platform, most preferred first.
    lib_filenames: tuple[str, ...]
    #: Wording that names the library in error messages.
    lib_searched_for: str
    site_packages_rel_dirs: tuple[str, ...]
    #: Path parts between ``$CONDA_PREFIX`` and the directory the anchors hang off.
    conda_anchor_parts: tuple[str, ...]
    anchor_rel_dirs: tuple[str, ...]
    install_root_env_vars: tuple[str, ...]
    install_root_env_rel_dirs: tuple[str, ...]
    #: Globs relative to the Windows Program Files directory.
    program_files_rel_globs: tuple[str, ...]
    #: Windows architecture that a candidate DLL must match; ``None`` means no check.
    pe_arch_to_check: str | None

    def conda_anchor_point(self, conda_prefix: str) -> str:
        return os.path.join(conda_prefix, *self.conda_anchor_parts)

    def program_files_root_globs(self) -> tuple[str, ...]:
        program_files = os.environ.get("PROGRAMW6432") or os.environ.get("PROGRAMFILES")
        if not program_files:
            return ()
        return tuple(os.path.join(program_files, rel_glob) for rel_glob in self.program_files_rel_globs)

    def raise_not_found(self, missed: NotFound) -> NoReturn:
        err = ", ".join(missed.error_messages)
        att = "\n".join(missed.attachments)
        raise DynamicLibNotFoundError(f'Failure finding "{self.lib_searched_for}": {err}\n{att}')


def search_context(desc: LibDescriptor, platform: Platform) -> SearchContext:
    """Resolve *desc* for *platform*."""
    rules = desc.on(platform)
    return SearchContext(
        desc=desc,
        windows_arch=platform.windows_arch,
        is_available=rules.is_available,
        lib_filenames=rules.filenames,
        lib_searched_for=platform.lib_searched_for_format.format(
            name=desc.name, filenames=" or ".join(rules.filenames)
        ),
        site_packages_rel_dirs=rules.site_packages_rel_dirs,
        conda_anchor_parts=platform.conda_root_parts,
        anchor_rel_dirs=rules.anchor_rel_dirs,
        install_root_env_vars=rules.install_root_env_vars,
        install_root_env_rel_dirs=rules.install_root_env_rel_dirs,
        program_files_rel_globs=rules.program_files_rel_globs,
        pe_arch_to_check=platform.windows_arch if rules.check_binary_arch else None,
    )


def _listdir_attachment(dirpath: str) -> tuple[str, ...]:
    # The listing only illustrates a miss. A directory that cannot be listed is
    # reported in the not-found message so the search can move on to the next location.
    try:
        nodes = sorted(os.listdir(dirpath))
    except OSError as exc:
        return (f'  listdir("{dirpath}"):', f"    LISTDIR FAILED: {type(exc).__name__}: {exc}")
    return (f'  listdir("{dirpath}"):', *(f"    {node}" for node in nodes))


def _no_such_file_in_sub_dirs(sub_dirs: Sequence[str], file_description: str) -> NotFound:
    attachments: tuple[str, ...] = ()
    for sub_dir in find_sub_dirs_all_sitepackages(sub_dirs):
        attachments += _listdir_attachment(sub_dir)
    return NotFound((f"No such file: {file_description}",), attachments)


def _find_lib_file(ctx: SearchContext, dirpath: str) -> str | None:
    """Return the first library file under *dirpath* that the target platform accepts."""
    for filename in ctx.lib_filenames:
        path = os.path.join(dirpath, filename)
        if os.path.isfile(path) and (
            ctx.pe_arch_to_check is None or windows_pe_matches_arch(path, ctx.pe_arch_to_check)
        ):
            return path
    return None


def find_lib_in_site_packages(ctx: SearchContext) -> FindResult | NotFound:
    sub_dirs_searched: list[tuple[str, ...]] = []
    for rel_dir in ctx.site_packages_rel_dirs:
        sub_dir = PurePath(rel_dir).parts
        for abs_dir in find_sub_dirs_all_sitepackages(sub_dir):
            lib_path = _find_lib_file(ctx, abs_dir)
            if lib_path is not None:
                return FindResult(lib_path, FOUND_VIA_SITE_PACKAGES)
        sub_dirs_searched.append(sub_dir)
    missed = NotFound()
    for sub_dir in sub_dirs_searched:
        missed += _no_such_file_in_sub_dirs(sub_dir, ctx.lib_searched_for)
    return missed


def find_lib_in_dir(ctx: SearchContext, lib_dir: str, found_via: str) -> FindResult | NotFound:
    lib_path = _find_lib_file(ctx, lib_dir)
    if lib_path is not None:
        return FindResult(lib_path, found_via)
    if ctx.pe_arch_to_check is None:
        error_message = f"No such file: {ctx.lib_searched_for}"
    else:
        error_message = f"No {ctx.pe_arch_to_check}-compatible PE file: {ctx.lib_searched_for}"
    if not os.path.isdir(lib_dir):
        attachments: tuple[str, ...] = (f'  listdir("{lib_dir}"):', "    DIRECTORY DOES NOT EXIST")
    else:
        attachments = _listdir_attachment(lib_dir)
    return NotFound((error_message,), attachments)
