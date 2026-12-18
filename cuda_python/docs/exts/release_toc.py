# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Label draft release notes and sort release indexes."""

import os
import re
from pathlib import Path

from packaging.version import InvalidVersion, Version
from sphinx.directives.other import TocTree

_DRAFT_PATH = re.compile(r"release/(?:unreleased|(?P<series>[0-9]+\.(?:X\.Y|[0-9]+\.X)))-notes\.rst")
_DRAFT_INTRO = "These changes are in development and may change before release."


def _match_draft(path):
    return _DRAFT_PATH.fullmatch(Path(path).as_posix())


def _exclude_drafts_in_versioned_docs(app, config):
    if int(os.environ.get("BUILD_LATEST", 0)) or int(os.environ.get("BUILD_PREVIEW", 0)):
        return

    root = Path(app.srcdir)
    paths = (path.relative_to(root) for path in (root / "release").glob("*-notes.rst"))
    drafts = sorted(path.as_posix() for path in paths if _match_draft(path))
    config.exclude_patterns = [*config.exclude_patterns, *drafts]


def _add_draft_intro(app, docname, source):
    if draft := _match_draft(app.env.doc2path(docname, base=False)):
        series = draft["series"]
        heading = f"Unreleased {series}" if series else "Unreleased Developments"
        source[0] = f"{heading}\n{'=' * len(heading)}\n\n{_DRAFT_INTRO}\n\n{source[0]}"


def _version_sort_key(version_text):
    normalized = version_text.replace(".x", ".999999")
    try:
        return (1, Version(normalized))
    except InvalidVersion:
        return (0, version_text)


def _is_internal_version(version_text):
    try:
        version = Version(version_text)
    except InvalidVersion:
        return False
    return version.is_devrelease or (version.pre is not None and version.pre[0] == "a")


class TocTreeSorted(TocTree):
    """List drafts first and sort published entries by version."""

    def parse_content(self, toctree):
        super().parse_content(toctree)

        if not toctree["glob"]:
            return

        drafts = []
        releases = []
        for _, docname in toctree["entries"]:
            if docname.startswith("release/") and _match_draft(self.env.doc2path(docname, base=False)):
                drafts.append((None, docname))
                continue
            version = Path(docname).name.removesuffix("-notes")
            # Keep public beta and RC notes. Hide internal alpha and development notes.
            if not _is_internal_version(version):
                releases.append((version, docname))

        releases.sort(key=lambda entry: _version_sort_key(entry[0]), reverse=True)
        toctree["entries"] = drafts + releases
        if drafts:
            # Preserve the draft as the next page from the release index.
            draft_docnames = {docname for _, docname in drafts}
            toctree["includefiles"].sort(key=lambda docname: docname not in draft_docnames)


def setup(app):
    app.connect("config-inited", _exclude_drafts_in_versioned_docs)
    app.connect("source-read", _add_draft_intro)
    app.add_directive("toctree", TocTreeSorted, override=True)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
