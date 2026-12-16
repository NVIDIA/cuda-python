# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Render draft release notes in rolling docs and PR previews."""

import os
import re
from pathlib import Path

from docutils.statemachine import StringList
from sphinx.directives.other import TocTree

_DRAFT_PATH = re.compile(r"release/(?:unreleased|[0-9]+\.X\.Y|[0-9]+\.[0-9]+\.X)-notes\.rst")
_DRAFT_INTRO = (
    "Unreleased Developments\n"
    "=======================\n\n"
    "These changes are in development and may change before release.\n\n"
)


def _is_draft(path):
    return _DRAFT_PATH.fullmatch(Path(path).as_posix()) is not None


def _exclude_drafts_in_versioned_docs(app, config):
    if int(os.environ.get("BUILD_LATEST", 0)) or int(os.environ.get("BUILD_PREVIEW", 0)):
        return

    root = Path(app.srcdir)
    paths = (path.relative_to(root) for path in (root / "release").glob("*-notes.rst"))
    drafts = sorted(path.as_posix() for path in paths if _is_draft(path))
    config.exclude_patterns = [*config.exclude_patterns, *drafts]


def _add_draft_intro(app, docname, source):
    if _is_draft(app.env.doc2path(docname, base=False)):
        source[0] = _DRAFT_INTRO + source[0]


class DraftReleaseNotes(TocTree):
    """Link to discovered drafts before the index of released notes."""

    has_content = False

    def run(self):
        docnames = [
            docname
            for docname in sorted(self.env.found_docs)
            if docname.startswith("release/") and _is_draft(self.env.doc2path(docname, base=False))
        ]
        if not docnames:
            return []
        self.content = StringList(docnames)
        return super().run()


def setup(app):
    app.connect("config-inited", _exclude_drafts_in_versioned_docs)
    app.connect("source-read", _add_draft_intro)
    app.add_directive("draft-release-notes", DraftReleaseNotes)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
