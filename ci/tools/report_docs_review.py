# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay advisory review findings against a staged documentation tree."""

import argparse
import json
import sys
from html import escape
from pathlib import Path, PurePosixPath


def verify_findings(report, docs_root):
    root = docs_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("the staged docs root must be a directory")
    if not isinstance(report, list) or len(report) > 12:
        raise ValueError("the report must be a JSON list of at most 12 findings")

    for number, finding in enumerate(report, start=1):
        if not isinstance(finding, dict):
            raise ValueError(f"finding {number} must be an object")
        severity = finding.get("severity")
        if severity not in ("major", "routine"):
            raise ValueError(f"finding {number} must have major or routine severity")

        for field, limit in (("page", 300), ("message", 400), ("evidence", 600)):
            value = finding.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ValueError(f"finding {number} needs a nonempty {field} of at most {limit} characters")

        page = PurePosixPath(finding["page"])
        if page.is_absolute() or page.suffix != ".html":
            raise ValueError(f"finding {number} must cite a relative HTML page")
        rendered_page = root.joinpath(*page.parts).resolve()
        if not rendered_page.is_relative_to(root) or not rendered_page.is_file():
            raise ValueError(f"finding {number} must cite an existing staged HTML page")
        if finding["evidence"] not in rendered_page.read_text(encoding="utf-8"):
            raise ValueError(f"finding {number} evidence does not occur in the staged HTML")
    return report


def render_summary(findings, pr_number):
    lines = ["", "### Rendered docs review pilot", "", "Replayed supplied findings against staged HTML.", ""]
    for finding in findings:
        severity = finding["severity"].capitalize()
        page = escape(" ".join(finding["page"].splitlines()))
        message = escape(" ".join(finding["message"].splitlines()))
        evidence = escape(finding["evidence"])
        lines.extend(
            [f"**{severity}**", "", f"<p><code>{page}</code></p>", f"<p>{message}</p>", f"<pre>{evidence}</pre>", ""]
        )
    if not findings:
        lines.extend(["The supplied report contained no findings.", ""])

    has_major_finding = any(finding["severity"] == "major" for finding in findings)
    if has_major_finding and pr_number > 0:
        lines.append(f"Would notify the author of PR #{pr_number} about the major findings above.")
    elif has_major_finding:
        lines.append("This build has no PR author to notify.")
    else:
        lines.append("No author notification would be sent.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs_root", type=Path, help="Path to the staged docs tree")
    parser.add_argument("--pr-number", type=int, default=0, help="PR number for the notification preview")
    args = parser.parse_args()

    try:
        findings = verify_findings(json.load(sys.stdin), args.docs_root)
    except (ValueError, OSError) as exc:
        print("\n### Rendered docs review pilot\n\nReview report rejected. See the step log for details.")
        print(f"Invalid docs review report: {exc!r}", file=sys.stderr)
        return 1

    print(render_summary(findings, args.pr_number))
    return 0


if __name__ == "__main__":
    sys.exit(main())
