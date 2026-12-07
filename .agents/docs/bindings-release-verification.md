<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Verify a CUDA bindings and CUDA Python release

Give the agent this runbook, the target tag, the approved source and workflow
refs, the release checklist, and the run links available so far. For a docs
check, name the component and the dry-run or full-release run and attempt.
The agent gathers verification evidence. The release owner decides when to
tag, publish, or accept a finding.
Follow the [bindings release guide](../../.github/RELEASE-bindings.md) for the
release procedure and the [tag lifecycle](version-lifecycle.md) for tag handling.

## Verify the source and release runs

1. Before tagging, resolve the approved candidate to a full SHA. Check the
   selected bindings root and Toolkit pin in `ci/versions.yml`, the scope
   against the previous release on that line, and the required versioned
   notes for both packages. Confirm that the candidate CI evidence covers the
   intended source and that the landed tree matches the tested candidate.
2. After tagging, resolve `vX.Y.Z` to its commit and confirm it matches the
   approved source. Find successful CI for that exact tag and check that it
   built and tested the intended Toolkit and wheel matrix. Separately record
   the release workflow ref and SHA. The dispatch supplies the workflow, and
   the tag supplies the source, release notes, and release CI artifacts.
3. For each release run, verify the component, mode, tag, attempt, and selected
   artifact CI run in Actions and its job logs. Check artifact preparation
   and the docs build. For `cuda-python`, also check the default and `[all]`
   dependency jobs across the configured matrix. Check the conditions in the
   selected workflow before interpreting skipped jobs.
4. Run the tagged `cuda-bindings` dry run and validate its docs preview before
   the approved full release. Verify the bindings deployment and that the
   matching bindings wheel is available on production PyPI. Then run the
   tagged `cuda-python` dry run, validate its preview, and proceed with its
   full release after approval.

## Validate a dry-run docs branch

1. Find the destination in the **Deploy docs** job of the requested run
   attempt. With `dry-run-docs-branch=gh-pages-dry-run`, it is
   `gh-pages-dry-run-<run-id>-<attempt>`. Confirm that the docs build and
   preview deploy succeeded and the upload jobs for GitHub Release, TestPyPI,
   and PyPI were skipped. A blank prefix means the run built a docs artifact
   without deploying a preview branch.
2. Resolve that branch to its commit and inspect the files at that SHA. If the
   deploy log reports a commit, confirm that it matches. The public Pages
   site serves production `gh-pages`. Read preview HTML from the branch or
   from the docs artifact of the same run attempt.

   | Component | Versioned directory in the preview branch |
   | --- | --- |
   | `cuda-bindings` | `docs/cuda-bindings/<version>/` |
   | `cuda-python` | `docs/<version>/` |

   For example, set `preview_branch` from the deploy log and `docs_path`
   to the versioned directory in the table, without a trailing slash.

   ```bash
   repo=NVIDIA/cuda-python
   preview_sha=$(gh api "repos/$repo/git/ref/heads/$preview_branch" --jq .object.sha)
   gh api -H "Accept: application/vnd.github.raw+json" \
       "repos/$repo/contents/$docs_path/release.html?ref=$preview_sha"
   ```

   File paths in the downloaded docs artifact are relative to `docs/`. For
   `index.html` or `objects.inv`, substitute that filename for `release.html`.
3. Inspect `index.html`, `release.html`, and `release/<version>-notes.html`
   in the versioned directory. Confirm the landing page belongs to the
   intended package and the release index actually links to its versioned
   note. Open the rendered note and check its heading and a substantive
   change against the tagged `.rst` source. For `.postN` rebuilds, use the
   [notes policy](../../.github/RELEASE-bindings.md#validate-and-publish-the-selected-line)
   and the actual docs directory selected by the workflow.
4. Follow representative links from the staged HTML. Resolve relative links
   against the page that contains them and check referenced anchors. For the
   bindings docs, spot-check an API reference or an `objects.inv` target.
   In the metapackage landing page, follow the `cuda.bindings` navigation
   entry and any inline link to the bindings docs. Expect the matching
   version, since `latest` can point to a different CUDA line. If a link
   goes to `latest`, compare it with the tagged configuration and the
   baseline before treating it as a new regression.
   For a target outside the current preview tree, use the matching bindings
   preview or its verified production deployment. A versioned URL can be
   unavailable on public Pages while its preview is under review.
5. Inspect the preview tree for unexpected files outside the versioned
   directory. A component-root `index.html` redirect can accompany the
   versioned pages. If present, compare it with the existing Pages redirect.
   Shared `latest` content, selectors, and root inventories belong to the
   main docs deployment. Review any unexpected change to those files before
   approving the full release.

## Verify the full release and public docs

- Check that the full run used the approved tag and workflow revision.
  Confirm that the docs deploy, GitHub asset upload, and TestPyPI and PyPI
  publication succeeded. Inspect any index smoke jobs supplied by the
  selected workflow. Confirm the published versions from the package indexes.
- Repeat the landing page, release index, notes, and key navigation checks on
  the **live versioned URLs**. Start with the versioned directory from the
  release deploy job. Follow redirects, inspect the final URL and page
  content, and check that they belong to the intended version. If the
  deployment succeeded but Pages still serves old content, record the
  check as pending and recheck once the site has caught up.
- Verify the shared bindings release index and the live `nv-versions.json`
  selectors at both component roots when their separate update from
  `main` deploys. The new version can be absent from the selectors during
  the component release. Follow both links once the entries appear.
- Before publishing the shared GitHub draft, verify the tag, release body,
  versioned links, wheels, source archive, and checksum. Verify the archive
  against its `.sha256sum` sidecar and compare wheel filenames and SHA-256
  digests with the release artifacts and indexes. After publication, check
  the public release. Track conda-forge and post-release QA in the
  [release checklist](../../.github/ISSUE_TEMPLATE/release_checklist.yml).

## Report the result

Give a go or hold recommendation for the requested phase. Record the tag and
source SHA, workflow SHA, artifact CI run, release run and attempt, and either
the preview branch and commit or the live URLs. For a finding, give the
affected page or job, the expected and observed result, and the evidence.
Use the tagged source or a known-good deployment to tell a new regression
from a pre-existing issue. Identify checks that are still pending and any
finding that needs a release-owner decision.
