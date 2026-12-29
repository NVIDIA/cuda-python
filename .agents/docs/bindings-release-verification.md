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
   intended source. After landing, compare its tree with the tested candidate
   using `git diff --exit-code "$tested_candidate" "$landed_source"`. If the
   trees differ, verify CI for the landed tree before approving the tag.
2. After tagging, resolve `vX.Y.Z` to its commit and confirm it matches the
   approved source. Find successful CI for that exact tag and check that it
   built and tested the intended Toolkit and wheel matrix. Separately record
   the release workflow ref and SHA. The dispatch supplies the workflow, and
   the tag supplies the source, release notes, and release CI artifacts.
3. For each release run, verify the component, mode, tag, attempt, and selected
   artifact CI run in Actions and its job logs. Check that **Prepare and
   validate release artifacts** selected the intended wheel set and staged
   the source archive and checksum. For `cuda-python`, check the default and
   `[all]` dependency jobs for all supported Python versions from the tag's
   registry on the configured OS matrix. Confirm the resolved versions in
   the logs and that `pip check` passed.
4. For each tagged dry run, check the docs build and **Check rendered release
   notes** step. In the metapackage run's Summary, review the **GitHub release
   body preview** for both packages' release notes, versioned docs, package
   index links, and install commands. Apply the release notes exemption for
   `.postN` releases as described in the release guide. Save the preview for
   comparison with the draft.

## Validate a dry-run docs branch

1. Find the preview branch and full source SHA under **Deploy docs** in the
   run summary for the requested attempt. Compare the SHA with the approved
   source and check the date, tag, component, run ID, and attempt against the
   [preview branch format](../../.github/RELEASE-bindings.md#release-docs-previews).
   Confirm that the docs build and preview deploy succeeded. Verify that the
   GitHub asset upload, both index uploads and smoke checks, and the shared
   draft update were skipped. If **Create a dry-run branch with the rendered
   docs** was unchecked, inspect the docs artifact or dispatch a new dry run
   with the checkbox enabled.
2. Resolve that branch to its commit and inspect the files at that SHA. If the
   deploy log reports a commit, confirm that it matches. The public Pages
   site serves production `gh-pages`. Read preview HTML from the branch or
   from the docs artifact of the same run attempt.

   | Component | Versioned directory in the preview branch |
   | --- | --- |
   | `cuda-bindings` | `docs/cuda-bindings/<version>/` |
   | `cuda-python` | `docs/<version>/` |

   For example, set `preview_branch` from the run summary and `docs_path`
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

When the previews are no longer needed, follow the
[cleanup procedure](../../.github/RELEASE-bindings.md#clean-up-release-docs-previews)
in the bindings release guide.

## Verify the full release and public docs

- Check that the full run used the approved tag and workflow revision.
  In the current workflow, require **Check full release completion** to
  succeed for each component.
  Verify **Deploy docs**, **Upload GitHub release artifacts**, both index
  publication jobs, and the **TestPyPI Smoke Check** and **PyPI Smoke Check**.
  For `cuda-python`, also verify **Populate the CUDA Python GitHub release
  draft**. For a compatible historical workflow, check that revision's
  required jobs. Investigate an unexpected skip even if the run is green.
- Compare the prepared wheel filenames and SHA-256 digests with the
  exact-version entries in TestPyPI, PyPI, and the shared draft. The smoke
  jobs verify installation of a compatible wheel. The digest comparison
  verifies the full wheel set. Before rehearsing the metapackage, confirm the
  bindings release passed these checks and its versioned docs are live.
- Repeat the landing page, release index, notes, and key navigation checks on
  the **live versioned URLs**. Start with the versioned directory from the
  release deploy job. Follow redirects, inspect the final URL and page
  content, and check that they belong to the intended version. If the
  deployment succeeded but Pages still serves old content, record the
  check as pending and recheck once the site has caught up.
- Before publishing the shared GitHub draft, compare its body with the
  approved preview and review any intentional edits. The workflow populates
  the body when both title and body match its placeholder. Verify the draft
  tag, both wheel sets, and the SHA-256 of the downloaded source archive
  against its `.sha256sum` sidecar. Then verify the public GitHub Release
  after the release owner publishes it.
- After the shared documentation update from `main` deploys, check the
  release indexes affected by the notes update and both live
  `nv-versions.json` selectors. Follow both entries to the verified versioned
  docs. Track conda-forge and post-release QA in the
  [release checklist](../../.github/ISSUE_TEMPLATE/release_checklist.yml).

## Recover a partial release

1. Find the first failed or unexpectedly skipped job and inspect which
   side effects completed. Check the GitHub draft and assets, versioned
   Pages, and the exact component version on TestPyPI and PyPI. Compare
   any published wheel filenames and SHA-256 digests with the prepared
   artifact. Record the state before choosing a retry. If production already
   has the complete matching wheel set, coordinate completion of the
   outstanding steps with the release owner.
2. For a transient job failure, use **Re-run failed jobs** on the same run
   if the workflow and inputs are still correct, required artifacts are
   available, and the failed jobs can be replayed safely. For example,
   verify that a failed production publication left no wheels for that
   version before retrying its upload. Keep the normal publication checks
   and attestations enabled. Review the new attempt and any successful jobs
   carried forward. If only the docs deploy failed, **Re-run all jobs**
   recreates its build payload. Assess publication side effects before
   replaying a full release.
3. For corrected workflow code or changed inputs, dispatch a new run. Use
   the same immutable tag and pass the verified tag CI ID as `run-id` to
   select the same artifacts. If the complete wheel set is already on
   TestPyPI, `reuse-testpypi=true` allows reusing it after the workflow checks
   the filename and SHA-256 match. If production has partially published
   files or any digest differs, hold and coordinate recovery with the
   release owner. Verify the required jobs and actual outputs again before
   proceeding.

## Report the result

Give a go or hold recommendation for the requested phase. Record the tag and
source SHA, workflow SHA, artifact CI run, release run and attempt, and either
the preview branch and commit or the live URLs. For a finding, give the
affected page or job, the expected and observed result, and the evidence.
Use the tagged source or a known-good deployment to tell a new regression
from a pre-existing issue. Identify checks that are still pending and any
finding that needs a release-owner decision.
