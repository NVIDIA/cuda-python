# Continuous Integration

## Checkout History

Use the default shallow checkout for jobs that only read files or test prebuilt
wheels. Source builds need complete commit ancestry and release tags so
`setuptools-scm` can derive each package's version.

For those jobs, use `fetch-depth: 0` with `filter: blob:none`. The checkout
action fetches complete ancestry for all branches and tags, while the blob
filter skips historical file contents. This avoids downloading the large
historical `gh-pages` contents discussed in issue #2197. Git retrieves file
contents as needed when checking out the requested commit.

CI change detection uses this full-history checkout for PR mirrors, so the
actual PR base branch is available when computing its merge base. Non-PR runs
need only a shallow checkout. PR-preview cleanup checks out its script
shallowly and fetches `gh-pages` separately when needed. Pathfinder release
preparation fetches its exact tag without requesting every other tag.

Git documents blob filtering in its
[clone reference](https://git-scm.com/docs/git-clone#Documentation/git-clone.txt---filterltfilter-specgt).
The pinned checkout action's
[`README`](https://github.com/actions/checkout/blob/3d3c42e5aac5ba805825da76410c181273ba90b1/README.md#fetch-all-history-for-all-tags-and-branches)
documents `fetch-depth: 0` for fetching all history, branches, and tags.

## CCCL Submodule Checkout

Jobs that build `cuda.core` fetch its pinned CCCL headers in a separate step:
set `submodules: false` on `actions/checkout`, then run:

```bash
git submodule sync --recursive
git submodule update --init --force --depth=1 --filter=blob:none --recursive
```

The checkout action's `filter` input applies only to the root repository, so
letting it fetch submodules downloads CCCL's unfiltered history. The separate
step limits submodule history to one commit and skips historical blobs, while
checking out the exact revision pinned by the root repository. Syncing URLs
and forcing checkout preserve the action's behavior on reused workspaces.
Keep `fetch-depth: 0` and `filter: blob:none` on the root checkout: package
versioning still needs its complete ancestry and release tags. See
[issue #3351](https://github.com/NVIDIA/cuda-python/issues/3351).

## Documentation Link Checks

Two pre-commit hooks check links with one pinned native wheel (`lychee-bin`,
see `.pre-commit-config.yaml`) through the wrapper `ci/tools/run_lychee.py`:
`lychee` checks authored Markdown and reST (fragments unchecked), and the
manual-stage `lychee-rendered` checks the generated HTML in `artifacts/docs`,
including fragments. Developers run the same hooks locally. Public repository
`main` links are checked against the proposed checkout, as described under
[Repository Links](#repository-links).

CI runs a hook through `ci/tools/run_lychee_precommit.py <authored|rendered>`,
wrapped with the shared cache and report handling in
`.github/actions/lychee-links`. The driver runs the real hook and merges the
native JSON report of every invocation (pre-commit may split long file lists).
It makes up to three attempts with 60/120-second cooldowns, but only while all
remaining failures are transient HTTP trouble: timeouts, 408, 429, or 5xx.
Missing, malformed, or inconsistent reports, and scans that check no links,
fail explicitly. Per-attempt reports and a summary are kept for seven days.

| Where | What runs | Final result |
| --- | --- | --- |
| Linux/Windows pre-commit | Offline hook smoke check, then authored link warm-up from the shared cache, then the full suite once | The strict pre-commit result, including unresolved HTTP 429s |
| Full-CI documentation build | Rendered link check of the HTML it just built | Unresolved links fail, except that up to ten distinct URLs may remain at HTTP 429 as a warning |
| Nightly (`lychee.yml`) | Afresh authored and rendered checks | Unresolved links are warnings; setup, execution, and report errors fail |

The warm-up only fills the cache so the full suite, whose formatter changes must
stay failures, mostly reuses successful checks. With the maintainer override,
the driver's report-based result becomes the final link gate, and the full
suite skips its duplicate Lychee invocation. Every other hook still runs once.

### Maintainer Override For HTTP 429

When rate limiting persists, maintainers can apply `ci: lychee-non-blocking`
to the PR and rerun the affected Linux/Windows pre-commit jobs or rendered
documentation job. Applying or removing the label does not itself start a
new workflow run. The shared link-check action queries the PR's current labels,
so a rerun sees the current decision rather than the original event's snapshot.
The lookup makes up to three attempts, waiting 5 and 10 seconds between them.
If every attempt fails or returns an invalid response, the action warns and
keeps the caller's default policy without enabling the override: authored
checks remain strict in the full pre-commit suite, and rendered checks keep
their allowance for at most ten distinct HTTP 429 URLs. Rerun the affected job
to retry the lookup and apply the label; other pre-commit hooks still run.

The label selects the driver's `allow-429` policy for both authored and
rendered checks. Lychee still runs and retries normally; only a final report
whose remaining failures are all HTTP 429 responses from external HTTP(S)
URLs can pass with a warning. This explicit override has no URL-count limit.
The warning and retained reports identify the URLs that remain unverified.
Successful checks retain their usual cache behavior; failures are never cached.

Any other failure still blocks, including a mixture of HTTP 429s and other
errors, broken local files or fragments, timeouts, and HTTP 403, 404, or 5xx
responses. Hook setup, invalid or missing reports, and the offline smoke
checks remain blocking. Other exceptional failures require
the normal admin-merge decision.

The label applies only to PR checks. Local pre-commit runs, default-branch
checks, and nightly cache production keep their existing policies. Without
the label, authored checks remain strict and rendered checks retain their
existing allowance for at most ten distinct HTTP 429 URLs.

### Shared URL Caches

Nightly and manual refreshes skip restoring, check afresh, and publish
successful results; ordinary checks restore the newest baseline and never
publish. Failed URLs and filesystem targets are never cached. Successes keep
their original timestamps and expire after three days, so a missed nightly
refresh does not break reuse, but a link that breaks after a nightly success
can stay unnoticed for up to 72 hours.

The action keys each baseline by checker kind and a hash of
`.pre-commit-config.yaml` (hook options and wheel pin), `lychee.toml`, and
`ci/tools/run_lychee.py`, `run_lychee_precommit.py`, `retry_lychee.py`, and
`checkout_source_links.py`, so editing any of them starts a cold cache.
Authored and rendered caches stay apart because only rendered checks validate
fragments and Lychee's cache does not record which validation ran. URL results
are shared across operating systems; pre-commit's installed environments keep
their OS- and Python-specific caches.

#### Refreshing Shared Caches

To rebuild both shared caches manually, open
[CI: Lychee checks and caches](https://github.com/NVIDIA/cuda-python/actions/workflows/lychee.yml)
(`.github/workflows/lychee.yml`), select the default branch, and enable
`refresh-cache` before choosing **Run workflow**. This runs the cache refresh
without the rest of nightly CI.

Checks that restore no matching baseline add a notice and a job-summary hint.
They still check links, with potentially more runtime and network traffic.
Checker changes in a PR intentionally start with a cold cache; refreshing the
default branch cannot seed a cache for settings that exist only in that PR.
Refreshing rebuilds cached successes; broken links and upstream rate limits
still need their usual investigation.

### Repository Links

Documentation can link to a path added or moved in the same PR using its
intended public URL, for example
`https://github.com/NVIDIA/cuda-python/tree/main/new-directory`. Lychee
validates the proposed target before it exists on public `main`. Only the
validation target changes; source files and built documentation retain their URLs.

`ci/tools/checkout_source_links.py` matches the complete public repository
prefix followed by `blob/main/` or `tree/main/`:

- Authored Markdown and reST map to file URIs in the working tree, including
  uncommitted and unpushed paths. Missing files and directories fail even after
  an earlier success. These checks need no repository metadata and retain the
  existing policy of omitting fragments.
- Rendered HTML from the public repository maps source links to GitHub's file
  or directory view at the actual checked-out commit, retaining fragment checks.
  That commit must be available on GitHub.
- Rendered HTML from other repositories maps the same public source links to
  local files and directories. Only those source links omit fragments, since
  local files do not reproduce every GitHub source-view anchor. Generated
  documentation pages and their anchors still receive full validation.

Tags, explicit commits, other branches, unrelated repositories, and URLs embedded
inside other URLs retain their original targets. For rendered checks and checking
builds, CI supplies the checkout identity through `GITHUB_REPOSITORY`. Local runs
use `git config lychee.repository`, or otherwise the `upstream` remote followed by
`origin`. A checkout whose remotes only name a fork can select public-repository
validation explicitly:

```bash
git config lychee.repository NVIDIA/cuda-python
```

For rendered checks of an unpublished local commit, select your fork's identity
to validate source links against local files:

```bash
git config lychee.repository YOUR_GITHUB_USER/cuda-python
```

Use your actual fork's owner and repository. Set this before both the checking
documentation build and the rendered hook; rebuild existing checking output if
its example links contain an unpublished SHA. Clear any explicit
`CUDA_PYTHON_DOCS_GITHUB_REF` override to use this selection. Only GitHub
source-view fragments are omitted; generated HTML anchors remain checked.
CI uses `GITHUB_REPOSITORY` and retains its normal validation policy.

The checking build uses the public checkout's actual commit for generated
example links. In other repositories it uses `main`, allowing those public URLs
to receive the same local target checks without inserting another repository's
commit into public links. An explicit `CUDA_PYTHON_DOCS_GITHUB_REF` override is
retained; release builds continue to use their release tags.

These rules validate the proposed source tree. Before adopting them on a
maintenance branch, choose an explicit policy for links that intentionally point
to a different tree from the maintenance checkout.

## Dependency Updates

Mend Renovate supplements Dependabot. Dependabot continues to update GitHub
Actions and pre-commit hook revisions through
`.github/dependabot.yml`. Renovate updates Python build, test, and third-party
dependencies in `pyproject.toml` through `.github/renovate.json5`, with at most
three open PRs. It filters updates in every PEP 621 manifest against the concrete
Python 3.11 baseline. Using a concrete version avoids strict PEP 440 filtering
rejecting compatible releases when a manifest declares `requires-python >=3.11`.
Local CUDA Python package dependencies, CUDA-major selectors, supported Python
versions, and the NVSHMEM compatibility caps remain under manual control.
Renovate does not update vendored dependencies or Pixi files.

For samples, Renovate raises existing lower bounds for `mpi4py`, `numpy`, and
`tensorflow` in both `requirements.txt` files and PEP 723 inline script metadata.
Requirements and inline metadata updates for a sample dependency are grouped
together, with major upgrades kept separate.
Updates are filtered for Python 3.11 compatibility. Unversioned requirements
stay unversioned; other sample dependency floors are maintained manually.
The `pillow`, `pyglet`, and `torch` sample minimums are explicitly excluded from
automated updates to preserve coverage with CI's pinned dependencies and locked
Pixi environments. Changes to those minimums must be coordinated with the
corresponding CI pins and Pixi lockfiles. PyTorch minimum changes must also
account for the older PyTorch/CUDA combinations in nightly CI and the documented
Windows wheel index.

After merging the configuration into the default branch, an administrator must
grant the Mend Renovate GitHub App access to the repository. The hosted app
discovers `.github/renovate.json5` automatically; it does not support global
configuration files. No repository workflow or credentials are needed. See the
[Mend hosted app documentation](https://docs.mend.io/wsk/renovate-github-app).

When reviewing an update, keep shared declarations in sync across package
manifests, including `cuda_bindings_12/` and `cuda_bindings_13/`. Review and
validate the matching Pixi manifests and lockfiles manually while automated
Pixi maintenance is paused. Neither Renovate nor Dependabot refreshes Pixi
lockfiles during the pause described below.

Validate the repository configuration from the repository root using a Node.js
version supported by the Renovate release:

```bash
npx --yes --package renovate -- renovate-config-validator --strict
```

## Temporary Pixi Lockfile Maintenance Pause

Pixi lockfile freshness enforcement and automated refreshes are temporarily
suspended because of [Pixi #7215](https://github.com/prefix-dev/pixi/issues/7215)
and [#7000](https://github.com/prefix-dev/pixi/issues/7000). Repeated lockfile
operations can change the committed solution without converging, so a general
refresh is not a reliable repair.

The `CI: pixi lockfile freshness check` workflow still runs on every PR with its
existing `pixi lock --check (all workspaces)` check name. It succeeds with a
warning annotation and job summary explicitly reporting the suspension;
success does not mean freshness passed. The refresh workflow has no schedule.
Manual dispatch emits the same notice without solving dependencies, rewriting
lockfiles, pushing a branch, or creating a PR.

Manifest/lock consistency is not automatically enforced during this pause.
Necessary dependency changes require manual review and validation of the
affected manifests and lockfiles. Real source builds and tests continue using
`PIXI_FROZEN=true`, including nested `pixi run` calls, to build the checkout's
source packages against the committed dependency solution. The pinned Pixi
version was raised to v0.82.1 and the affected certificate-related packages
(`certifi`, `pip`, `uv`, `ca-certificates`) were updated individually in the
committed lockfiles to address the eMudhra/emSign CA incident; no general
lockfile refresh was performed.

Re-enable maintenance only after a released Pixi passes both upstream issue
reproducers and repeated byte-stable update/lock/check cycles across every
workspace reported by `python ci/tools/list_pixi_workspaces.py`, including both
bindings roots. Verify `pixi update --no-install` and `pixi lock`, followed by
repeated `pixi lock --check` commands, converge to unchanged lockfile bytes.
Then restore strict freshness checks, scheduled refreshes, and `PIXI_LOCKED=true`
in source-build CI.

## Repository Customizations

The workflows in this repository use the `CI_CUSTOMIZATIONS_*` namespace for
GitHub Actions configuration variables that opt an alternative synchronized
repository into repository-specific CI behavior. This keeps the workflow logic
shared without hard-coding the names of private repositories into the public
source tree.

These variables are non-secret strings configured under
**Settings > Secrets and variables > Actions > Variables**.
An unset variable, or any value other than the literal string `true`, leaves
the customization disabled. Do not store credentials or other secret values in
these variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `CI_CUSTOMIZATIONS_SECURITY_SUITE_ENABLED` | Disabled | Enables the NVIDIA Security Suite after its runner, Actions variables, and OIDC/Vault authorization have been provisioned for the repository. |

The canonical `NVIDIA/cuda-python` repository does not need this variable
because its standard workflow behavior is enabled directly. Before enabling a
customization elsewhere, document the repository-specific prerequisites and
verification procedure in that repository's own documentation.

## CUDA Bindings Package-Root Registry

`ci/versions.yml` is the authoritative public registry for CUDA bindings
package roots. Each mapping key is a repository-relative package root; its
record declares an exact toolkit build/test pin and a `release_status` of
`current` or `maintenance`. Release routing uses the tag's CUDA major/minor
and the toolkit pin to select a root. Bindings and metapackage builds use
setuptools-scm's default tag parser. Each root's `git_describe_command`
selects its CUDA ABI major for source builds (`v12.*` or `v13.*`),
independently of the toolkit minor used to build it.

Release workflows on `main` require `schema_version: 2` in the tagged source
too. For older layouts, use an appropriate historical workflow ref and its
own inputs; see [older release layouts](../.github/RELEASE-bindings.md#older-release-layouts).

The repository-private `cuda-python-ci-tools` package provides the shared
configuration readers and their dependencies. Workflows use these helpers
from their control revision when inspecting another source revision. Install
the package locally from the repository root:

```console
python -m pip install -e ./ci
```

Use `ci.tools.bindings_config` instead of reading the YAML directly. It emits
JSON containing each package directory, toolkit version, and release role,
plus the derived toolkit major/minor (`ctk_target`), CUDA major (`cuda_major`),
and wheel variant (`cuda_variant`, such as `cu12`). Workflows share this
normalized configuration:

```console
python -m ci.tools.bindings_config
python -m ci.tools.bindings_config --package-roots
python -m ci.tools.bindings_config --release-status current
```

Install the test extra to run the CI-tool tests:

```console
python -m pip install -e './ci[test]'
python -m pytest ci/tools/tests
```

The public wheel builder requires one `current` package root and one
`maintenance` package root with different CUDA ABI majors.
`cuda_bindings_12` names a stable CUDA-major source directory, while `current`
and `maintenance` describe release roles that can change at the next major.

The standalone `cuda-python` source distribution carries its selectors in
`cuda_python/pyproject.toml`, without depending on repository CI tooling. The
pre-commit metadata check keeps those selectors, bindings packaging, and Core
toolkit floors aligned with the registry:

```console
python -m ci.tools.bindings_config --check-package-metadata
```

### SCM Milestones

Source builds need the matching tag and the history connecting it to the
checkout; fetching tags alone does not repair shallow ancestry.
No version override or local preview-tag preparation is needed.
Follow the
[Git-derived version lifecycle](../.agents/docs/version-lifecycle.md).

## Draft Release Notes

Write the draft body in `docs/source/release/unreleased-notes.rst`. If the
intended major or the major and minor series are known and public, use
`13.X.Y-notes.rst` or `13.5.X-notes.rst`, respectively. The numbers are
examples and the uppercase `X` and `Y` are literal placeholders. The
`check-staged-release-notes` hook rejects lowercase placeholders in these
filenames across all five documentation roots.

In `latest` docs and PR previews, Sphinx adds a heading and introduction to
each draft. The generic draft is titled **Unreleased Developments**, and
series drafts use headings such as **Unreleased 13.X.Y** or
**Unreleased 13.5.X**. From the package's `docs/` directory, run
`./build_docs.sh latest-only` to preview locally. To prepare the notes for
release, rename the draft to the exact release filename and add a versioned
title. Versioned docs build the finalized notes.

## Paired Release Notes

The `check-staged-release-notes` pre-commit hook runs
`ci/tools/check_staged_release_notes.py` and requires paired notes starting at:

- CUDA 12: **12.9.11** and later.
- CUDA 13: **13.5.1** and later.
- CUDA major **14 and later**: every release.

For these releases, every tracked numeric
`cuda_bindings_*/docs/source/release/X.Y.Z-notes.rst` must have a matching
`cuda_python/docs/source/release/X.Y.Z-notes.rst`. It checks Git's
index, so new notes must be staged. Conversely, each numeric `cuda_python`
release note requires a matching note in `cuda_bindings_<major>`,
where `<major>` comes from the release version. For example, `12.9.11` requires
`cuda_bindings_12/docs/source/release/12.9.11-notes.rst`; a note in another
bindings root does not satisfy this check. The files do not need identical contents.
Draft and prerelease filenames are excluded.

Earlier releases are ignored in both directions; there is no historical
exception list. The hook runs on every commit, including counterpart deletions,
and during `pre-commit run --all-files`.
The tagged-source checks in the release workflow remain the final validation
before publication.

The hook uses only the standard library and checks note pairing independently
of documentation version selectors. Update selectors on `main` only after
the component is published and its versioned documentation is deployed.
Both bindings majors use
`cuda_bindings_13/docs/nv-versions.json`; the metapackage, Core, and Pathfinder
use their own package's `docs/nv-versions.json`. Deployments from `main` own
these shared selectors; release deployments leave them unchanged. A missing
selector entry can be corrected on `main` without changing the release tag.

Tag-push CI runs the `--tag-ci` mode of
`ci/tools/check_tagged_release_notes.py` at the start of its `should-skip` job,
before Python setup or builds. This mode uses only the standard library and
checks one exact release-note filename. Bare `v` tags select the matching
bindings major; `cuda-core-v` and `cuda-pathfinder-v` tags select their own
component. Public beta, release-candidate, and final tags require their full
version in the filename. Internal alpha and development tags skip this check.
Post releases require a new note only for Pathfinder. This early check tests
file existence; pairing belongs to the separate staged check.

The same module provides the publication preflight used by the release
workflow. Publication mode checks the requested component in the tagged
source, retains the existing nonempty-note and post-release policies, and
exports the version for downstream release jobs.

## Nightly Artifact Sources

`ci-nightly.yml` downloads wheels from the latest successful main CI run and
reads the bindings registry and test matrix from that run's source commit.
The source must use the bindings registry in `ci/versions.yml` and supply
toolkit-qualified artifacts for both bindings directories. Pre-migration
snapshots are unsupported.

Custom-driver rows require `DRIVER_SHA256` in the selected source matrix.

An explicit `run-id` selects both the wheel artifacts and their source
revision with the same requirements; those artifacts must still be available.

## Nightly ThreadSanitizer Job

`ci-nightly.yml` also runs `test-tsan-linux.yml`, an advisory
[ThreadSanitizer](https://clang.llvm.org/docs/ThreadSanitizer.html) run of the
`cuda_core` tests on free-threaded Python 3.14t. Unlike the other nightly jobs
it does not use the main CI wheels: TSAN needs an instrumented interpreter and
instrumented extensions, so it builds both from the nightly's own checkout
(`ci/tools/tsan-build-python`, `ci/tools/tsan-build-wheels`) on a CPU runner,
then runs `ci/tools/tsan-run-tests` on a GPU runner.

- The job reports and never gates. It is not in the `checks` job's `needs`, TSAN
  reports and pytest failures produce warnings and a job summary, and only setup
  errors fail the job. Set `fail-on-reports` to make reports fail it.
- Reports from inside libcuda are suppressed in `ci/tsan-suppressions.txt`
  because the driver team owns them. Add an entry only for code this repository
  cannot fix, with a reason and an owner. Never suppress cuda.core, cuda.bindings
  or cuda.pathfinder frames to make the job quiet; fix the race or file an issue.
- CPython's own free-threading suppressions are shipped with the interpreter
  and merged with ours at run time.
- The CPython tarball is pinned by SHA-256 in `ci/tools/tsan-build-python`. Bump
  the version and hash together. The built interpreter is cached on the hash of
  that script.
- The `tsan-logs` artifact has the full TSAN reports and the pytest log.

## Never-run Tests Report

`ci-never-run-tests.yml` runs `ci/tools/find_skipped_tests.py` after each
successful scheduled nightly. It analyzes the nightly together with the CI run
whose wheels it tested, so both runs and the source markers come from one
commit. It finds that CI run in the nightly's `find-wheels` log, which prints
`Found run ID: <id> (sha <sha>)`. A test is never run when some configuration
skipped it and none ran it.

Mark a test that is deliberately never run with the `known_to_never_run_in_ci` pytest
marker, on the test function or on its class. The script reads the marker from
the source, so its arguments must be literals. Both are optional: `reason`
says why the test does not run, and `cases` limits the marker to the parameter
ids that match its `fnmatch` patterns:

```python
@pytest.mark.known_to_never_run_in_ci(reason="needs the DLA driver", cases=["nvcudla"])
@pytest.mark.parametrize("libname", LIBNAMES)
def test_load(libname): ...
```

The marker is registered in each package's pytest configuration. A marker in
`pytestmark` or on a single `pytest.param` is reported as an error, because the
script does not read it there. So is an empty `cases` list: remove the marker
once no case is left.

The workflow keeps one issue up to date with never-run tests that have no
marker and markers on tests that ran. It comments only when the report
changes and closes the issue when both lists are empty. Checker failures,
such as a missing canary test, a marker that matches no test, or a job whose
results are missing, fail the job and are reported in the same issue, which
then stays open.

The workflow runs all three steps with one call, `find_skipped_tests.py run`.
Locally, each step can also run on its own: `find` analyzes the runs
(downloading about 150 job logs) and saves the results, `write` prints the
report from them, and `post --dry-run` shows how the issue would change. The
script uses `GH_TOKEN` or `GITHUB_TOKEN`, or else the GitHub CLI's login.

```bash
python -m pip install -e ./ci
python -m ci.tools.find_skipped_tests find --fetch-remote upstream --results results.json
python -m ci.tools.find_skipped_tests write --results results.json
python -m ci.tools.find_skipped_tests post --results results.json --dry-run
```

## Reading CI Jobs and Summaries

A name such as `pathfinder+bindings12+core12+meta12 / py3.11, CTK12.9.1
(wheels; bindings PR)` identifies the enabled test suites, Python version,
and toolkit. `meta12` means the CUDA 12 `cuda-python` metapackage; `core12`
means Core tested with CUDA 12. The corresponding CUDA 13 suites use `13`.
`pathfinder` is shared across majors.

The two source descriptions answer different questions:

- `wheels` or `local CTK` describes how the toolkit libraries are supplied.
- `bindings PR` or `bindings floor` describes the bindings source.
  `bindings PR` uses the selected root's artifact from this CI run. Unaffected
  packages can reuse exact-baseline wheels, so this label alone does not mean
  the bindings were rebuilt for the PR. `bindings floor` uses the oldest
  published bindings supported by the `cuda-core` wheel for that CUDA major,
  as declared in its metadata. These rows test Core or the selected nightly
  integration against published bindings, without running the bindings or
  metapackage suites.

Open the change-detection job's **CI workplan** summary and expand its JSON.
The component build/test flags identify selected work; the baseline records
the original run and exact source SHA for reusable artifacts. Reuse requires a
successful push CI run for the exact merge-base commit on the PR's base branch,
with the complete required artifact set. If that baseline is unavailable, CI
builds and tests everything. A bindings-only change reuses the unchanged
merged `cuda-core` wheel while testing `cuda-core` against the affected
`cuda-bindings` major.

The platform matrix-setup jobs' **Selected wheel test coverage** summaries
show the final suites, toolkit source, bindings root or published floor, and
GPU. Shared infrastructure changes, regular branch runs, and scheduled CI
cover both majors; a bindings tag deliberately selects one bindings/metapackage
line and published Pathfinder. Windows ARM64 omits CUDA 12 because that toolkit
has no Windows ARM64 build.

`ci/tools/select_test_matrix.py` applies shared selection and local-wheel
coverage rules after each platform reads its source matrix and applies an
optional jq filter. Matrix data comes from the artifact
source revision; the helper comes from the workflow control revision.

## Maintaining Both Bindings Roots

`cuda_bindings_12/` and `cuda_bindings_13/` are the CUDA 12 and CUDA 13 source
directories on `main`. The registry identifies CUDA 12 as the maintenance
line. Routine CUDA 12 fixes, tests, and documentation belong in
`cuda_bindings_12/`. The old `12.9.x` branch stays frozen except for emergency
fixes using compatible historical tooling. Release old-layout tags from a
validated workflow on the appropriate maintenance branch or historical tag,
rather than from `main`. Reconcile any emergency fix into the CUDA 12 directory
on `main` and assess the CUDA 13 directory too.

For independent releases from a shared source commit, see
[two tags at one commit](../.github/RELEASE-bindings.md#two-tags-at-one-commit).

For generated bindings, change the generator first and regenerate each affected
package root against its intended toolkit inputs. Review the generated diff,
record the generator revision, toolkit inputs, and command in the pull request,
and check modified files with
`python toolshed/check_generated_file_seals.py <paths...>`. The seal verifies
the content of an individual generated file; it does not identify the generator
revision or prove that the two roots should have identical output. Generated
output differs across toolkit targets.

For a handwritten bindings fix, inspect the corresponding code in the other
root. In the pull request, identify the matching change or explain concretely
why the fix does not apply there. A reviewer must verify that judgment: there
is no general deterministic check for semantic equivalence of handwritten
code across the two roots. Where files are intentionally identical, a narrowly
scoped byte-for-byte check can be added after establishing that invariant.

Keep generator development and continuous toolkit qualification independent
of this source layout. A generated change should be exercised against both
supported consumers before its output is imported. File seals establish
content integrity, not generation provenance.

## Changing Supported Release Lines

When support moves from CUDA 12/13 to CUDA 13/14, retain `cuda_bindings_13/`
as the maintenance directory, add a CUDA 14 directory, and update
`ci/versions.yml` to replace CUDA 12 with CUDA 14, assign the release roles,
and pin both toolkits.
Align each directory's SCM tag selector with its CUDA major and update its
packaging, environments, documentation, and dependent package constraints.
Build and test both lines and their dependents, validate release selection,
and run release dry runs for tags from both lines before publishing.
