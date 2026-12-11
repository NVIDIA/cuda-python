# cuda-python monorepo agent instructions

This file contains repository-wide guidance. When a subdirectory has its own
`AGENTS.md`, treat that file as the primary guide for package-specific
conventions and workflows. Detailed guides live in `.agents/docs/`; read the
matching one before working in its area (see "Detailed guides").

Every `AGENTS.md` needs a sibling `CLAUDE.md` that is a symlink to it, so
Claude Code loads it, including the ancestors' files when it is launched in a
subdirectory.

## Package map

- `cuda_pathfinder/`: Pure-Python library discovery and loading utilities.
- `cuda_bindings_12/`: CUDA 12.9 maintenance bindings (Cython-heavy).
- `cuda_bindings_13/`: Current CUDA 13 bindings (Cython-heavy).
- `cuda_core/`: High-level Pythonic CUDA APIs built on top of bindings.
- `cuda_python/`: Metapackage and docs aggregation.

## Changes across bindings majors

Both `cuda_bindings_12/` and `cuda_bindings_13/` are maintained on `main`.
When implementing or reviewing a change in either root, inspect the other
root's corresponding implementation, tests, and relevant build, packaging,
or documentation files, including files absent from the diff. Check shared
instructions and configuration affected by the change too. Apply this check
in both directions, and when changing shared build helpers, generation
inputs, CI selection, or release routing.

- Make matching changes where the affected behavior applies to both roots.
  Preserve intentional differences in supported APIs, toolkit inputs, source
  layout, and compatibility behavior. Do not copy changes mechanically or add
  an unsupported API to make the roots match.
- Follow each package's generation instructions: change the generation source
  and regenerate each affected root against its own inputs. Do not hand-edit
  generated output.
- In the implementation or review summary, name the counterpart files inspected
  and identify the matching changes or explain concretely why none are needed.
  Reviewers must verify that assessment and flag omitted applicable changes;
  absence from the diff is not evidence that the other root is unaffected.
- For transferring handwritten fixes between roots, use the path-relative
  patch procedure in [CONTRIBUTING.md](CONTRIBUTING.md#transferring-fixes-between-bindings-roots),
  then inspect and test both results. Regenerate generated bindings instead.
- For marked SYNCED blocks and package-local copies of shared helpers, also
  enforce their byte-for-byte invariants. Semantic differences elsewhere do
  not relax those requirements.

## Synchronized code blocks

Use matching `BEGIN SYNCED <group>` and `END SYNCED <group>` comments for
deliberately duplicated snippets whose contents must remain byte-for-byte
identical. The group name identifies all copies; the boundaries define the
shared snippet, not the surrounding file.

- Before editing a marked block, search from the repository root for its exact
  `BEGIN SYNCED <group>` marker, for example with `rg -n -F`. Read every copy
  and update them together, including copies outside the current package.
- Compare the complete marked blocks after editing. Also check required
  imports and surrounding assumptions, such as relative directory depth,
  which may live outside the markers.
- During review, identify groups touched by the diff and compare every copy,
  including files absent from the diff. Use the base revision too when markers
  were removed or renamed. Report drift, missing boundaries, and newly copied
  snippets that omit the markers as review findings.
- Preserve both markers when copying a snippet. If a copy must diverge,
  explain why and explicitly revise the group membership; do not remove or
  rename a marker merely to conceal drift.
- In the work or review summary, name the groups and files compared, or state
  why verification could not be completed.

## Versions and releases

- Package versions come from reachable Git tags via `setuptools-scm`. Use
  its standard tag parsing and let it derive the version when an appropriate
  tag is reachable. Read `.agents/docs/version-lifecycle.md` before creating
  a tag or changing version derivation. The guide defines when an internal
  preview build may use a local synthetic tag. Never push a synthetic tag
  or move or replace a pushed tag. Use the package's established tag
  namespace (`vX.Y.Z...` for `cuda-bindings` and `cuda-python`,
  `cuda-core-vX.Y.Z...`, or `cuda-pathfinder-vX.Y.Z...`).
- For conda-forge feedstock updates of `cuda-bindings` or `cuda-python`, read
  `.agents/docs/conda-release-handoff.md`. A feedstock merge is a publication
  action: merge only when authorized.

## Contributions

Before starting implementation or preparing an issue or PR, follow the
[contribution guidelines](CONTRIBUTING.md#coordinate-before-implementing).

For an external contribution, briefly explain any unmet coordination requirement
for that change and the next step before starting implementation.

## Pull requests

Treat the canonical upstream repository as read-only by default. For normal
pull-request work, push branches and commits to an approved fork associated
with the contributor. The fork may be owned by the contributor's personal
account or by an organization.

Before any push, run `git remote -v` and verify the complete
`OWNER/REPOSITORY` of the intended destination. For normal pull-request work,
confirm that the destination is a fork of the pull-request base. Do not rely
on remote names such as `origin` or `upstream`, or on the owner alone.

An upstream push is allowed when the user explicitly requests it and provides
a rationale for why the upstream repository is needed, such as testing
`.github/workflows`, triggering CI from a designated upstream ref, or other
infrastructure work.

For an authorized upstream push, verify the exact source and destination refs
against the user's request. If the repository and refspec are unambiguous,
proceed; do not require the user to perform the push manually solely because
the destination is upstream.

Authorization is limited to the requested ref update. It does not authorize
pushing to a default or protected branch, force-pushing, creating tags, or
deleting refs unless the user separately and explicitly requests those
operations.

## Working in this repository

- Prefer `pixi run ...` or the matching `pixi` task over raw `python`,
  `pytest`, or `pip`, so commands run in the repository-managed environment.
- Prefer `rg` and `rg --files` for searching. Prefer `jq` (or `gh --jq`) over
  one-off Python for JSON.
- Do not add broad catches, success-shaped fallbacks, or silent early returns
  on invalid input; propagate or surface errors explicitly.
- Default to ASCII when editing or creating files. Only introduce non-ASCII
  characters when there is a clear justification and the file already uses
  them.
- Each new unit test carries one authorship marker. Place it directly above
  the test function, or mark the class once if all its test methods share
  the same provenance. Agents use `@pytest.mark.agent_authored(model="<model>")`
  for tests they write. Never use module-level `pytestmark` for provenance.
  When a human adds or materially changes a test, suggest `human_authored` or
  `human_reviewed` as appropriate. See `.agents/docs/test-authorship-markers.md`.

## Runtime trust model

`cuda.core` and `cuda.bindings` expose raw pointers to callers and assume that
code and dependencies running in the application process are trusted.
Applications must isolate untrusted code outside that process and validate
untrusted data before passing it to APIs that require trusted input. Each API
remains responsible for its documented ownership, lifetime, synchronization,
and input-validation guarantees.

## Code review

Report findings first, ordered by severity, with file and line references. If
there are no findings, say so and name any residual risks.

For every memory-access finding, give one concrete caller example. Identify the
input or resource, how it reaches the invalid access, and the API guarantee or
trust boundary that fails. Include relevant lifetime and ordering details. A
source trace is sufficient. Say whether you observed the failure or inferred it
from the code.

Apply the [runtime trust model](#runtime-trust-model) when judging reachability.
For the concrete example, identify whether the caller, the library, or the
surrounding application owns the guarantee at issue.

Rate how readily the trigger arises under the API's documented behavior and
established usage.

- **Likely** means a common supported operation or frequent caller mistake can
  trigger the failure.
- **Plausible** means a realistic scenario reaches it with a less common input,
  lifetime, or ordering. This includes narrow races between supported operations
  and inputs an untrusted party controls at a boundary the API is expected to
  enforce.
- **Very unlikely under normal use** means the only known triggers require
  contrived inputs, unusual callback behavior, or an atypical violation of a
  documented caller responsibility.
- **Unknown** means the evidence leaves reachability in real use unclear.

Omit very unlikely cases from findings and residual-risk summaries. Investigate
unknown reachability before presenting a finding. Use both realistic likelihood
and caller impact to assign severity.

## Git safety

- You may be in a dirty worktree. Never revert changes you did not make unless
  explicitly asked; work with them in files you touch and ignore them
  elsewhere.
- If you notice unexpected changes that you did not make while working, stop
  and ask the user how to proceed.
- Do not amend a commit unless explicitly asked.
- Never use destructive commands such as `git reset --hard` or
  `git checkout --` unless the user requests or approves it.

## Detailed guides

- [`.agents/docs/version-lifecycle.md`](.agents/docs/version-lifecycle.md):
  tags, alpha milestones, and `setuptools-scm` version derivation.
- [`.agents/docs/conda-release-handoff.md`](.agents/docs/conda-release-handoff.md):
  conda-forge feedstock updates.
- [`.agents/docs/test-authorship-markers.md`](.agents/docs/test-authorship-markers.md):
  the three provenance markers.
