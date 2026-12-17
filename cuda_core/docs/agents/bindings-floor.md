# The cuda-bindings floor and CUDA Toolkit minor bumps

Read this before you change a `cuda-bindings` pin in `cuda_core/pyproject.toml`,
a toolkit pin in `ci/versions.yml`, or the floor handling in `build_hooks.py`,
`cuda/core/_bindings_floor.py`, or `ci/tools/run-tests`. The summary of the
build and version coupling lives in [`cuda_core/AGENTS.md`](../../AGENTS.md).

## Bumping the cuda-bindings floor

By policy, the floor of each major is the oldest `cuda-bindings` release that
meets two conditions. It was generated from the `cuda.h` major.minor that the
`cuda.core` wheels are built against, the toolkit pin of that major in
`ci/versions.yml`. It provides every `cuda-bindings` API that `cuda.core` uses
and every fix that `cuda.core` relies on. The floor's minor therefore equals
the build toolkit's minor, and the floor's patch is the lowest one that
qualifies.

Three events move a floor:

- A change uses a `cuda-bindings` API newer than the floor. Bump the floor in
  the same pull request. The new floor must already be released on PyPI;
  release `cuda-bindings` first.
- A change relies on a bug fix in a newer `cuda-bindings`. Bump the floor in
  the same pull request, under the same condition.
- The build toolkit moves to a new minor. Move the floor to the lowest
  suitable release of that minor, as described under "CUDA Toolkit minor
  bumps".

Nothing else moves a floor. A new `cuda-bindings` release does not, and a
`cuda.core` release does not. Do not raise a floor to the newest release. To
bump:

1. Edit the `cuda-bindings` pin in the `minimal-sysctk12` or
   `minimal-sysctk13` extra in `pyproject.toml`. That is the only version to
   type. The `cu12` and `cu13` extras include these extras and carry no
   version of their own.
2. Check each `cuda.bindings.package_roots.<root>.toolkit_version` in
   `ci/versions.yml`. Neither toolkit pin may sit below the corresponding
   floor's major.minor, or CI builds a configuration that the build rejects.
   A toolkit ahead of the floor is the bump window described below. The
   pre-commit hook `check-bindings-config` checks these pins against the floors.
   The separate `check-cuda-core-bindings-floor` hook
   (`toolshed/check_cuda_core_bindings_floor.py`) validates the extras and
   checks that no documentation page spells a floor out by hand.
3. Add to the release notes an entry that names the new floors. The
   support-policy table in `docs/source/support.rst` reads the floors and the
   release version at docs-build time. It needs no edit.
4. If the pins moved past what the pixi lock files resolve, refresh the lock
   files.
5. Pin `cuda-bindings` to match in the conda-forge `cuda-core` feedstock. The
   feedstock lives outside this repository.

A `cuda-core` release bumps the `cuda-core~=X.Y.0` pin in
`cuda_python/setup.py`, followed by a `cuda-python` release (see
`.github/RELEASE-core.md`).

## CUDA Toolkit minor bumps

The build compares the toolkit's `cuda.h` with the header that the installed
`cuda-bindings` was generated from (`cuda.bindings.driver.CUDA_VERSION`). It
does not compare version strings. The commit that moves `ci/versions.yml` to a
new minor therefore builds `cuda.core` against the `cuda-bindings` built from
the same commit. Isolated builds request `cuda-bindings` no newer than the
toolkit's minor, a cap that admits that development build. The import-time
check compares headers the same way.

The floor stays where it is until a `cuda-bindings` release of the new minor
exists on PyPI. Until then, the literal floor cannot pass the header check.
The CI rows that would install it (`BINDINGS_SOURCE=floor`) install the
`cuda-bindings` wheel built from the same commit instead. `ci/tools/run-tests`
does that whenever the floor's minor is below the build toolkit's minor, so the
window needs no manual toggle. The rows then test an older CUDA runtime, not
the literal floor, until the floor is bumped. The order is:

1. Bump the toolkit.
2. Release `cuda-bindings` for the new minor.
3. Move the floor here to the lowest suitable release of the new minor. That
   is normally its first release.

A `cuda.core` release must not ship while the window is open. In the window,
the `minimal-sysctk<major>` and `cu<major>` extras can resolve to a
`cuda-bindings` that fails the header check at import, and CI does not test
the literal floor.
