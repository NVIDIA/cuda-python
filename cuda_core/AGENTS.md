This file describes `cuda_core`, the high-level Pythonic CUDA subpackage in the
`cuda-python` monorepo. Test conventions live in `tests/AGENTS.md`.

## Scope and principles

- **Role**: provide higher-level CUDA abstractions (`Device`, `Stream`,
  `Program`, `Linker`, memory resources, graphs) on top of `cuda.bindings`.
- **API intent**: keep interfaces Pythonic while preserving explicit CUDA
  behavior and error visibility.
- **Compatibility**: changes should remain compatible with supported
  `cuda.bindings` major versions (12.x and 13.x).

## Package architecture

- **Main package**: `cuda/core/` contains most Cython modules (`*.pyx`, `*.pxd`).
  Memory/resource stack: `cuda/core/_memory/`; system-level APIs:
  `cuda/core/system/`; compile/link: `_program.pyx`, `_linker.pyx`,
  `_module.pyx`; execution: `_launcher.pyx`, `_launch_config.pyx`, `_stream.pyx`.
- **C++ helpers**: module-specific C++ lives under `cuda/core/_cpp/`, either as
  one `_cpp/<name>.cpp` or as a directory `_cpp/<name>/` whose sources all
  compile into the `_<name>` extension (`_cpp/rt/` for `_rt`). Design notes
  for the handle layer are in `_cpp/rt/*.md`.
- **Build backend**: `build_hooks.py` handles Cython extension setup. Logic
  shared with `cuda-bindings` lives in `_build_shared.py`.
  `cuda_bindings_13/_build_shared.py` is canonical; each package-local
  `_build_shared.py` must be a symlink to it or a byte-for-byte identical copy,
  including maintenance bindings roots.

## Build and version coupling

- `build_hooks.py` takes the CUDA major from `CUDA_CORE_BUILD_MAJOR` or from the
  CUDA headers in `CUDA_HOME`/`CUDA_PATH`, which source builds require.
- CCCL headers come from the pinned `cuda_core/third_party/cccl` submodule, not
  the CTK. There is no fallback: a source build without the submodule fails.
- `cuda_core` requires `cuda-bindings` at or above a per-major *floor*, and at
  build time a `cuda.h` of the same major.minor as that `cuda-bindings`
  (NVIDIA/cuda-python#2783). The floors are declared only in the
  `minimal-sysctk12`/`minimal-sysctk13` extras in `pyproject.toml`; everything
  else reads them through `cuda/core/_bindings_floor.py`. Never raise a floor
  just because a newer release exists.
- The C++ branches on `CUDA_CORE_BUILD_MAJOR` only. Run-time feature
  availability depends on the driver alone, never on the `cuda-bindings`
  version.

## Testing

- All tests, including Cython tests: `pixi run test` (builds the Cython tests
  first). One module: `pixi run pytest tests/test_foo.py`.
- Samples: validate affected samples in `../samples/cuda_core/` when changing
  user workflows or public APIs (`pixi run test-samples`).

## Environment variables

- Runtime: `CUDA_PYTHON_CUDA_PER_THREAD_DEFAULT_STREAM`,
  `CUDA_PYTHON_DISABLE_MAJOR_VERSION_WARNING`.
- Build: `CUDA_HOME`/`CUDA_PATH`, `CUDA_CORE_BUILD_MAJOR`,
  `CUDA_PYTHON_PARALLEL_LEVEL`, `CUDA_PYTHON_COVERAGE`, `CUDA_PYTHON_WERROR`
  (warnings become errors; CI wheel builds set it), `CUDA_PYTHON_SKIP_CLANG_TIDY`
  (`1` skips the clang-tidy check of the handwritten C++ sources).

## Editing guidance

- Keep user-facing behaviors coherent with docs and samples, especially around
  stream semantics, memory ownership, and compile/link flows.
- Reuse existing shared utilities in `cuda/core/_utils/` before adding new
  helpers.
- When changing Cython signatures or cimports, verify related `.pxd` and
  call-site consistency.
- If you change public behavior, update tests and docs under `docs/source/`.
- Do not add test-only hooks (`*_for_testing` functions, test-only globals,
  parameters, or branches) to production code; see
  `docs/agents/testing-hooks.md` for the alternatives.

## Concurrency (summary)

`cuda.core` ships free-threaded wheels. Reviewers and agents should flag
violations of these invariants.

- Concurrent mutation of one public object, or of distinct objects sharing
  driver state, is the caller's responsibility: do not add locks to serialize
  operations, except short per-object critical sections that guard handle/field
  swaps on `close()` against process crashes (see `docs/agents/concurrency.md`).
- Do guard library-internal lazily-populated caches and module-level state on
  shared objects (`@cython.critical_section`, an atomic init flag, or
  `dict.setdefault`).
- Release the GIL around driver calls and never acquire it while holding a C++
  lock. CUDA user-object destructor callbacks never take the GIL; they enqueue
  deferred cleanup.
- C++ calls the driver only through `DRIVER_CALL` and never null-checks the
  pointer; Cython gates optional functions on `cy_driver_version()`.

## Failure handling (summary)

Reviewers and agents should flag violations of these rules.

- Raise by default through `HANDLE_RETURN`; never replace a `CUresult` with a
  generic `RuntimeError`.
- A failed creating call creates nothing. Every call except
  `Device.set_current` restores the current context, using the handle layer's
  scoped-context helpers, never hand-rolled `cuCtxPush/Pop/SetCurrent`.
- After a driver mutation succeeds, publish what keeps it memory-safe before
  raising a later error. A leak is always preferred to a use-after-free.
- Deleters, `__dealloc__` and CUDA callbacks never raise and never drop a
  status: report through `pw_*`/`report_cuda_error()` (C++) or
  `warnings.warn(..., CUDAWarning)`. Never call `pw_*` or `report_*` while
  holding a C++ lock.
- A failed rollback is attached with `attach_rollback_failure()`; bare
  `except:` is allowed only for rollback-then-`raise`.
- Never terminate the process (`abort`, `terminate`, `exit`, `Py_FatalError`,
  release-build `assert`), and keep `noexcept` code from throwing.

## Detailed guides

Read the matching file in `docs/agents/` before working in that area:

- `concurrency.md`: locking, GIL handling, shared state, host callbacks,
  destructors, `_cpp/` handle layer.
- `failure-handling.md`: error propagation, rollback, cleanup, reporting
  channels, finalization.
- `api-design.md`: adding, changing, or reviewing a public API.
- `bindings-floor.md`: changing a `cuda-bindings` floor or a toolkit pin in
  `ci/versions.yml`, CUDA Toolkit minor bumps, and relying on a newer
  `cuda-bindings` API or bug fix (which can require a same-PR floor bump).
