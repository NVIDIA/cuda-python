# cuda.core test suite

Package-wide conventions live in `../AGENTS.md`; repository-wide ones in
`../../AGENTS.md`. This file covers conventions specific to the tests. Each
section below is a summary; read the linked file in `../docs/agents/` before
working in that area.

## Never create an uncapped memory pool

Every owned pool reserves address space for the whole (single-process) run
until it is destroyed. When a test needs its own pool, cap it:
`DeviceMemoryResourceOptions(max_size=POOL_SIZE)` with `POOL_SIZE` from
`helpers.constants`. `ci/tools/check_mempool_hygiene.py` enforces this.

- `DeviceMemoryResource(dev)` with no options wraps the default pool and is
  free. Passing *any* options object, even an empty one, creates a new pool.
  Do not add `max_size` to a call that passes no options.
- A test that also uses the graph memory pool should prefer a capped owned
  pool over the default-pool wrapper. Managed pools cannot be capped and are
  exempt.
- Annotate a deliberate exemption with `# uncapped-pool-ok: <reason>`.

Details and examples: `../docs/agents/testing-memory-pools.md`.

## Release resources at test boundaries

Release what a test constructs inside that test, preferably with context
managers; do not rely on the `gc.collect()` in the `init_cuda` fixture. An
owned pool or VA reservation that outlives its test fails the next `init_cuda`
test with `UnreleasedMemoryResourceWarning`; releasing one created before the
test started fails with `BaselineMemoryResourceReleasedWarning`. Leaks of
default-pool wrappers and their buffers go undetected, so release them anyway.
Request `init_cuda` in any test that constructs a memory resource; it also
checks resource lifetimes. Details: `../docs/agents/testing-memory-pools.md`.

## Tests that touch CUDA must establish their own context

`init_cuda` pops the context on teardown, so a test that calls the driver
without `init_cuda` (or its own `Device.set_current()`) inherits whatever the
previous test left current. Under `pytest-randomly` that looks like flakiness.
A test that manages its own context must tear it down. To clear or swap the
current context temporarily, use `no_current_context` or `use_context` from
`helpers.contexts`, not hand-rolled `cuCtxPop/Push/SetCurrent` with a
`finally`: a failed check inside it would corrupt the caller's context stack.
Tests that inspect or rebuild the stack itself are exempt. Allocating through
`device.memory_resource` or `Device.allocate`, or constructing any memory
resource, counts as touching CUDA and requires `init_cuda`.

## Shared test support

- Never import from a `conftest.py`. Suite-wide fixtures and hooks go in
  `tests/conftest.py`; fixtures for one subtree go in its nearest
  `conftest.py`. A hook in a nested `conftest.py` must be one pytest supports
  there and must limit its effects to that subtree.
- Functions and constants imported by test modules go in `tests/helpers/`;
  import them from the test root (`from helpers.memory import ...`).
- Search `tests/helpers/` and `cuda_python_test_helpers/` before adding a
  helper; move helpers shared with `cuda-bindings` into
  `cuda_python_test_helpers`.
- Child processes: use `run_child`/`noop` from `helpers.child_processes`; call
  `warmup_multiprocessing` before measuring file descriptors. For the usual
  manual lifecycle, use `start_subprocesses` with an `ExitStack` to register
  cleanup before starting any child, then `join_subprocesses` to join and kill
  survivors before checking exit codes. Use `kill_subprocesses` when managing
  cleanup directly, and `track_child_processes` for fixture cleanup.
  Spawn targets, and functions
  pickled to a child, must be module-level functions in `tests/helpers/`: a
  child cannot import a test module under `--import-mode=importlib`, which one
  pull-request CI job uses (`CUDA_CORE_TEST_IMPORT_MODE` in `ci/test-matrix.yml`).
- Threads: use `run_in_threads` from `helpers.misc`, never hand-written
  start/join loops (a failing thread would otherwise not fail the test).
- Stream delays and holds: use `NanosleepKernel` from
  `helpers.nanosleep_kernel`, and `hold_stream`, `HostCallbackLatch`, and
  `released_on_exit` from `helpers.latch`.
- Skip guards: use those in `helpers/memory.py` (`skip_if_mempool_unsupported`,
  `skip_if_managed_mempool_unsupported`,
  `skip_if_managed_allocation_unsupported`, `is_pool_resource`) instead of
  per-module copies.
- Do not add `__init__.py` just because a directory has a `conftest.py`. In
  directories without `__init__.py`, keep test-module basenames unique in the
  suite.

## Keep test hooks out of production code

No `*_for_testing` functions, test-only globals or thread-locals, test-only
parameters or branches, or test-only `extern` declarations in `cuda/core/`.
Instead, in this order: drive the path through the public API; pass an object
the code calls back into; use `cuda/core/_utils/_testing.pyx`; or wrap a driver
function there. Ask in review before adding a hook.
Details: `../docs/agents/testing-hooks.md`.

## Skips and capability probes must not hide failures

- Catch only the specific "not available" exception, and only around setup,
  never around `yield`. Never treat pyglet's `GLException` as "unavailable".
- Use `pytest.importorskip` only for genuinely optional dependencies, not for
  anything in `cuda_core/pyproject.toml`'s dependencies or test groups.
- A capability probe catches only "not installed / not loadable" errors; let
  `handle_return` raise on any other driver status.
- If setup allocates a resource and a later step fails, release it before
  re-raising.

Details and examples: `../docs/agents/testing-skips-and-probes.md`.

## Check stream ordering on the device, after completion

- Do not judge whether device work is blocked, pending, or ordered from the
  host while it runs: `Event.is_done` reports a never-recorded event as done,
  host callbacks may or may not run one at a time, host driver calls can wait
  for held work, and a sleep proves nothing.
- Delay with `NanosleepKernel`, synchronize, then compare timing-enabled event
  timestamps or values the kernels wrote.
- To hold a stream from the host, use `hold_stream`, or `HostCallbackLatch`
  with `released_on_exit`; create objects before the hold.
- Break the ordering or revert the fix and confirm the test fails.

Details and examples: `../docs/agents/testing-stream-ordering.md`.

## Assert on behavior, not implementation

Pin on observable behavior the contract guarantees: return values, raised
exception types, public state transitions. Avoid asserting on internal
call counts, private helper invocation order, or error message substrings
that are not part of the contract.
