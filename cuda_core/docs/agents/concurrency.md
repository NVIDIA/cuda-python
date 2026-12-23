# Concurrency and free-threading invariants

Read this before you change locking, GIL handling, cached or module-level
state, host callbacks, destructors, or the C++ handle layer in `cuda/core/_cpp/`.
[`cuda_core/AGENTS.md`](../../AGENTS.md) holds the one-line summary.

`cuda.core` ships free-threaded (no-GIL) wheels and builds with
`freethreading_compatible=True`. The user-facing policy lives in
`docs/source/concurrency.rst`; the invariants below are for contributors. Reviewers
and agents should flag violations.

- **Reads are safe; mutation is the boundary**: concurrent reads of an object are
  supported, but obtaining a defined ordering or outcome under concurrent
  mutation of the same public object (e.g., building one graph from two threads,
  or `close()` racing another call) is the caller's responsibility -- do not add
  locks to serialize operations across driver calls. Prefer immutable designs to
  keep the mutable, thread-unsafe surface small. Protecting library-internal
  state and preventing process crashes *is* in scope: on `_MemPool`, a short
  per-object `cython.critical_section(self)` guards copying the `shared_ptr`
  handle and Python-object fields out of the object against `_MP_close()`
  swapping them out (with the swapped-out handle and objects dropped *outside*
  the critical section), so a racing call either completes on a co-owned handle
  or raises `RuntimeError` instead of corrupting reference counts or passing a
  destroyed handle to the driver (#3554).
- **Distinct objects can still collide via shared driver state**: operating on
  separate objects is not automatically safe when they share driver or context
  state (e.g., changing peer device access while another thread touches affected
  memory). Synchronizing these cases is the caller's responsibility; do not try to
  lock around them internally.
- **Protect internal cached/module-level state**: guard lazily-populated
  `cdef object` caches and module-level state so concurrent access cannot corrupt
  interpreter state (CPython reference counts -- a strictly free-threading hazard).
  Established patterns are `@cython.critical_section` on accessors (#2215), an
  atomic initialization flag (#2216), and `dict.setdefault` for identity caches
  (#2217). Guard state only on objects that are legitimately shared between threads;
  objects that are not meant to be shared (e.g., the thread-local `Device`) do not
  need such guards (see #2321). Reference-count integrity is guaranteed; cache
  value-identity/idempotency is not.
- **GIL handling depends on the path**: Cython calls the helpers in `_cpp/rt/`
  both inside and outside `with nogil` blocks. Follow each helper's GIL
  contract, release the GIL around driver calls, and never acquire it while
  holding a C++ lock. Reporting wrappers (`pw_*`, `report_*`), the one-time
  function-table fill (`ensure_fn_table()`), and Python-owner cleanup may
  acquire it internally. Owner-release deleters use `GILAcquireGuard` to probe
  for interpreter shutdown before touching Python objects. Python host
  callbacks use `_py_host_trampoline` (`with gil`); CUDA user-object destructor
  callbacks only enqueue deferred cleanup, without acquiring the GIL,
  touching Python objects, or calling the driver (see `_cpp/rt/DESIGN.md` and
  `_cpp/rt/py_deferred_cleanup.cpp`).
- **Driver calls go through the table**: C++ calls the driver with
  `DRIVER_CALL(name, args...)`. Its pointers come from the table that
  cuda-bindings resolves, never from the Cython wrappers. If the installed
  driver may lack a function, Cython gates it on `cy_driver_version()` at the
  version cuda-bindings requests it at (the number in `driver_api.hpp`). The
  C++ never checks a pointer for null.
- **Lock ordering -- release the GIL before entering the driver**: any CUDA work
  reachable from a host callback or a retained object's `__del__` must release the
  GIL before calling the driver, to avoid GIL/driver-lock deadlocks (see the
  `_py_host_trampoline` path and numba-cuda#321). Objects retained into a graph
  (kernel arguments, memcpy/memset operands, `dst_owner`/`src_owner`, and
  host-callback closures) inherit this contract.
