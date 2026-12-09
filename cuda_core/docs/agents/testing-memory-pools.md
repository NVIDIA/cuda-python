# Memory pools in tests

Read this before you construct a memory resource in a `cuda_core` test.
[`cuda_core/tests/AGENTS.md`](../../tests/AGENTS.md) holds the rules in short
form; `ci/tools/check_mempool_hygiene.py` enforces the cap for `.py` tests.

## Why uncapped pools are a problem

A memory pool created without `max_size` reserves virtual address space similar
in size to the installed physical device memory regardless of what the test
actually allocates. The reservation is charged to the process address space
even though it is not backed by physical memory, and it is not returned until
the pool is destroyed *and* the stream-ordered frees of its outstanding
allocations retire. The whole suite shares one process and one device, so these
reservations accumulate across tests.

When a test needs its own pool, use the suite-wide cap from
`helpers/constants.py`:

```python
from helpers.constants import POOL_SIZE

mr = DeviceMemoryResource(dev, DeviceMemoryResourceOptions(max_size=POOL_SIZE))
```

`helpers/constants.py` re-exports `POOL_SIZE` from
`cuda_python_test_helpers.memory`, where the `cuda.bindings` tests import it
too. Use a larger value only if a test genuinely requires it, and prefer adding
a shared constant over redefining one per module.

## Passing no options is different from passing empty options

`DeviceMemoryResource(dev)` with no options does **not** create a pool. It
wraps the device's existing default mempool (`_mempool_owned` is false) and
costs no additional address space. Passing *any* options object creates a new
owned pool, and a new pool without `max_size` is uncapped:

```python
DeviceMemoryResource(dev)  # wraps default pool, free
DeviceMemoryResource(dev, DeviceMemoryResourceOptions())  # NEW uncapped pool, expensive
DeviceMemoryResource(dev, {"ipc_enabled": True})  # NEW uncapped pool, expensive
```

Do not add `max_size` to a call that currently passes no options: that
converts a free default-pool wrapper into a new pool and makes things worse.

## Exception: tests that also use the graph memory pool

The device default pool and the graph memory pool (used by `GraphMemoryResource`
and graph allocation nodes) each reserve about twice the device memory of
virtual address space for the lifetime of the process, and neither can be
capped. A single test that touches both needs both reservations at once, which
can exceed a small address space on a large-memory GPU. In such a test, prefer
a capped owned pool (`max_size=POOL_SIZE`) over the default-pool wrapper, and
release it at the end of the test. The capped pool's reservation is small and
returned on `close()`. Examples: `test_graph_alloc` and the `sample_buffer`
fixtures in `test_object_protocols.py`.

## Managed pools are exempt

`cuMemPoolCreate` requires `CUmemPoolProps.maxSize` to be zero for managed
pools, so `ManagedMemoryResourceOptions` has no `max_size` option. Managed
pools cannot be right-sized and are not checked.

## Document exemptions

When a call is deliberately exempt -- most often because it sits inside
`pytest.raises` and no pool is ever created -- annotate it:

```python
with pytest.raises(RuntimeError, match="IPC is not available"):
    # uncapped-pool-ok: raises before the pool is created
    DeviceMemoryResource(mempool_device, DeviceMemoryResourceOptions(ipc_enabled=True))
```

## Release resources at test boundaries

The `init_cuda` fixture in `conftest.py` runs `gc.collect()` and
`cuCtxSynchronize()` before popping the context. The collect runs only when the
count of live owned driver resources (owned memory pools or VA reservations,
tracked in the C++ layer) has changed since setup, so do not rely on it as a
substitute for cleaning up explicitly: prefer context managers for resources
whose lifetime fits a single scope, and keep pool lifetimes inside the test
that creates them. The collected items and imported modules are frozen after
collection, so the collect covers only objects created during the run.

An owned memory pool or VA reservation that outlives a test without `init_cuda`
makes the next `init_cuda` test fail with `UnreleasedMemoryResourceWarning`, and
an `init_cuda` test that releases one created before it started fails with
`BaselineMemoryResourceReleasedWarning` (both escalated to errors in
`pytest.ini`). Other resources -- wrappers of the device default pool,
`MemoryResource` subclasses that hold no pool, and their buffers -- are not
counted, so leaking one goes undetected. Release what you construct regardless,
and request `init_cuda` in any test that constructs a memory resource.
