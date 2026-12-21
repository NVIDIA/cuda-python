# Handle and Object Registries

When Python-managed objects round-trip through the CUDA driver (e.g.,
querying a graph's nodes and getting back raw `CUgraphNode` pointers),
we need to recover the original Python object rather than creating a
duplicate.

This document describes the approach used to achieve this. The pattern
is driven mainly by needs arising in the context of CUDA graphs, but
it is general and can be extended to other object types as needs arise.

This solves the same problem as pybind11's `registered_instances` map
and is sometimes called the Identity Map pattern. Two registries work
together to map a raw driver handle all the way back to the original
Python object. Both use weak references so they
do not prevent cleanup. Entries are removed either explicitly (via
`destroy()` or a Box destructor) or implicitly when the weak reference
expires.

## Level 1: Driver Handle -> Resource Handle (C++)

`HandleRegistry` in `_cpp/rt/internal.hpp` maps a raw CUDA handle
(e.g., `CUevent`, `CUkernel`, `CUgraph`) to a `weak_ptr`
for its owning resource handle. When a `_ref` constructor receives a raw
handle, it checks the registry first. If found, it returns the existing
`shared_ptr`, preserving the Box and its metadata (e.g., `EventBox`
carries timing/IPC flags, `KernelBox` carries the library dependency).

Without this level, a round-tripped handle would produce a new Box
with default metadata, losing information that was set at creation.

For process-wide raw-handle registries, a lookup can recover an owning
handle but never registers a borrowed one. On a miss, a `_ref` constructor
returns a new unregistered handle. A borrowed handle can outlive the driver
resource; if the driver reuses the address, a registry could return stale
metadata or let the old box's deleter erase the new owner's entry.

Instances: `context_registry`, `stream_registry`, `event_registry`,
`kernel_registry`, and, per `GraphBox`, one registry for its direct child
graphs and one for its nodes.

### Primary contexts

Primary contexts that cuda.core has retained are not in `context_registry`.
`get_primary_context` keeps one owning handle per device in a process-wide
cache (`primary_context_cache` in `_cpp/rt/context.cpp`), filled on first use,
and `create_context_handle_ref` searches that cache before the registry. The
driver has one primary context per device per process, so one owner per
process matches it; per-thread owners registered under the same `CUcontext`
key would overwrite and erase each other's entries. The cache assumes that no
code outside cuda.core calls `cuDevicePrimaryCtxReset`; it does not detect a
reset, and cuda.core has no reset API.

`context_registry` holds only owning green-context handles. Newly created
green contexts are registered directly, without a lookup that could return an
existing handle and discard the new context's owner (#3533). A lookup for a
context that cuda.core neither retained nor created returns a borrowed handle.
That includes a primary context another library made current before cuda.core
retained it.

### Process-wide state

Every registry above that is not owned by a `GraphBox`, and the driver function
table's fill mutex (`py_driver_fns.cpp`), lives in a function-local static that
is never destroyed: a registry is allocated with `new` and never deleted, and
the mutex is built in static storage, because its callers are `noexcept`. A
namespace-scope global would be destroyed when the process exits, after the
interpreter has shut down. At that point a thread can still be running native
code: a daemon thread is not joined, and a thread inside a CUDA call has
released the GIL. Such a thread, or a handle deleter running late, would lock a
destroyed mutex or search a destroyed map, which is undefined behavior and can
crash the process on exit. A registry holds only weak references and a mutex, so
never destroying it leaks no CUDA resource and only keeps a little host memory
until the process ends. The pointer stays reachable, so leak checkers do not
report it. The primary-context cache and the default-stream handles of
`get_legacy_stream` and `get_per_thread_stream` follow the same rule.

A registry is created on first use, and creating it can fail. A function that
creates a resource and registers it therefore gets the registry before it
creates the resource: a failure there leaves nothing to clean up. Otherwise the
resource's deleter could be the registry's first use, retrying the allocation
in a destructor, and some resources cannot be fully rolled back (an imported
IPC pool keeps its driver reference while buffers imported from it are alive).

These statics are process-wide because all of `_cpp/rt/` is compiled into one
extension, `_rt`. Each loaded `_rt` binary owns one set of registries, and the
other `cuda.core` extensions reach them through the Cython C API of `_rt`. A
static in a source compiled into a second extension would be per-module, not
process-wide.

### Imports that wait for an in-flight release

IPC imports use `ReleasingHandleRegistry`, a variant whose entry outlives its
handle's last reference. Only the owner's deleter removes the entry, with
`release()`, after its last driver call on the resource. `get_or_create()`
waits while the entry under its key has expired, so a new owner never overlaps
the previous owner's cleanup, even when the last reference was dropped by a
dependent handle that the importing thread cannot synchronize with.

Instances: `ipc_pool_registry` maps an imported `CUmemoryPool` to its owner,
because every import of a pool in a process returns the same `CUmemoryPool`
(#3510); the owner's cleanup revokes access and destroys the imports.
`ipc_ptr_cache` maps a `CUmemPoolPtrExportData` descriptor to its imported
pointer, because a re-import before the previous mapping is freed would share
that mapping (nvbug 5570902).

### Reused graph handles

A `GraphHandle` weak reference locks whenever any handle of its hierarchy is
alive, so a lockable entry does not prove that a child graph is alive. CUDA
destroys child graphs inside node operations and capture invalidation, before
cuda.core retires their boxes. A process-wide map keyed by raw `CUgraph` could
therefore resolve a recycled address to another hierarchy's metadata.

Scoping the child registry to its parent `GraphBox` removes that case by
construction: `create_child_graph_handle` always knows the parent, and roots
are never looked up. Within the parent, an entry is keyed by the child's
`CUgraph` and its owner node, which together identify a child graph. If CUDA
destroys a child before cuda.core retires its box, the owner node is still
alive, so a newer child at the recycled address has a different owner and its
own entry. Retiring the stale box erases only the stale entry. Within one
owner, external synchronization and the retire-before-register order in
`graph_commit_child_graph_update` keep one live entry per key.

## Level 2: Resource Handle -> Python Object (Cython)

`_node_registry` in `_graph_node.pyx` is a `WeakValueDictionary`
mapping a resource address (`shared_ptr::get()`) to a Python
`GraphNode` object. When `GraphNode._create` receives a handle from
Level 1, it checks this registry. If found, it returns the existing
Python object.

Without this level, each driver round-trip would produce a distinct
Python object for the same logical node, resulting in surprising
behavior:

```python
a = g.empty()
a.succ = {b}
(b2,) = a.succ  # queries driver, gets back CUgraphNode for b
assert b2 is b  # fails without Level 2 registry
```
