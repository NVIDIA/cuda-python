# Skips, capability probes, and partial setup in tests

Read this before you write a skip, an `importorskip`, a capability probe, or
setup code that allocates external resources (GL objects, windows, file
handles). [`cuda_core/tests/AGENTS.md`](../../tests/AGENTS.md) holds the rules
in short form.

## Skip only real setup failures

`pytest.skip(reason)` records the test as SKIPPED with `reason` in the
report. A helper that wraps `yield` in `except Exception: pytest.skip(...)`
therefore records every test-body failure as a skip -- a real regression, a
`TypeError`, an `AttributeError` all become "SKIPPED: <reason>" instead of
"FAILED", and the suite goes green regardless of whether the code under
test works.

Catch only the specific exception that legitimately means "not available",
and only around the setup call -- never around `yield`:

```python
@contextlib.contextmanager
def _gl_context():
    try:
        win, tex_id = _setup_gl_texture()  # setup only
    except (pyglet.NoSuchConfigException, GLContextError) as e:
        pytest.skip(f"GL unavailable: {e}")
    try:
        yield tex_id  # body exceptions propagate
    finally:
        _cleanup(win, tex_id)
```

The exception names in the example are illustrative -- `GLContextError`
is not a real pyglet class. Match real pyglet exception names by type, or
use the shared `is_gl_context_unavailable` helper in
`cuda_python_test_helpers.graphics`.

`GLException` is pyglet's generic GL-error class, raised after any GL call
that reports an error (`GL_INVALID_ENUM`, etc.). Do **not** include it in the
"GL unavailable" set -- it hides real bugs in GL allocation code as skips.

Platform-specific "library not loadable" manifestations (genuine "GL unavailable"):

- Linux without libGL/libEGL: `ImportError('Library "GL" not found.')` / `ImportError('Library "EGL" not found.')` from `pyglet/lib.py`.
- Windows without opengl32.dll: `FileNotFoundError` from `ctypes.windll.opengl32`; on Python 3.12+ `ctypes.LibraryLoader` re-raises `AttributeError("opengl32")`.

When a CUDA call's error means "feature refused by this driver" (e.g.
`CUDA_ERROR_OPERATING_SYSTEM` for CUDA-GL interop on WSL), skip at the call
site with a narrow catch on the specific error, not inside the GL helper --
see `_register_gl_buffer` / `_register_gl_image` in `tests/test_graphics.py`.

## `importorskip` is for optional dependencies only

`pytest.importorskip("X")` is correct when `X` is genuinely optional
(platform-gated binding, parametrized "test each available module"). It is
dead code when `X` is a declared test or runtime dependency: the skip then
fires only when the environment is broken, which is the case you want to fail
loudly, not hide. Use a bare top-level `import` for declared deps.

Before adding `importorskip`, check `cuda_core/pyproject.toml`'s `test`
and `test-cu*` groups and `cuda_core`'s `dependencies`. If the target is
listed, import it directly.

## Capability probes must not swallow real bugs

A probe function that answers "is feature X available?" by catching
`Exception` and returning `False` will report "not available" even when the
probed API failed for a real, unexpected reason -- silently enabling a skip
that hides the bug. Catch only the exception that genuinely means "not
available", and split the checks so each catch is narrow:

```python
def _is_nvfatbin_available():
    from cuda.bindings._internal.utils import FunctionNotFoundError
    from cuda.pathfinder import DynamicLibNotFoundError

    try:
        from cuda.bindings import nvfatbin
    except ImportError:
        return False
    try:
        nvfatbin.version()
    except (DynamicLibNotFoundError, FunctionNotFoundError):
        # libnvfatbin not loadable, or nvFatbinVersion symbol missing.
        return False
    return True
```

Catch only the exceptions that mean "not installed / not loadable".
A genuine API-status failure (e.g. `nvfatbin.nvFatbinError` from a
successfully loaded library) must propagate so a real bug is not hidden
as "unavailable".

For a probe that calls a CUDA API returning a `CUresult`, let `handle_return`
raise on any non-success result and classify only a successful bitmask
lacking the documented bit as `False`; other failures propagate so a real
driver bug is not hidden as "unsupported":

```python
@functools.cache
def supports_ipc_mempool(device_id):
    from cuda.bindings import driver

    handle_return(driver.cuInit(0))
    dev_id = int(getattr(device_id, "device_id", device_id))
    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES
    mask = handle_return(driver.cuDeviceGetAttribute(attr, dev_id))
    posix_fd = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    return (int(mask) & int(posix_fd)) != 0
```

Do not catch `ImportError` for a hard runtime dependency (e.g.
`cuda.bindings` for `cuda.core`) -- that is a broken environment and should
surface at collection time.

## Clean up partial setup on failure

If a setup step allocates a resource (GL object, window, file handle) and a later
step fails, clean up the partial resource before re-raising so it does not
leak. Wrap the allocation in `try/except` and delete the generated object in
the `except` before re-raising:

```python
def _allocate_gl_buffer(win, nbytes):
    from pyglet.gl import gl as _gl

    buf_id = _gl.GLuint(0)
    try:
        _gl.glGenBuffers(1, ctypes.byref(buf_id))
        _gl.glBindBuffer(_gl.GL_ARRAY_BUFFER, buf_id.value)
        _gl.glBufferData(_gl.GL_ARRAY_BUFFER, nbytes, None, _gl.GL_DYNAMIC_DRAW)
        return buf_id
    except Exception:
        if buf_id.value:
            with contextlib.suppress(Exception):
                _gl.glDeleteBuffers(1, ctypes.byref(buf_id))
        raise
```

Initialize handles to `None` before the protected region so the `finally`
cleanup does not `NameError` when allocation raises before returning a handle.
