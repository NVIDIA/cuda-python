# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared GL helpers for graphics interop tests.

Both ``cuda_core`` and ``cuda_bindings`` graphics tests need to skip
when the GL backend cannot be made current, and that decision must not
hide real bugs in the tests' own GL allocation code. This module owns the
shared predicate so the two test suites stay in sync.

This module intentionally does **not** import ``pyglet`` at module load time:
importing ``pyglet.gl`` / ``pyglet.window`` triggers pyglet's shadow-window
creation, which fails on headless machines before the test has had a chance to
set ``pyglet.options["headless"]``. For the same reason,
``select_headless_egl_device_for_cuda`` must not import ``pyglet.gl``: that
import creates the shadow window, and in headless mode the shadow window opens
the EGL display on ``pyglet.options["headless_device"]`` before the caller has
had a chance to set it.

``pytest`` is also imported only by the helpers that skip, because the
``cuda_core`` samples import this module outside of pytest.
"""

import contextlib
import ctypes
import ctypes.util
import os
import sys


def _is_pyglet_missing_function_exception(exc: BaseException) -> bool:
    """True for ``pyglet.gl.lib.MissingFunctionException``.

    Matched by name, like ``is_gl_context_unavailable``, so that the check does
    not import ``pyglet.gl``.
    """
    exc_type = type(exc)
    return exc_type.__module__.startswith("pyglet") and exc_type.__name__ == "MissingFunctionException"


def select_headless_egl_device_for_cuda(cuda_device_ordinal: int) -> int | None:
    """Return the pyglet ``headless_device`` index matching *cuda_device_ordinal*.

    ``CUDA_VISIBLE_DEVICES`` reorders CUDA's device enumeration but has no
    effect on EGL's, so on headless multi-GPU systems EGL platform device
    ``N`` does not necessarily correspond to CUDA device ``N`` (the CUDA
    Programming Guide notes ``CUDA_VISIBLE_DEVICES`` does not select the
    default EGL device). The ``EGL_NV_device_cuda``
    extension (``eglQueryDeviceAttribEXT`` with ``EGL_CUDA_DEVICE_NV``)
    reports the CUDA ordinal each EGL device corresponds to, so it can be
    used to pick the EGL device that matches the CUDA device already
    selected via ``cuda.core``.

    Must be called after ``pyglet.options["headless"]`` is set and before a
    headless GL context is created. Returns ``None`` if the extension is
    unavailable or no EGL device reports *cuda_device_ordinal*; the caller
    should then fall back to pyglet's default (device 0).
    """
    egl_cuda_device_nv = 0x323A

    from pyglet.libs.egl import egl, eglext
    from pyglet.libs.egl.lib import link_EGL

    egl_query_device_attrib_ext = link_EGL(
        "eglQueryDeviceAttribEXT",
        egl.EGLBoolean,
        [eglext.EGLDeviceEXT, egl.EGLint, ctypes.POINTER(ctypes.c_ssize_t)],
    )

    # link_EGL returns a stub for an unresolvable entry point that raises
    # pyglet.gl.lib.MissingFunctionException when called, so that is the only
    # "extension not available" signal. Anything else is a real bug and must
    # propagate. The exception is matched by name: importing pyglet.gl here
    # would create the shadow window on EGL device 0 before the caller has set
    # pyglet.options["headless_device"] (see the module docstring).
    try:
        num_devices = egl.EGLint()
        if not eglext.eglQueryDevicesEXT(0, None, ctypes.byref(num_devices)) or num_devices.value <= 0:
            return None

        devices = (eglext.EGLDeviceEXT * num_devices.value)()
        if not eglext.eglQueryDevicesEXT(num_devices.value, devices, ctypes.byref(num_devices)):
            return None

        for index in range(num_devices.value):
            queried_ordinal = ctypes.c_ssize_t(-1)
            found = egl_query_device_attrib_ext(devices[index], egl_cuda_device_nv, ctypes.byref(queried_ordinal))
            if found and queried_ordinal.value == cuda_device_ordinal:
                return index
    except Exception as exc:
        if _is_pyglet_missing_function_exception(exc):
            return None
        raise

    return None


def open_gl_window():
    """Open a hidden window after the caller has configured pyglet.

    In headless mode, initialize pyglet's headless GL backend and return None.
    If window construction fails, clean up any partially-created windows and
    restore the GL context that was current before the attempt.
    """
    import pyglet

    if not pyglet.options.get("headless"):
        from pyglet import gl

        config = gl.Config(double_buffer=False)
        previous_context = gl.current_context
        previous_windows = set(pyglet.app.windows)
        try:
            win = pyglet.window.Window(visible=False, config=config)
        except Exception:
            for window in set(pyglet.app.windows) - previous_windows:
                with contextlib.suppress(Exception):
                    window.close()
            if previous_context is not None:
                with contextlib.suppress(Exception):
                    previous_context.set_current()
            raise
        try:
            win.switch_to()
        except Exception:
            with contextlib.suppress(Exception):
                win.close()
            raise
        return win

    from pyglet.gl import headless  # noqa: F401

    return None


def tcc_skip_reason() -> str | None:
    """Return a skip reason if the current CUDA device uses the TCC driver model, else None.

    TCC (Tesla Compute Cluster) is a Windows compute-only driver model with no
    OpenGL support, so CUDA-GL interop is unavailable on a TCC device. The
    check queries the currently-selected device via the CUDA runtime API
    (``cuda.bindings``) rather than ``cuda.core``, so both the ``cuda_core``
    and ``cuda_bindings`` graphics tests can share it without the latter
    taking a ``cuda.core`` dependency.

    Runtime query failures (e.g. no CUDA device) propagate rather than being
    masked as a skip, so a real environment problem surfaces instead of being
    hidden behind a skipped test.
    """
    from cuda.bindings import runtime as cudart

    err, device = cudart.cudaGetDevice()
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGetDevice failed: {cudart.cudaGetErrorString(err)[1].decode()!r}")
    err, is_tcc = cudart.cudaDeviceGetAttribute(cudart.cudaDeviceAttr.cudaDevAttrTccDriver, device)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"cudaDeviceGetAttribute(cudaDevAttrTccDriver) failed: {cudart.cudaGetErrorString(err)[1].decode()!r}"
        )
    if is_tcc:
        return "Device is in TCC mode; TCC does not support OpenGL, so CUDA-GL interop is unavailable."
    return None


def gl_context_not_on_nvidia_gpu_reason() -> str | None:
    """Return a skip reason if the current GL context is not on an NVIDIA GPU, else None.

    CUDA-GL interop requires the GL context to be rendered by an NVIDIA GPU.
    When the context is created on a GPU from another vendor (e.g. on
    multi-vendor GPU systems), `cuGraphicsGLRegister*` fails with
    `CUDA_ERROR_UNKNOWN`, which is indistinguishable from a real failure at
    the call site. Caller must have a current GL context.
    """
    from pyglet.gl import gl

    def _get_string(name):
        value = gl.glGetString(name)
        return ctypes.cast(value, ctypes.c_char_p).value.decode(errors="replace") if value else ""

    vendor = _get_string(gl.GL_VENDOR)
    if "NVIDIA" in vendor:
        return None
    renderer = _get_string(gl.GL_RENDERER)
    return (
        f"GL context is not on an NVIDIA GPU (GL_VENDOR={vendor!r}, GL_RENDERER={renderer!r}); "
        "CUDA-GL interop requires one."
    )


_GL_CONTEXT_UNAVAILABLE_EXC_NAMES = frozenset(
    {
        "NoSuchDisplayException",
        "NoSuchConfigException",
        "NoSuchScreenModeException",
        "WindowException",
        "ContextException",
        # Pyglet's headless display raises MissingFunctionException when libEGL
        # exists but eglQueryDevicesEXT / eglGetPlatformDisplayEXT entry points do not.
        "MissingFunctionException",
    }
)

# pyglet raises these from pyglet/lib.py when libGL/libEGL cannot be loaded.
_PYGLET_GL_LIBRARY_IMPORT_ERRORS = frozenset(
    {
        'Library "GL" not found.',
        'Library "EGL" not found.',
    }
)


def is_gl_context_unavailable(exc: BaseException) -> bool:
    """Return True if *exc* means "no GL context could be created".

    Returns False for any other exception, so a real bug in the caller's
    own GL allocation code (e.g. a ``GLException`` from an invalid-enum GL
    call, a ``TypeError`` from wrong argument types) propagates and
    fails the test rather than being hidden as a skip.
    """
    exc_type = type(exc)
    if exc_type.__module__.startswith("pyglet") and exc_type.__name__ in _GL_CONTEXT_UNAVAILABLE_EXC_NAMES:
        return True

    # Windows CI runners may lack opengl32.dll; pyglet's WGL backend raises
    # FileNotFoundError from ctypes.windll.opengl32. On newer Python
    # (3.12+) ctypes.LibraryLoader catches that and re-raises
    # AttributeError(dll_name). Match narrowly on the dll name so a
    # different FileNotFoundError or AttributeError from our own code
    # does not match.
    if isinstance(exc, (FileNotFoundError, AttributeError)) and "opengl32" in str(exc):
        return True

    # Linux without libGL/libEGL: pyglet raises ImportError with the
    # exact messages above from pyglet/lib.py. A different ImportError
    # from our own code does not match.
    return isinstance(exc, ImportError) and str(exc) in _PYGLET_GL_LIBRARY_IMPORT_ERRORS


def configure_pyglet_headless() -> None:
    """On headless Linux: enable EGL mode, matched to CUDA device 0, or skip if EGL is absent."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        import pyglet
        import pytest

        if ctypes.util.find_library("EGL") is None:
            pytest.skip("No DISPLAY and no EGL runtime available for headless context.")
        pyglet.options["headless"] = True

        # CUDA_VISIBLE_DEVICES does not reorder EGL's device enumeration, so on
        # headless multi-GPU systems EGL device 0 may not be the physical GPU
        # behind CUDA device 0, which these tests register against. Pick the
        # EGL device that the driver reports as corresponding to it.
        egl_device = select_headless_egl_device_for_cuda(0)
        if egl_device is not None:
            pyglet.options["headless_device"] = egl_device


def allocate_gl_texture():
    """Allocate a 2-D RGBA8 texture. Caller must have a current GL context.

    Deletes the generated texture if a later GL call fails, so a partial
    resource does not leak.
    """
    from pyglet.gl import gl as _gl

    tex_id = _gl.GLuint(0)
    try:
        _gl.glGenTextures(1, ctypes.byref(tex_id))
        target = _gl.GL_TEXTURE_2D
        _gl.glBindTexture(target, tex_id.value)
        _gl.glTexParameteri(target, _gl.GL_TEXTURE_MIN_FILTER, _gl.GL_NEAREST)
        _gl.glTexParameteri(target, _gl.GL_TEXTURE_MAG_FILTER, _gl.GL_NEAREST)
        width, height = 16, 16
        _gl.glTexImage2D(target, 0, _gl.GL_RGBA8, width, height, 0, _gl.GL_RGBA, _gl.GL_UNSIGNED_BYTE, None)
        return tex_id, target
    except Exception:
        if tex_id.value:
            with contextlib.suppress(Exception):
                _gl.glDeleteTextures(1, ctypes.byref(tex_id))
        raise


@contextlib.contextmanager
def gl_context():
    """Yield ``(tex_id, tex_target)`` with a current GL context, or skip if GL is unavailable."""
    import pytest

    if reason := tcc_skip_reason():
        pytest.skip(reason)
    configure_pyglet_headless()

    try:
        win = open_gl_window()
    except Exception as e:
        if is_gl_context_unavailable(e):
            pytest.skip(f"Could not create GL context: {type(e).__name__}: {e}")
        raise

    tex_id = None
    try:
        if reason := gl_context_not_on_nvidia_gpu_reason():
            pytest.skip(reason)
        tex_id, target = allocate_gl_texture()
        yield int(tex_id.value), int(target)
    finally:
        if tex_id is not None:
            with contextlib.suppress(Exception):
                from pyglet.gl import gl as _gl

                if tex_id.value:
                    _gl.glDeleteTextures(1, ctypes.byref(tex_id))
        with contextlib.suppress(Exception):
            if win is not None:
                win.close()
