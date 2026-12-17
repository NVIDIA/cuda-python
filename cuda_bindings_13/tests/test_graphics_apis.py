# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from cuda_python_test_helpers.graphics import gl_context

from cuda.bindings._v2 import runtime as cudart

pytestmark = pytest.mark.thread_unsafe(reason="pyglet/OpenGL context is process-global")


@pytest.mark.parametrize(
    "flags",
    [
        cudart.GraphicsRegisterFlags.NONE,
        cudart.GraphicsRegisterFlags.WRITE_DISCARD,
    ],
)
def test_cuda_gl_register_image_smoketest(flags):
    with gl_context() as (tex_id, tex_target):
        # gl_context() skips unless the GL context is on an NVIDIA GPU, so
        # registration must succeed here.
        resource = cudart.graphics_gl_register_image(tex_id, tex_target, flags)
        assert resource != 0

        cudart.graphics_unregister_resource(resource)


def test_cuda_register_image_invalid():
    """Exercise cudaGraphicsGLRegisterImage with dummy handle only using CUDA runtime API."""
    fake_gl_texture_id = 1
    fake_gl_target = 0x0DE1
    flags = cudart.GraphicsRegisterFlags.WRITE_DISCARD

    try:
        resource = cudart.graphics_gl_register_image(fake_gl_texture_id, fake_gl_target, flags)
    except cudart.CudaError as e:
        err_name = cudart.get_error_name(e.status)
        err_str = cudart.get_error_string(e.status)
    else:
        cudart.graphics_unregister_resource(resource)
        raise AssertionError("Expected error from invalid GL texture ID")
