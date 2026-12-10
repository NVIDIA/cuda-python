# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from cuda_python_test_helpers.graphics import gl_context

from cuda.bindings import runtime as cudart

pytestmark = pytest.mark.thread_unsafe(reason="pyglet/OpenGL context is process-global")


@pytest.mark.parametrize(
    "flags",
    [
        cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsNone,
        cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard,
    ],
)
def test_cuda_gl_register_image_smoketest(flags):
    with gl_context() as (tex_id, tex_target):
        # gl_context() skips unless the GL context is on an NVIDIA GPU, so
        # registration must succeed here.
        err, resource = cudart.cudaGraphicsGLRegisterImage(tex_id, tex_target, flags)
        name = cudart.cudaGetErrorName(err)[1].decode()
        assert name == "cudaSuccess", f"cudaGraphicsGLRegisterImage returned {name}"
        assert int(resource) != 0

        (err,) = cudart.cudaGraphicsUnregisterResource(resource)
        name = cudart.cudaGetErrorName(err)[1].decode()
        assert name == "cudaSuccess", f"cudaGraphicsUnregisterResource returned {name}"


def test_cuda_register_image_invalid():
    """Exercise cudaGraphicsGLRegisterImage with dummy handle only using CUDA runtime API."""
    fake_gl_texture_id = 1
    fake_gl_target = 0x0DE1
    flags = cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard

    err, resource = cudart.cudaGraphicsGLRegisterImage(fake_gl_texture_id, fake_gl_target, flags)
    err_name = cudart.cudaGetErrorName(err)[1].decode()
    err_str = cudart.cudaGetErrorString(err)[1].decode()

    if err == 0:
        cudart.cudaGraphicsUnregisterResource(resource)
        raise AssertionError("Expected error from invalid GL texture ID")
