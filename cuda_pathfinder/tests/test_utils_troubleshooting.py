# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Not-found errors point to the troubleshooting page."""

import pytest

from cuda.pathfinder import BitcodeLibNotFoundError, DynamicLibNotFoundError, StaticLibNotFoundError
from cuda.pathfinder._dynamic_libs import load_nvidia_dynamic_lib as load_module
from cuda.pathfinder._dynamic_libs.lib_descriptor import LIB_DESCRIPTORS
from cuda.pathfinder._dynamic_libs.search_platform import NotFound, search_context
from cuda.pathfinder._static_libs import locate_file as locate_file_module
from cuda.pathfinder._utils.env_vars import get_cuda_path_or_home
from cuda.pathfinder._utils.platform_aware import LINUX
from cuda.pathfinder._utils.troubleshooting import TROUBLESHOOTING_URL, with_troubleshooting_hint

_HINT = "\nFor help, see https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/troubleshooting.html"


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_hint_is_one_last_line_with_the_public_url():
    assert _HINT.endswith(TROUBLESHOOTING_URL)
    assert with_troubleshooting_hint("first line\n  listing\n") == "first line\n  listing" + _HINT


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_dynamic_lib_not_found_error_ends_with_the_hint():
    ctx = search_context(LIB_DESCRIPTORS["cudart"], LINUX)

    with pytest.raises(DynamicLibNotFoundError) as exc_info:
        ctx.raise_not_found(NotFound(("No such file: libcudart.so.13",), ('  listdir("/some/dir"):',)))

    assert str(exc_info.value).endswith('  listdir("/some/dir"):' + _HINT)


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_driver_lib_not_found_error_ends_with_the_hint(mocker):
    mocker.patch.object(load_module.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    mocker.patch.object(load_module.LOADER, "load_with_system_search", return_value=None)

    with pytest.raises(DynamicLibNotFoundError) as exc_info:
        load_module._load_driver_lib_no_cache(LIB_DESCRIPTORS["cuda"])

    assert str(exc_info.value).endswith("Ensure the NVIDIA display driver is installed." + _HINT)


@pytest.mark.agent_authored(model="claude-fable-5-2")
@pytest.mark.parametrize("error_type", [StaticLibNotFoundError, BitcodeLibNotFoundError])
def test_static_and_bitcode_not_found_errors_end_with_the_hint(monkeypatch, error_type):
    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    get_cuda_path_or_home.cache_clear()

    try:
        with pytest.raises(error_type) as exc_info:
            locate_file_module.locate_file(
                "not_a_real_file.a",
                site_packages_dirs=("nvidia/not_real/lib",),
                conda_rel_paths=("lib",),
                ctk_rel_paths=("lib",),
                platform=LINUX,
                not_found_error=error_type,
            )
    finally:
        get_cuda_path_or_home.cache_clear()

    assert str(exc_info.value) == 'Failure finding "not_a_real_file.a": CUDA_HOME/CUDA_PATH not set' + _HINT
