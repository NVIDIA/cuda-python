# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Currently these installations are only manually tested:

# ../toolshed/conda_create_for_pathfinder_testing.*

# wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
# sudo dpkg -i cuda-keyring_1.1-1_all.deb
# sudo apt update
# sudo apt install libnvshmem3-cuda-12 libnvshmem3-dev-cuda-12
# sudo apt install libnvshmem3-cuda-13 libnvshmem3-dev-cuda-13

import functools
import importlib.metadata
import os
import re
from pathlib import Path

import pytest
from conftest import skip_if_missing_libnvcudla_so
from local_helpers import IS_WINDOWS
from packaging.requirements import Requirement
from packaging.version import Version

import cuda.pathfinder._dynamic_libs.canary_probe as canary_probe_module
import cuda.pathfinder._headers.find_nvidia_headers as find_nvidia_headers_module
import cuda.pathfinder._headers.header_descriptor as header_descriptor_module
from cuda.pathfinder import LocatedHeaderDir, find_nvidia_header_directory, locate_nvidia_header_directory
from cuda.pathfinder._dynamic_libs.canary_probe import _resolve_system_loaded_abs_path_in_subprocess
from cuda.pathfinder._headers.header_descriptor import (
    HEADER_DESCRIPTORS,
    resolve_conda_anchor,
    system_install_dir_patterns,
)
from cuda.pathfinder._headers.supported_nvidia_headers import SUPPORTED_HEADERS_CTK
from cuda.pathfinder._utils.env_vars import get_cuda_path_or_home
from cuda.pathfinder._utils.glob_paths import glob_absolute
from cuda.pathfinder._utils.platform_aware import LINUX, WINDOWS_X64, current_platform

STRICTNESS = os.environ.get("CUDA_PATHFINDER_TEST_FIND_NVIDIA_HEADERS_STRICTNESS", "see_what_works")
assert STRICTNESS in ("see_what_works", "all_must_work")

_CTK_DESCRIPTORS = tuple(desc for desc in HEADER_DESCRIPTORS.values() if desc.packaged_with == "ctk")
_NON_CTK_DESCRIPTORS = tuple(desc for desc in HEADER_DESCRIPTORS.values() if desc.packaged_with == "other")
# Header basenames of the non-CTK libraries available on the current platform.
SUPPORTED_HEADERS_NON_CTK = {
    desc.name: desc.header_basename for desc in _NON_CTK_DESCRIPTORS if desc.on(current_platform()).ships
}

NON_CTK_IMPORTLIB_METADATA_DISTRIBUTIONS_NAMES = {
    "cudensitymat": r"^cudensitymat-.*$",
    "cudnn": r"^nvidia-cudnn-cu(?:12|13)$",
    "cupauliprop": r"^cupauliprop-.*$",
    "cusolverMp": r"^nvidia-cusolvermp-.*$",
    "cusparseLt": r"^nvidia-cusparselt-.*$",
    "cute": r"^nvidia-cutlass$",
    "cutensor": r"^cutensor-.*$",
    "cutensornet": r"^cutensornet-.*$",
    "custabilizer": r"^custabilizer-.*$",
    "custatevec": r"^custatevec-.*$",
    "cutlass": r"^nvidia-cutlass$",
    "mathdx": r"^nvidia-libmathdx-.*$",
    "nccl": r"^nvidia-nccl-.*$",
    "nvshmem": r"^nvidia-nvshmem-.*$",
}


def test_unknown_libname():
    with pytest.raises(RuntimeError, match=r"^UNKNOWN libname='unknown-libname'$"):
        find_nvidia_header_directory("unknown-libname")


def _located_hdr_dir_asserts(located_hdr_dir):
    assert isinstance(located_hdr_dir, LocatedHeaderDir)
    assert located_hdr_dir.found_via in (
        "site-packages",
        "conda",
        "CUDNN_PATH",
        "NCCL_HOME",
        "CUDA_PATH",
        "system-ctk-root",
        "supported_install_dir",
    )


def test_non_ctk_importlib_metadata_distributions_names():
    # Ensure the dict keys above stay in sync with the header descriptor catalog
    assert sorted(NON_CTK_IMPORTLIB_METADATA_DISTRIBUTIONS_NAMES) == sorted(
        desc.name for desc in _NON_CTK_DESCRIPTORS if desc.linux.ships or desc.windows.ships
    )


@pytest.mark.agent_authored(model="gpt-5")
def test_cudnn_and_nccl_header_metadata_matches_wheel_layouts():
    cudnn = HEADER_DESCRIPTORS["cudnn"]
    assert cudnn.header_basename == "cudnn.h"
    assert cudnn.site_packages_dirs == ("nvidia/cudnn/include",)
    assert cudnn.product_root_env_vars == ("CUDNN_PATH",)
    assert cudnn.linux.system_install_dirs == (
        "/usr/include",
        "/usr/local/include",
    )
    assert cudnn.windows.system_install_dirs == ("${ProgramFiles}/NVIDIA/CUDNN/v9.*/include",)
    assert cudnn.linux.use_multiarch_include_dir
    assert not cudnn.windows.use_multiarch_include_dir
    assert not cudnn.conda_targets_layout
    assert not cudnn.use_ctk_root_canary

    nccl = HEADER_DESCRIPTORS["nccl"]
    assert nccl.header_basename == "nccl.h"
    assert nccl.site_packages_dirs == ("nvidia/nccl/include",)
    assert not nccl.windows.ships
    assert nccl.anchor_include_rel_dirs == ("include", "build/include")
    assert nccl.product_root_env_vars == ("NCCL_HOME",)
    assert nccl.linux.system_install_dirs == ("/usr/include", "/usr/local/include")
    assert not nccl.conda_targets_layout
    assert not nccl.use_ctk_root_canary


@functools.cache
def have_distribution_for(libname: str) -> bool:
    pattern = re.compile(NON_CTK_IMPORTLIB_METADATA_DISTRIBUTIONS_NAMES[libname])
    return any(
        pattern.match(dist.metadata["Name"]) for dist in importlib.metadata.distributions() if "Name" in dist.metadata
    )


@pytest.mark.parametrize(
    ("distribution_name", "expected"),
    [
        ("nvidia-cudnn-cu12", True),
        ("nvidia-cudnn-cu13", True),
        ("nvidia-cudnn-frontend", False),
        ("nvidia-cudnn-jit-cu12", False),
        ("nvidia-cudnn-jit-cu13", False),
    ],
)
@pytest.mark.agent_authored(model="gpt-5")
def test_cudnn_distribution_pattern_only_matches_backend_wheels(distribution_name, expected):
    pattern = re.compile(NON_CTK_IMPORTLIB_METADATA_DISTRIBUTIONS_NAMES["cudnn"])

    assert bool(pattern.match(distribution_name)) is expected


@pytest.mark.parametrize(
    "requirement",
    ["nvidia-cudnn-cu12>=9,<10", "nvidia-cudnn-cu13>=9,<10"],
)
@pytest.mark.agent_authored(model="gpt-5")
def test_cudnn_test_dependencies_are_bounded_to_major_nine(requirement):
    pyproject_text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    parsed = Requirement(requirement)

    assert f'"{requirement}",' in pyproject_text
    assert Version("8.9") not in parsed.specifier
    assert Version("9.0") in parsed.specifier
    assert Version("9.24.0.43") in parsed.specifier
    assert Version("10.0") not in parsed.specifier


@pytest.fixture
def clear_locate_nvidia_header_cache():
    locate_nvidia_header_directory.cache_clear()
    _resolve_system_loaded_abs_path_in_subprocess.cache_clear()
    get_cuda_path_or_home.cache_clear()
    yield
    locate_nvidia_header_directory.cache_clear()
    _resolve_system_loaded_abs_path_in_subprocess.cache_clear()
    get_cuda_path_or_home.cache_clear()


def _create_ctk_header(ctk_root: Path, libname: str) -> str:
    """Create a fake CTK header file and return its directory."""
    header_basename = SUPPORTED_HEADERS_CTK[libname]
    if libname == "nvvm":
        header_dir = ctk_root / "nvvm" / "include"
    elif libname == "cccl":
        header_dir = ctk_root / "include" / "cccl"
    else:
        header_dir = ctk_root / "include"
    header_path = header_dir / header_basename
    header_path.parent.mkdir(parents=True, exist_ok=True)
    header_path.touch()
    return str(header_dir)


def _fake_cudart_canary_abs_path(ctk_root: Path) -> str:
    if IS_WINDOWS:
        return str(ctk_root / "bin" / "x64" / "cudart64_13.dll")
    return str(ctk_root / "lib64" / "libcudart.so.13")


@pytest.mark.parametrize(
    ("libname", "env_var", "include_rel_dir"),
    [
        ("cudnn", "CUDNN_PATH", "include"),
        ("nccl", "NCCL_HOME", "build/include"),
    ],
)
@pytest.mark.usefixtures("clear_locate_nvidia_header_cache")
@pytest.mark.agent_authored(model="gpt-5")
def test_locate_non_ctk_headers_uses_product_root(tmp_path, monkeypatch, mocker, libname, env_var, include_rel_dir):
    product_root = tmp_path / libname
    header_dir = product_root / include_rel_dir
    header_dir.mkdir(parents=True)
    (header_dir / HEADER_DESCRIPTORS[libname].header_basename).touch()

    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDNN_PATH", raising=False)
    monkeypatch.delenv("NCCL_HOME", raising=False)
    monkeypatch.setenv(env_var, str(product_root))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "unused-cuda-home"))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    mocker.patch.object(find_nvidia_headers_module, "find_sub_dirs_all_sitepackages", return_value=[])

    located_hdr_dir = locate_nvidia_header_directory(libname)

    assert located_hdr_dir is not None
    assert located_hdr_dir.abs_path == str(header_dir)
    assert located_hdr_dir.found_via == env_var


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink traversal")
@pytest.mark.parametrize("layout", ("direct", "symlink", "symlink-parent"))
@pytest.mark.usefixtures("clear_locate_nvidia_header_cache")
@pytest.mark.agent_authored(model="gpt-6")
def test_header_lookup_returns_resolved_path(tmp_path, monkeypatch, layout):
    sdk = tmp_path / "installed" / "sdk"
    (sdk / "leaf").mkdir(parents=True)
    header_dir = sdk / "include"
    header_dir.mkdir()
    header = header_dir / "cudnn.h"
    header.touch()

    monkeypatch.chdir(tmp_path)
    if layout == "direct":
        configured_root = Path("installed/sdk")
    else:
        target = sdk if layout == "symlink" else sdk / "leaf"
        Path("alias").symlink_to(target, target_is_directory=True)
        configured_root = Path("alias") if layout == "symlink" else Path("alias/..")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("CUDNN_PATH", str(configured_root))
    monkeypatch.setattr(find_nvidia_headers_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])

    located = locate_nvidia_header_directory("cudnn")

    assert located is not None
    assert located.found_via == "CUDNN_PATH"
    assert located.abs_path == str(header_dir.resolve())
    assert Path(located.abs_path, "cudnn.h").samefile(header)
    monkeypatch.chdir(tmp_path.parent)
    assert find_nvidia_header_directory("cudnn") == located.abs_path
    assert locate_nvidia_header_directory("cudnn") is located
    assert Path(find_nvidia_header_directory("cudnn"), "cudnn.h").samefile(header)


@pytest.mark.parametrize(
    ("libname", "system_pattern"),
    [
        ("cudnn", "/usr/include"),
        ("cudnn", "/usr/local/include"),
        ("nccl", "/usr/include"),
        ("nccl", "/usr/local/include"),
    ],
)
@pytest.mark.agent_authored(model="gpt-5")
def test_find_in_system_install_dirs_uses_native_linux_layouts(tmp_path, mocker, libname, system_pattern):
    header_dir = tmp_path / libname
    header_dir.mkdir()
    (header_dir / HEADER_DESCRIPTORS[libname].header_basename).touch()
    glob_mock = mocker.patch.object(
        find_nvidia_headers_module,
        "glob_absolute",
        side_effect=lambda pattern: [header_dir] if pattern == system_pattern else [],
    )

    located_hdr_dir = find_nvidia_headers_module.find_in_system_install_dirs(HEADER_DESCRIPTORS[libname], LINUX)

    assert located_hdr_dir is not None
    assert located_hdr_dir.abs_path == str(header_dir)
    assert located_hdr_dir.found_via == "supported_install_dir"
    assert any(call.args == (system_pattern,) for call in glob_mock.call_args_list)


@pytest.mark.agent_authored(model="gpt-5")
def test_find_in_system_install_dirs_uses_running_linux_multiarch(tmp_path, mocker):
    header_dir = tmp_path / "multiarch"
    header_dir.mkdir()
    (header_dir / "cudnn.h").touch()
    mocker.patch.object(header_descriptor_module.sysconfig, "get_config_var", return_value="x86_64-linux-gnu")
    expected_pattern = str(Path("/usr/include", "x86_64-linux-gnu"))
    glob_mock = mocker.patch.object(
        find_nvidia_headers_module,
        "glob_absolute",
        side_effect=lambda pattern: [header_dir] if pattern == expected_pattern else [],
    )

    located_hdr_dir = find_nvidia_headers_module.find_in_system_install_dirs(HEADER_DESCRIPTORS["cudnn"], LINUX)

    assert located_hdr_dir is not None
    assert located_hdr_dir.abs_path == str(header_dir)
    assert located_hdr_dir.found_via == "supported_install_dir"
    assert glob_mock.call_args_list[0].args == (expected_pattern,)


@pytest.mark.agent_authored(model="gpt-5")
def test_find_in_system_install_dirs_expands_program_files_and_prefers_newest_cudnn(tmp_path, monkeypatch):
    program_files = tmp_path / "Program Files"
    older_header_dir = program_files / "NVIDIA" / "CUDNN" / "v9.9" / "include"
    newer_header_dir = program_files / "NVIDIA" / "CUDNN" / "v9.10" / "include"
    for header_dir in (older_header_dir, newer_header_dir):
        header_dir.mkdir(parents=True)
        (header_dir / "cudnn.h").touch()
    monkeypatch.setenv("ProgramFiles", str(program_files))
    located_hdr_dir = find_nvidia_headers_module.find_in_system_install_dirs(HEADER_DESCRIPTORS["cudnn"], WINDOWS_X64)

    assert located_hdr_dir is not None
    assert located_hdr_dir.abs_path == str(newer_header_dir)
    assert located_hdr_dir.found_via == "supported_install_dir"


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_find_in_system_install_dirs_skips_patterns_with_unset_environment_variables(monkeypatch):
    monkeypatch.delenv("ProgramFiles", raising=False)

    assert find_nvidia_headers_module.find_in_system_install_dirs(HEADER_DESCRIPTORS["cudnn"], WINDOWS_X64) is None


@pytest.mark.parametrize("libname", SUPPORTED_HEADERS_NON_CTK)
def test_locate_non_ctk_headers(info_summary_append, libname):
    hdr_dir = find_nvidia_header_directory(libname)
    located_hdr_dir = locate_nvidia_header_directory(libname)
    assert hdr_dir is None if not located_hdr_dir else hdr_dir == located_hdr_dir.abs_path

    info_summary_append(f"{hdr_dir=!r}")
    if hdr_dir:
        _located_hdr_dir_asserts(located_hdr_dir)
        hdr_dir_path = Path(hdr_dir)
        assert hdr_dir_path.is_dir()
        assert (hdr_dir_path / SUPPORTED_HEADERS_NON_CTK[libname]).is_file()
    if have_distribution_for(libname):
        assert hdr_dir is not None
        assert located_hdr_dir.found_via == "site-packages"
    elif STRICTNESS == "all_must_work":
        assert hdr_dir is not None
        if located_hdr_dir.found_via in HEADER_DESCRIPTORS[libname].product_root_env_vars:
            assert Path(hdr_dir).is_relative_to(Path(os.environ[located_hdr_dir.found_via]).resolve())
        elif conda_prefix := os.environ.get("CONDA_PREFIX"):
            assert Path(hdr_dir).is_relative_to(Path(conda_prefix).resolve())
        else:
            inst_dirs = system_install_dir_patterns(HEADER_DESCRIPTORS[libname], current_platform())
            if inst_dirs:
                for inst_dir in inst_dirs:
                    globbed = glob_absolute(os.path.expandvars(inst_dir))
                    if Path(hdr_dir) in (path.resolve() for path in globbed):
                        break
                else:
                    raise RuntimeError(f"{hdr_dir=} does not match any {inst_dirs=}")


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_supported_headers_site_packages_ctk_consistency():
    available_somewhere = sorted(desc.name for desc in _CTK_DESCRIPTORS if desc.linux.ships or desc.windows.ships)
    assert available_somewhere == sorted(desc.name for desc in _CTK_DESCRIPTORS if desc.site_packages_dirs)


@pytest.mark.parametrize("libname", SUPPORTED_HEADERS_CTK.keys())
def test_locate_ctk_headers(info_summary_append, libname):
    hdr_dir = find_nvidia_header_directory(libname)
    located_hdr_dir = locate_nvidia_header_directory(libname)
    assert hdr_dir is None if not located_hdr_dir else hdr_dir == located_hdr_dir.abs_path

    info_summary_append(f"{hdr_dir=!r}")
    if hdr_dir:
        _located_hdr_dir_asserts(located_hdr_dir)
        hdr_dir_path = Path(hdr_dir)
        assert hdr_dir_path.is_dir()
        h_filename = SUPPORTED_HEADERS_CTK[libname]
        assert (hdr_dir_path / h_filename).is_file()
    if STRICTNESS == "all_must_work":
        if libname == "cudla":
            skip_if_missing_libnvcudla_so(libname, timeout=30)
        assert hdr_dir is not None


@pytest.mark.usefixtures("clear_locate_nvidia_header_cache")
def test_locate_ctk_headers_uses_canary_fallback_when_cuda_home_unset(tmp_path, monkeypatch, mocker):
    ctk_root = tmp_path / "cuda-system"
    expected_hdr_dir = _create_ctk_header(ctk_root, "cudart")

    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    mocker.patch.object(find_nvidia_headers_module, "find_sub_dirs_all_sitepackages", return_value=[])
    probe = mocker.patch.object(
        canary_probe_module,
        "_resolve_system_loaded_abs_path_in_subprocess",
        return_value=_fake_cudart_canary_abs_path(ctk_root),
    )

    located_hdr_dir = locate_nvidia_header_directory("cudart")

    assert located_hdr_dir is not None
    assert located_hdr_dir.abs_path == expected_hdr_dir
    assert located_hdr_dir.found_via == "system-ctk-root"
    probe.assert_called_once_with("cudart")


@pytest.mark.usefixtures("clear_locate_nvidia_header_cache")
def test_locate_ctk_headers_cuda_home_takes_priority_over_canary(tmp_path, monkeypatch, mocker):
    cuda_home = tmp_path / "cuda-home"
    expected_hdr_dir = _create_ctk_header(cuda_home, "cudart")
    canary_root = tmp_path / "cuda-system"
    _create_ctk_header(canary_root, "cudart")

    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("CUDA_HOME", str(cuda_home))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    mocker.patch.object(find_nvidia_headers_module, "find_sub_dirs_all_sitepackages", return_value=[])
    probe = mocker.patch.object(
        canary_probe_module,
        "_resolve_system_loaded_abs_path_in_subprocess",
        return_value=_fake_cudart_canary_abs_path(canary_root),
    )

    located_hdr_dir = locate_nvidia_header_directory("cudart")

    assert located_hdr_dir is not None
    assert located_hdr_dir.abs_path == expected_hdr_dir
    assert located_hdr_dir.found_via == "CUDA_PATH"
    probe.assert_not_called()


@pytest.mark.usefixtures("clear_locate_nvidia_header_cache")
def test_locate_ctk_headers_canary_miss_paths_are_non_fatal(monkeypatch, mocker):
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    mocker.patch.object(find_nvidia_headers_module, "find_sub_dirs_all_sitepackages", return_value=[])
    mocker.patch.object(
        canary_probe_module,
        "_resolve_system_loaded_abs_path_in_subprocess",
        return_value=None,
    )

    assert locate_nvidia_header_directory("cudart") is None
    assert find_nvidia_header_directory("cudart") is None


@pytest.mark.usefixtures("clear_locate_nvidia_header_cache")
def test_locate_ctk_headers_canary_probe_errors_are_not_masked(monkeypatch, mocker):
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    mocker.patch.object(find_nvidia_headers_module, "find_sub_dirs_all_sitepackages", return_value=[])
    mocker.patch.object(
        canary_probe_module,
        "_resolve_system_loaded_abs_path_in_subprocess",
        side_effect=RuntimeError("canary probe failed"),
    )

    with pytest.raises(RuntimeError, match="canary probe failed"):
        locate_nvidia_header_directory("cudart")
    with pytest.raises(RuntimeError, match="canary probe failed"):
        find_nvidia_header_directory("cudart")


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_locate_nvidia_header_directory_targets_the_current_platform(mocker):
    located = object()
    run = mocker.patch.object(find_nvidia_headers_module, "run_find_steps", return_value=located)
    locate_nvidia_header_directory.cache_clear()

    assert locate_nvidia_header_directory("cudart") is located
    run.assert_called_once_with(HEADER_DESCRIPTORS["cudart"], current_platform(), find_nvidia_headers_module.FIND_STEPS)
    locate_nvidia_header_directory.cache_clear()


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_header_that_does_not_ship_for_a_platform_has_no_platform_rules():
    desc = HEADER_DESCRIPTORS["nccl"]

    assert header_descriptor_module.platform_include_subdirs(desc, WINDOWS_X64) == ()
    assert system_install_dir_patterns(desc, WINDOWS_X64) == ()


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_include_subdirs_follow_the_platform():
    desc = HEADER_DESCRIPTORS["cccl"]

    assert header_descriptor_module.platform_include_subdirs(desc, LINUX) == ("cccl",)
    assert header_descriptor_module.platform_include_subdirs(desc, WINDOWS_X64) == (
        "targets/x64/cccl",
        "targets/x64",
        "cccl",
    )


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_find_in_conda_uses_the_library_directory_on_windows(tmp_path, monkeypatch):
    include_dir = tmp_path / "Library" / "include"
    include_dir.mkdir(parents=True)
    (include_dir / "cublas.h").touch()
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path))

    located = find_nvidia_headers_module.find_in_conda(HEADER_DESCRIPTORS["cublas"], WINDOWS_X64)

    assert located is not None
    assert located.abs_path == str(include_dir)
    assert located.found_via == "conda"
    assert find_nvidia_headers_module.find_in_conda(HEADER_DESCRIPTORS["cublas"], LINUX) is None


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_resolve_conda_anchor_ignores_hidden_targets_directories(tmp_path):
    # glob.glob skipped dot-prefixed directories; Path.glob does not.
    (tmp_path / "targets" / "x86_64-linux" / "include").mkdir(parents=True)
    (tmp_path / "targets" / ".backup" / "include").mkdir(parents=True)
    desc = HEADER_DESCRIPTORS["cudart"]
    assert desc.conda_targets_layout

    assert resolve_conda_anchor(desc, str(tmp_path), LINUX) == tmp_path / "targets" / "x86_64-linux"


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_resolve_conda_anchor_rejects_two_visible_targets(tmp_path):
    (tmp_path / "targets" / "x86_64-linux" / "include").mkdir(parents=True)
    (tmp_path / "targets" / "sbsa-linux" / "include").mkdir(parents=True)

    assert resolve_conda_anchor(HEADER_DESCRIPTORS["cudart"], str(tmp_path), LINUX) is None
