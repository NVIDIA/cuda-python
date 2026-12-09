# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest

from cuda.pathfinder._dynamic_libs import load_nvidia_dynamic_lib as load_mod
from cuda.pathfinder._dynamic_libs import search_steps as steps_mod
from cuda.pathfinder._dynamic_libs.canary_probe import _resolve_system_loaded_abs_path_in_subprocess
from cuda.pathfinder._dynamic_libs.load_dl_common import DynamicLibNotFoundError, LoadedDL
from cuda.pathfinder._dynamic_libs.load_nvidia_dynamic_lib import _load_lib_no_cache
from cuda.pathfinder._dynamic_libs.search_platform import (
    find_lib_in_dir,
    linux_search_context,
    search_context,
    windows_search_context,
)
from cuda.pathfinder._dynamic_libs.search_steps import EARLY_FIND_STEPS, NotFound
from cuda.pathfinder._utils.platform_aware import current_platform

_MODULE = "cuda.pathfinder._dynamic_libs.load_nvidia_dynamic_lib"
_PROBE_MODULE = "cuda.pathfinder._dynamic_libs.canary_probe"
_STEPS_MODULE = "cuda.pathfinder._dynamic_libs.search_steps"


@pytest.fixture(autouse=True)
def _clear_canary_subprocess_probe_cache():
    _resolve_system_loaded_abs_path_in_subprocess.cache_clear()
    yield
    _resolve_system_loaded_abs_path_in_subprocess.cache_clear()


def _make_loaded_dl(path, found_via):
    return LoadedDL(path, False, 0xDEAD, found_via)


def _create_cupti_in_ctk(ctk_root):
    """Create a fake cupti lib in extras/CUPTI/lib64."""
    if current_platform().is_windows:
        cupti_dir = ctk_root / "extras" / "CUPTI" / "lib64"
        cupti_dir.mkdir(parents=True, exist_ok=True)
        cupti_lib = cupti_dir / "cupti64_2025.4.1.dll"
    else:
        cupti_dir = ctk_root / "extras" / "CUPTI" / "lib64"
        cupti_dir.mkdir(parents=True, exist_ok=True)
        cupti_lib = cupti_dir / "libcupti.so.13"
        # Create symlink like real CTK installations
        cupti_symlink = cupti_dir / "libcupti.so"
        cupti_symlink.symlink_to("libcupti.so.13")
    cupti_lib.write_bytes(b"fake")
    return cupti_lib


# ---------------------------------------------------------------------------
# cuDNN Windows ARM64 archive
# ---------------------------------------------------------------------------


@pytest.mark.agent_authored(model="gpt-5")
def test_cudnn_arm64_archive_layout_reaches_loader(tmp_path, mocker, monkeypatch):
    bin_dir = tmp_path / "bin" / "arm64"
    bin_dir.mkdir(parents=True)
    dll = bin_dir / "cudnn64_9.dll"
    dll.touch()
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("CUDNN_PATH", str(tmp_path))
    mocker.patch("cuda.pathfinder._dynamic_libs.search_platform.find_sub_dirs_all_sitepackages", return_value=[])
    mocker.patch("cuda.pathfinder._dynamic_libs.search_platform.windows_pe_matches_arch", return_value=True)

    desc = load_mod.LIB_DESCRIPTORS["cudnn"]
    ctx = windows_search_context(desc, "arm64")
    mocker.patch(f"{_MODULE}.search_context", return_value=ctx)
    mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)

    def _load_dependency(name):
        if name == "nvrtc":
            raise DynamicLibNotFoundError(name)
        return _make_loaded_dl(name, "dependency")

    load_dependency = mocker.patch(f"{_MODULE}.load_nvidia_dynamic_lib", side_effect=_load_dependency)
    mocker.patch.object(load_mod.LOADER, "load_with_system_search", return_value=None)
    load_with_abs_path = mocker.patch.object(
        load_mod.LOADER,
        "load_with_abs_path",
        side_effect=lambda _desc, path, via: _make_loaded_dl(path, via),
    )

    result = _load_lib_no_cache("cudnn")

    assert result == _make_loaded_dl(str(dll), "CUDNN_PATH")
    assert [call.args for call in load_dependency.call_args_list] == [("cublasLt",), ("nvrtc",)]
    load_with_abs_path.assert_called_once_with(desc, str(dll), "CUDNN_PATH")


# ---------------------------------------------------------------------------
# Conda tests
# Note: Site-packages and CTK are covered by real CI tests.
# Mock tests focus on Conda (not covered by real CI) and error paths.
# ---------------------------------------------------------------------------


def test_cupti_found_in_conda(tmp_path, mocker, monkeypatch):
    """Test finding cupti in conda environment."""
    if current_platform().is_windows:
        pytest.skip("Windows support for cupti not yet implemented")

    # Create conda structure
    conda_prefix = tmp_path / "conda_env"
    conda_lib_dir = conda_prefix / "lib"
    conda_lib_dir.mkdir(parents=True)
    cupti_lib = conda_lib_dir / "libcupti.so.13"
    cupti_lib.write_bytes(b"fake")

    # Mock conda discovery
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))

    # Disable site-packages search
    def _run_find_steps_without_site_packages(ctx, steps):
        if steps is EARLY_FIND_STEPS:
            # Skip site-packages, only run conda
            from cuda.pathfinder._dynamic_libs.search_steps import find_in_conda

            result = find_in_conda(ctx)
            return result
        return steps_mod.run_find_steps(ctx, steps)

    mocker.patch(f"{_MODULE}.run_find_steps", side_effect=_run_find_steps_without_site_packages)
    mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    mocker.patch(f"{_MODULE}.load_dependencies")
    mocker.patch.object(load_mod.LOADER, "load_with_system_search", return_value=None)
    mocker.patch(f"{_STEPS_MODULE}.get_cuda_path_or_home", return_value=None)
    mocker.patch(f"{_PROBE_MODULE}._resolve_system_loaded_abs_path_in_subprocess", return_value=None)
    mocker.patch.object(
        load_mod.LOADER,
        "load_with_abs_path",
        side_effect=lambda _desc, path, via: _make_loaded_dl(path, via),
    )

    result = _load_lib_no_cache("cupti")
    assert result.found_via == "conda"
    assert result.abs_path == str(cupti_lib)


# ---------------------------------------------------------------------------
# Error path tests
# ---------------------------------------------------------------------------


def test_cupti_not_found_raises_error(mocker):
    """Test that DynamicLibNotFoundError is raised when cupti is not found."""
    if current_platform().is_windows:
        pytest.skip("Windows support for cupti not yet implemented")

    # Make every search step miss
    def _run_find_steps_disabled(ctx, steps):
        return NotFound()

    mocker.patch(f"{_MODULE}.run_find_steps", side_effect=_run_find_steps_disabled)
    mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    mocker.patch(f"{_MODULE}.load_dependencies")
    mocker.patch.object(load_mod.LOADER, "load_with_system_search", return_value=None)
    mocker.patch(f"{_STEPS_MODULE}.get_cuda_path_or_home", return_value=None)
    mocker.patch(
        f"{_PROBE_MODULE}._resolve_system_loaded_abs_path_in_subprocess",
        return_value=None,
    )

    with pytest.raises(DynamicLibNotFoundError):
        _load_lib_no_cache("cupti")


# ---------------------------------------------------------------------------
# Search order tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preferred_source", ("site-packages", "conda", "system-search"))
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_cuda_path_is_a_fallback_to_environment_and_native_search(tmp_path, mocker, monkeypatch, preferred_source):
    desc = load_mod.LIB_DESCRIPTORS["cublas"]
    search_inputs = search_context(desc, current_platform())
    filename = desc.windows_dlls[0] if current_platform().is_windows else desc.linux_sonames[0]

    def create_library(root, relative_dir):
        path = root / relative_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    cuda_root = tmp_path / "toolkit"
    create_library(cuda_root, search_inputs.anchor_rel_dirs[0])
    mocker.patch(f"{_STEPS_MODULE}.get_cuda_path_or_home", return_value=str(cuda_root))

    conda_root = tmp_path / "conda"
    conda_anchor = Path(search_inputs.conda_anchor_point(str(conda_root)))
    conda_path = create_library(conda_anchor, search_inputs.anchor_rel_dirs[0])
    if preferred_source == "system-search":
        monkeypatch.delenv("CONDA_PREFIX", raising=False)
    else:
        monkeypatch.setenv("CONDA_PREFIX", str(conda_root))

    wheel_root = tmp_path / "wheels"
    wheel_path = create_library(wheel_root, search_inputs.site_packages_rel_dirs[0])

    def find_wheel_dirs(sub_dirs):
        directory = wheel_root.joinpath(*sub_dirs)
        return [str(directory)] if preferred_source == "site-packages" and directory.is_dir() else []

    mocker.patch(
        "cuda.pathfinder._dynamic_libs.search_platform.find_sub_dirs_all_sitepackages",
        side_effect=find_wheel_dirs,
    )
    mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    load_dependency = mocker.patch(f"{_MODULE}.load_nvidia_dynamic_lib")
    native_path = tmp_path / "native" / filename
    native_search = mocker.patch.object(
        load_mod.LOADER,
        "load_with_system_search",
        return_value=_make_loaded_dl(str(native_path), "system-search"),
    )

    def load_from_discovered_path(_desc, path, via):
        load_dependency.assert_called_once_with("cublasLt")
        return _make_loaded_dl(path, via)

    mocker.patch.object(load_mod.LOADER, "load_with_abs_path", side_effect=load_from_discovered_path)

    loaded = _load_lib_no_cache("cublas")

    expected_path = {"site-packages": wheel_path, "conda": conda_path, "system-search": native_path}[preferred_source]
    assert loaded.found_via == preferred_source
    assert loaded.abs_path == str(expected_path)
    if preferred_source != "system-search":
        native_search.assert_not_called()


def test_cupti_search_order_conda_before_cuda_home(tmp_path, mocker, monkeypatch):
    """Test that conda is searched before CUDA_HOME (CTK).

    This test is important because Conda is not covered by real CI tests,
    so we need to verify the search order between Conda and CTK.
    """
    if current_platform().is_windows:
        pytest.skip("Windows support for cupti not yet implemented")

    # Create both conda and CUDA_HOME structures
    conda_prefix = tmp_path / "conda_env"
    conda_lib_dir = conda_prefix / "lib"
    conda_lib_dir.mkdir(parents=True)
    conda_cupti_lib = conda_lib_dir / "libcupti.so.13"
    conda_cupti_lib.write_bytes(b"fake")

    ctk_root = tmp_path / "cuda-13.1"
    _create_cupti_in_ctk(ctk_root)

    # Mock discovery - disable site-packages, enable conda
    def _run_find_steps_without_site_packages(ctx, steps):
        if steps is EARLY_FIND_STEPS:
            # Skip site-packages, only run conda
            from cuda.pathfinder._dynamic_libs.search_steps import find_in_conda

            result = find_in_conda(ctx)
            return result
        return steps_mod.run_find_steps(ctx, steps)

    mocker.patch(f"{_MODULE}.run_find_steps", side_effect=_run_find_steps_without_site_packages)
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    mocker.patch(f"{_MODULE}.load_dependencies")
    mocker.patch.object(load_mod.LOADER, "load_with_system_search", return_value=None)
    mocker.patch(f"{_STEPS_MODULE}.get_cuda_path_or_home", return_value=str(ctk_root))
    mocker.patch.object(
        load_mod.LOADER,
        "load_with_abs_path",
        side_effect=lambda _desc, path, via: _make_loaded_dl(path, via),
    )

    result = _load_lib_no_cache("cupti")
    assert result.found_via == "conda"
    assert result.abs_path == str(conda_cupti_lib)


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_already_loaded_library_skips_the_disk_search_but_loads_dependencies(mocker):
    """An unreadable search location must not break a library that is already loaded."""
    desc = load_mod.LIB_DESCRIPTORS["cublas"]
    already_loaded = _make_loaded_dl("/opt/elsewhere/libcublas.so.13", "was-already-loaded-from-elsewhere")
    mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=already_loaded)
    load_dependencies = mocker.patch(f"{_MODULE}.load_dependencies")
    unreadable = mocker.patch(
        "cuda.pathfinder._dynamic_libs.search_platform.find_sub_dirs_all_sitepackages",
        side_effect=PermissionError("site-packages is not readable"),
    )

    assert _load_lib_no_cache("cublas") is already_loaded
    unreadable.assert_not_called()
    load_dependencies.assert_called_once_with(desc, load_mod.load_nvidia_dynamic_lib)


@pytest.mark.parametrize("find_succeeds", [True, False], ids=["wheel-found", "wheel-missed"])
@pytest.mark.agent_authored(model="gpt-6")
def test_library_loaded_during_early_search_reuses_existing_handle(tmp_path, mocker, find_succeeds):
    desc = load_mod.LIB_DESCRIPTORS["cublas"]
    filename = desc.windows_dlls[0] if current_platform().is_windows else desc.linux_sonames[0]
    already_loaded = LoadedDL(str(tmp_path / "external" / filename), True, 0xBEEF, "was-already-loaded-from-elsewhere")
    probe = mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    load_dependencies = mocker.patch(f"{_MODULE}.load_dependencies")
    calls = mocker.Mock()
    calls.attach_mock(probe, "probe")
    calls.attach_mock(load_dependencies, "load_dependencies")

    def discover(_ctx, steps):
        assert steps is EARLY_FIND_STEPS
        probe.return_value = already_loaded
        if find_succeeds:
            return steps_mod.FindResult(str(tmp_path / "wheel" / filename), "site-packages")
        return NotFound()

    mocker.patch(f"{_MODULE}.run_find_steps", side_effect=discover)
    load_wheel = mocker.patch.object(load_mod.LOADER, "load_with_abs_path")
    load_native = mocker.patch.object(load_mod.LOADER, "load_with_system_search")

    assert _load_lib_no_cache("cublas") is already_loaded
    load_wheel.assert_not_called()
    load_native.assert_not_called()
    assert calls.mock_calls == [
        mocker.call.probe(desc),
        mocker.call.probe(desc),
        mocker.call.load_dependencies(desc, load_mod.load_nvidia_dynamic_lib),
    ]


@pytest.mark.agent_authored(model="gpt-6")
def test_unloaded_library_search_failure_precedes_dependency_loading(mocker):
    probe = mocker.patch.object(load_mod.LOADER, "check_if_already_loaded_from_elsewhere", return_value=None)
    failure = PermissionError("site-packages is not readable")
    mocker.patch(f"{_MODULE}.run_find_steps", side_effect=failure)
    load_dependencies = mocker.patch(f"{_MODULE}.load_dependencies")

    with pytest.raises(PermissionError) as exc_info:
        _load_lib_no_cache("cublas")

    assert exc_info.value is failure
    probe.assert_called_once()
    load_dependencies.assert_not_called()


def _make_wheel_dir_unlistable(tmp_path, mocker):
    """Offer one wheel directory to the site-packages search and make listing it fail."""
    wheel_dir = tmp_path / "unreadable-wheel"
    wheel_dir.mkdir()
    real_listdir = os.listdir

    def listdir(path):
        if str(path) == str(wheel_dir):
            raise PermissionError(13, "Permission denied", str(wheel_dir))
        return real_listdir(path)

    mocker.patch(
        "cuda.pathfinder._dynamic_libs.search_platform.find_sub_dirs_all_sitepackages",
        return_value=[str(wheel_dir)],
    )
    mocker.patch("cuda.pathfinder._dynamic_libs.search_platform.os.listdir", side_effect=listdir)
    return wheel_dir


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_already_loaded_library_survives_unlistable_wheel_dir_of_optional_dependency(tmp_path, mocker, monkeypatch):
    """cudnn is loaded, its optional nvrtc is not, and nvrtc's wheel directory cannot be listed."""
    cudnn_loaded = _make_loaded_dl("/opt/elsewhere/libcudnn.so.9", "was-already-loaded-from-elsewhere")
    mocker.patch.object(
        load_mod.LOADER,
        "check_if_already_loaded_from_elsewhere",
        side_effect=lambda desc: cudnn_loaded if desc.name == "cudnn" else None,
    )
    wheel_dir = _make_wheel_dir_unlistable(tmp_path, mocker)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    mocker.patch.object(load_mod.LOADER, "load_with_system_search", return_value=None)
    mocker.patch(f"{_MODULE}.LATE_FIND_STEPS", ())
    mocker.patch(f"{_PROBE_MODULE}._resolve_system_loaded_abs_path_in_subprocess", return_value=None)
    load_with_abs_path = mocker.patch.object(load_mod.LOADER, "load_with_abs_path")
    nvrtc_errors = []

    def load_dependency(name):
        if name != "nvrtc":
            return _make_loaded_dl(name, "dependency")
        try:
            return _load_lib_no_cache("nvrtc")
        except Exception as exc:
            nvrtc_errors.append(exc)
            raise

    mocker.patch(f"{_MODULE}.load_nvidia_dynamic_lib", side_effect=load_dependency)

    assert _load_lib_no_cache("cudnn") is cudnn_loaded
    load_with_abs_path.assert_not_called()
    # The unlistable directory is reported in the suppressed not-found error, not hidden.
    (nvrtc_error,) = nvrtc_errors
    assert type(nvrtc_error) is DynamicLibNotFoundError
    assert f'listdir("{wheel_dir}"):' in str(nvrtc_error)
    assert "LISTDIR FAILED: PermissionError" in str(nvrtc_error)


@pytest.mark.parametrize(
    "make_context",
    (linux_search_context, lambda desc: windows_search_context(desc, "x64")),
    ids=("linux", "windows"),
)
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_find_lib_in_dir_reports_an_unlistable_directory_as_a_miss(tmp_path, mocker, make_context):
    wheel_dir = _make_wheel_dir_unlistable(tmp_path, mocker)
    ctx = make_context(load_mod.LIB_DESCRIPTORS["nvrtc"])

    missed = find_lib_in_dir(ctx, str(wheel_dir), "conda")

    assert not missed.found
    assert len(missed.error_messages) == 1
    assert missed.attachments[0] == f'  listdir("{wheel_dir}"):'
    assert missed.attachments[1].startswith("    LISTDIR FAILED: PermissionError")
