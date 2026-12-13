# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest
from local_helpers import quote_for_shell

import cuda.pathfinder._static_libs.find_static_lib as find_static_lib_module
import cuda.pathfinder._static_libs.locate_file as locate_file_module
from cuda.pathfinder._static_libs.find_static_lib import (
    SUPPORTED_STATIC_LIBS,
    StaticLibNotFoundError,
    find_static_lib,
    locate_static_lib,
)
from cuda.pathfinder._utils.env_vars import get_cuda_path_or_home
from cuda.pathfinder._utils.platform_aware import LINUX, WINDOWS_ARM64, WINDOWS_X64, current_platform

STRICTNESS = os.environ.get("CUDA_PATHFINDER_TEST_FIND_NVIDIA_STATIC_LIB_STRICTNESS", "see_what_works")
assert STRICTNESS in ("see_what_works", "all_must_work")

CUDADEVRT_INFO = find_static_lib_module._STATIC_LIBS_INFO["cudadevrt"][current_platform()]
CUDADEVRT_FILENAME = current_platform().static_lib_filename_format.format(name="cudadevrt")


@pytest.fixture
def clear_find_static_lib_cache():
    find_static_lib_module.find_static_lib.cache_clear()
    get_cuda_path_or_home.cache_clear()
    yield
    find_static_lib_module.find_static_lib.cache_clear()
    get_cuda_path_or_home.cache_clear()


def _make_static_lib_file(dir_path: Path, filename: str) -> str:
    dir_path.mkdir(parents=True, exist_ok=True)
    file_path = dir_path / filename
    file_path.touch()
    return str(file_path)


def _conda_anchor(conda_prefix: Path) -> Path:
    return Path(current_platform().conda_root(str(conda_prefix)))


def _located_static_lib_asserts(located_static_lib):
    """Common assertions for a located static library."""
    assert located_static_lib is not None
    assert isinstance(located_static_lib.name, str)
    assert isinstance(located_static_lib.abs_path, str)
    assert isinstance(located_static_lib.filename, str)
    assert isinstance(located_static_lib.found_via, str)
    assert located_static_lib.found_via in ("site-packages", "conda", "CUDA_PATH")
    assert Path(located_static_lib.abs_path).is_file()


@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.parametrize("libname", SUPPORTED_STATIC_LIBS)
def test_locate_static_lib(info_summary_append, libname):
    try:
        located_lib = locate_static_lib(libname)
        lib_path = find_static_lib(libname)
    except StaticLibNotFoundError:
        if STRICTNESS == "all_must_work":
            raise
        info_summary_append(f"{libname}: not found")
        return

    info_summary_append(f"abs_path={quote_for_shell(lib_path)}")
    _located_static_lib_asserts(located_lib)
    assert Path(lib_path).is_file()
    assert lib_path == located_lib.abs_path
    assert located_lib.filename == current_platform().static_lib_filename_format.format(name=libname)


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_locate_static_lib_search_order(monkeypatch, tmp_path):
    filename = CUDADEVRT_FILENAME
    conda_rel_path = CUDADEVRT_INFO["conda_rel_paths"][0]

    site_pkg_rel = CUDADEVRT_INFO["site_packages_dirs"][0]
    site_packages_lib_dir = tmp_path / "site-packages" / Path(site_pkg_rel)
    site_packages_path = _make_static_lib_file(site_packages_lib_dir, filename)

    conda_prefix = tmp_path / "conda-prefix"
    conda_lib_dir = _conda_anchor(conda_prefix) / Path(conda_rel_path)
    conda_path = _make_static_lib_file(conda_lib_dir, filename)

    cuda_home = tmp_path / "cuda-home"
    ctk_rel_path = CUDADEVRT_INFO["ctk_rel_paths"][0]
    cuda_home_lib_dir = cuda_home / Path(ctk_rel_path)
    cuda_home_path = _make_static_lib_file(cuda_home_lib_dir, filename)

    monkeypatch.setattr(
        locate_file_module,
        "find_sub_dirs_all_sitepackages",
        lambda _sub_dir: [str(site_packages_lib_dir)],
    )
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    monkeypatch.setenv("CUDA_HOME", str(cuda_home))
    monkeypatch.delenv("CUDA_PATH", raising=False)

    located_lib = locate_static_lib("cudadevrt")
    assert located_lib.abs_path == site_packages_path
    assert located_lib.found_via == "site-packages"
    os.remove(site_packages_path)

    located_lib = locate_static_lib("cudadevrt")
    assert located_lib.abs_path == conda_path
    assert located_lib.found_via == "conda"
    os.remove(conda_path)

    located_lib = locate_static_lib("cudadevrt")
    assert located_lib.abs_path == cuda_home_path
    assert located_lib.found_via == "CUDA_PATH"


@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.parametrize("source", ("site-packages", "conda", "CUDA_PATH"))
@pytest.mark.agent_authored(model="gpt-6")
def test_locate_static_lib_returns_resolved_path_for_relative_root(monkeypatch, tmp_path, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    root = Path("relative-root")
    if source == "site-packages":
        lib_dir = root / Path(CUDADEVRT_INFO["site_packages_dirs"][0])
        monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [str(lib_dir)])
    else:
        monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
        if source == "conda":
            monkeypatch.setenv("CONDA_PREFIX", str(root))
            lib_dir = _conda_anchor(root) / Path(CUDADEVRT_INFO["conda_rel_paths"][0])
        else:
            monkeypatch.setenv("CUDA_HOME", str(root))
            lib_dir = root / Path(CUDADEVRT_INFO["ctk_rel_paths"][0])

    expected = (tmp_path / lib_dir / CUDADEVRT_FILENAME).resolve()
    expected.parent.mkdir(parents=True)
    expected.touch()
    located = locate_static_lib("cudadevrt")
    assert located.found_via == source
    assert located.abs_path == str(expected)
    assert find_static_lib("cudadevrt") == str(expected)

    monkeypatch.chdir(tmp_path.parent)
    assert Path(located.abs_path).is_file()
    assert Path(find_static_lib("cudadevrt")).is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink parent traversal")
@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="gpt-6")
def test_locate_static_lib_preserves_symlink_parent(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setenv("CUDA_HOME", "alias/..")
    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])

    real_root = tmp_path / "real"
    (real_root / "child").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(real_root / "child", target_is_directory=True)
    expected = real_root / Path(CUDADEVRT_INFO["ctk_rel_paths"][0]) / CUDADEVRT_FILENAME
    expected.parent.mkdir(parents=True)
    expected.touch()

    located = locate_static_lib("cudadevrt")
    assert located.abs_path == str(expected.resolve())
    cached = find_static_lib("cudadevrt")
    monkeypatch.chdir(tmp_path.parent)
    assert cached == str(expected.resolve())
    assert find_static_lib("cudadevrt") == cached


@pytest.mark.skipif(os.name == "nt", reason="Symlink creation requires privileges on Windows")
@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="gpt-6")
def test_locate_static_lib_resolves_symlinked_file(monkeypatch, tmp_path):
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
    root = tmp_path / "toolkit"
    monkeypatch.setenv("CUDA_HOME", str(root))
    info = CUDADEVRT_INFO
    target = tmp_path / "actual-library"
    target.touch()
    candidate = root / info["ctk_rel_paths"][0] / CUDADEVRT_FILENAME
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(target)

    located = locate_static_lib("cudadevrt")
    assert located.abs_path == str(target.resolve())
    assert located.filename == CUDADEVRT_FILENAME
    assert find_static_lib("cudadevrt") == located.abs_path


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_locate_static_lib_conda_rel_path_fallback(monkeypatch, tmp_path):
    filename = CUDADEVRT_FILENAME
    conda_rel_paths = CUDADEVRT_INFO["conda_rel_paths"]
    if len(conda_rel_paths) == 1:
        monkeypatch.setitem(CUDADEVRT_INFO, "conda_rel_paths", ("missing-first", conda_rel_paths[0]))
        conda_rel_paths = CUDADEVRT_INFO["conda_rel_paths"]

    conda_prefix = tmp_path / "conda-prefix"
    conda_lib_dir = _conda_anchor(conda_prefix) / Path(conda_rel_paths[1])
    conda_path = _make_static_lib_file(conda_lib_dir, filename)

    monkeypatch.setattr(
        locate_file_module,
        "find_sub_dirs_all_sitepackages",
        lambda _sub_dir: [],
    )
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    located_lib = locate_static_lib("cudadevrt")
    assert located_lib.abs_path == conda_path
    assert located_lib.found_via == "conda"


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_locate_static_lib_targets_the_current_platform(mocker):
    located = object()
    locate = mocker.patch.object(find_static_lib_module, "_locate_static_lib", return_value=located)

    assert locate_static_lib("cudadevrt") is located
    locate.assert_called_once_with("cudadevrt", current_platform())


@pytest.mark.parametrize(
    ("platform", "conda_rel_dir", "filename"),
    [
        (LINUX, Path("lib"), "libcudadevrt.a"),
        (WINDOWS_X64, Path("Library", "lib", "x64"), "cudadevrt.lib"),
        (WINDOWS_ARM64, Path("Library", "lib", "arm64"), "cudadevrt.lib"),
    ],
)
@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_locate_static_lib_searches_the_layout_of_the_platform_it_is_given(
    monkeypatch, tmp_path, platform, conda_rel_dir, filename
):
    conda_prefix = tmp_path / "conda-prefix"
    conda_path = _make_static_lib_file(conda_prefix / conda_rel_dir, filename)
    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    located_lib = find_static_lib_module._locate_static_lib("cudadevrt", platform)

    assert located_lib.abs_path == conda_path
    assert located_lib.filename == filename
    assert located_lib.found_via == "conda"


@pytest.mark.parametrize(
    ("platform", "conda_rel_dir", "filename"),
    [
        (LINUX, Path("lib"), "libcudart_static.a"),
        (WINDOWS_X64, Path("Library", "lib", "x64"), "cudart_static.lib"),
        (WINDOWS_ARM64, Path("Library", "lib", "arm64"), "cudart_static.lib"),
    ],
)
@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_locate_cudart_static_next_to_cudadevrt(monkeypatch, tmp_path, platform, conda_rel_dir, filename):
    conda_prefix = tmp_path / "conda-prefix"
    _make_static_lib_file(conda_prefix / conda_rel_dir, platform.static_lib_filename_format.format(name="cudadevrt"))
    conda_path = _make_static_lib_file(conda_prefix / conda_rel_dir, filename)
    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    located_lib = find_static_lib_module._locate_static_lib("cudart_static", platform)

    assert located_lib.name == "cudart_static"
    assert located_lib.abs_path == conda_path
    assert located_lib.filename == filename
    assert located_lib.found_via == "conda"


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        (LINUX, ("cudadevrt", "cudart_static", "cufft_static")),
        (WINDOWS_X64, ("cudadevrt", "cudart_static")),
        (WINDOWS_ARM64, ("cudadevrt", "cudart_static")),
    ],
)
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_supported_static_libs_follow_the_platform(platform, expected):
    assert find_static_lib_module._supported_static_libs(platform) == expected


@pytest.mark.parametrize("platform", [WINDOWS_X64, WINDOWS_ARM64])
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_locate_cufft_static_is_rejected_on_windows(platform):
    with pytest.raises(
        ValueError,
        match=r"^Static library 'cufft_static' is known but not available on Windows\. Supported: cudadevrt, cudart_static$",
    ):
        find_static_lib_module._locate_static_lib("cufft_static", platform)


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_unknown_static_lib_error_lists_the_names_of_the_target_platform():
    with pytest.raises(
        ValueError, match=r"^Unknown static library: 'not_a_real_lib'\. Supported: cudadevrt, cudart_static$"
    ):
        find_static_lib_module._locate_static_lib("not_a_real_lib", WINDOWS_X64)


@pytest.mark.parametrize("triple", ["x86_64-linux", "sbsa-linux", "ppc64le-linux"])
@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_locate_cufft_static_in_conda_targets_dir(monkeypatch, tmp_path, triple):
    conda_prefix = tmp_path / "conda-prefix"
    conda_path = _make_static_lib_file(conda_prefix / "targets" / triple / "lib", "libcufft_static.a")
    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    located_lib = find_static_lib_module._locate_static_lib("cufft_static", LINUX)

    assert located_lib.name == "cufft_static"
    assert located_lib.abs_path == conda_path
    assert located_lib.filename == "libcufft_static.a"
    assert located_lib.found_via == "conda"


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_find_static_lib_not_found_error_includes_cuda_home_directory_listing(monkeypatch, tmp_path):
    filename = CUDADEVRT_FILENAME
    ctk_rel_path = CUDADEVRT_INFO["ctk_rel_paths"][0]

    cuda_home = tmp_path / "cuda-home"
    lib_dir = cuda_home / Path(ctk_rel_path)
    lib_dir.mkdir(parents=True, exist_ok=True)
    extra_file = lib_dir / "README.txt"
    extra_file.write_text("placeholder", encoding="utf-8")

    monkeypatch.setattr(
        locate_file_module,
        "find_sub_dirs_all_sitepackages",
        lambda _sub_dir: [],
    )
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("CUDA_HOME", str(cuda_home))
    monkeypatch.delenv("CUDA_PATH", raising=False)

    with pytest.raises(StaticLibNotFoundError, match=rf'Failure finding "{filename}"') as exc_info:
        find_static_lib("cudadevrt")

    message = str(exc_info.value)
    expected_missing_file = lib_dir / filename
    assert f"No such file: {expected_missing_file}" in message
    assert f'listdir("{lib_dir}"):' in message
    assert "README.txt" in message


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_find_static_lib_not_found_error_without_cuda_home(monkeypatch):
    filename = CUDADEVRT_FILENAME

    monkeypatch.setattr(
        locate_file_module,
        "find_sub_dirs_all_sitepackages",
        lambda _sub_dir: [],
    )
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    with pytest.raises(
        StaticLibNotFoundError,
        match=rf'Failure finding "{filename}": CUDA_HOME/CUDA_PATH not set',
    ):
        find_static_lib("cudadevrt")


def test_find_static_lib_invalid_name():
    with pytest.raises(ValueError, match="Unknown static library"):
        find_static_lib_module.locate_static_lib("invalid")
