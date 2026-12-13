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

STRICTNESS = os.environ.get("CUDA_PATHFINDER_TEST_FIND_NVIDIA_STATIC_LIB_STRICTNESS", "see_what_works")
assert STRICTNESS in ("see_what_works", "all_must_work")

CUDADEVRT_INFO = find_static_lib_module._SUPPORTED_STATIC_LIBS_INFO["cudadevrt"]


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
    if find_static_lib_module.IS_WINDOWS:
        return conda_prefix / "Library"
    return conda_prefix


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
    assert located_lib.filename == find_static_lib_module._SUPPORTED_STATIC_LIBS_INFO[libname]["filename"]


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_locate_static_lib_search_order(monkeypatch, tmp_path):
    filename = CUDADEVRT_INFO["filename"]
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

    expected = (tmp_path / lib_dir / CUDADEVRT_INFO["filename"]).resolve()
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
    expected = real_root / Path(CUDADEVRT_INFO["ctk_rel_paths"][0]) / CUDADEVRT_INFO["filename"]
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
    candidate = root / info["ctk_rel_paths"][0] / info["filename"]
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(target)

    located = locate_static_lib("cudadevrt")
    assert located.abs_path == str(target.resolve())
    assert located.filename == info["filename"]
    assert find_static_lib("cudadevrt") == located.abs_path


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_locate_static_lib_conda_rel_path_fallback(monkeypatch, tmp_path):
    filename = CUDADEVRT_INFO["filename"]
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


@pytest.mark.parametrize(
    ("target_arch", "expected_ctk_dirs", "expected_conda_dirs", "expected_site_packages_dirs"),
    (
        (
            "x64",
            (os.path.join("lib", "x64"),),
            (os.path.join("lib", "x64"), "lib"),
            ("nvidia/cu13/lib/x64", "nvidia/cuda_runtime/lib/x64"),
        ),
        (
            "arm64",
            (os.path.join("lib", "arm64"),),
            (os.path.join("lib", "arm64"),),
            ("nvidia/cu13/lib/arm64",),
        ),
    ),
)
@pytest.mark.agent_authored(model="gpt-5.6")
def test_cudadevrt_windows_paths_follow_python_arch(
    monkeypatch,
    target_arch,
    expected_ctk_dirs,
    expected_conda_dirs,
    expected_site_packages_dirs,
):
    monkeypatch.setattr(find_static_lib_module, "IS_WINDOWS", True)
    monkeypatch.setattr(find_static_lib_module, "windows_python_arch", lambda: target_arch)

    info = find_static_lib_module._cuda_runtime_static_lib_info("cudadevrt")

    assert info["filename"] == "cudadevrt.lib"
    assert info["ctk_rel_paths"] == expected_ctk_dirs
    assert info["conda_rel_paths"] == expected_conda_dirs
    assert info["site_packages_dirs"] == expected_site_packages_dirs


@pytest.mark.parametrize(
    ("is_windows", "expected_filename"),
    ((False, "libcudart_static.a"), (True, "cudart_static.lib")),
)
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_cudart_static_shares_cudadevrt_layout(monkeypatch, is_windows, expected_filename):
    monkeypatch.setattr(find_static_lib_module, "IS_WINDOWS", is_windows)
    monkeypatch.setattr(find_static_lib_module, "windows_python_arch", lambda: "x64")

    cudart_static = find_static_lib_module._cuda_runtime_static_lib_info("cudart_static")
    cudadevrt = find_static_lib_module._cuda_runtime_static_lib_info("cudadevrt")

    assert cudart_static["filename"] == expected_filename
    for key in ("ctk_rel_paths", "conda_rel_paths", "site_packages_dirs"):
        assert cudart_static[key] == cudadevrt[key]


@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_locate_cudart_static_in_site_packages(monkeypatch, tmp_path):
    info = find_static_lib_module._SUPPORTED_STATIC_LIBS_INFO["cudart_static"]
    lib_dir = tmp_path / "site-packages" / Path(info["site_packages_dirs"][0])
    expected_path = _make_static_lib_file(lib_dir, info["filename"])

    monkeypatch.setattr(
        locate_file_module,
        "find_sub_dirs_all_sitepackages",
        lambda _sub_dir: [str(lib_dir)],
    )

    located_lib = locate_static_lib("cudart_static")
    assert located_lib.name == "cudart_static"
    assert located_lib.abs_path == expected_path
    assert located_lib.found_via == "site-packages"
    assert find_static_lib("cudart_static") == expected_path


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_cufft_static_is_linux_only():
    assert ("cufft_static" in SUPPORTED_STATIC_LIBS) == (os.name != "nt")


@pytest.mark.parametrize(
    ("machine", "expected_conda_dir"),
    (("x86_64", "targets/x86_64-linux/lib"), ("aarch64", "targets/sbsa-linux/lib")),
)
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_cufft_static_conda_dir_follows_machine(monkeypatch, machine, expected_conda_dir):
    monkeypatch.setattr(find_static_lib_module.platform, "machine", lambda: machine)

    info = find_static_lib_module._cufft_static_info()

    assert info["filename"] == "libcufft_static.a"
    assert info["ctk_rel_paths"] == ("lib64", "lib")
    assert info["conda_rel_paths"] == (expected_conda_dir,)
    assert info["site_packages_dirs"] == ()


@pytest.mark.skipif(os.name == "nt", reason="cufft_static is Linux-only")
@pytest.mark.usefixtures("clear_find_static_lib_cache")
@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_locate_cufft_static_in_conda_targets_dir(monkeypatch, tmp_path):
    info = find_static_lib_module._SUPPORTED_STATIC_LIBS_INFO["cufft_static"]
    conda_prefix = tmp_path / "conda-prefix"
    expected_path = _make_static_lib_file(conda_prefix / Path(info["conda_rel_paths"][0]), info["filename"])

    monkeypatch.setattr(locate_file_module, "find_sub_dirs_all_sitepackages", lambda _sub_dir: [])
    monkeypatch.setenv("CONDA_PREFIX", str(conda_prefix))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    located_lib = locate_static_lib("cufft_static")
    assert located_lib.name == "cufft_static"
    assert located_lib.abs_path == expected_path
    assert located_lib.found_via == "conda"
    assert find_static_lib("cufft_static") == expected_path


@pytest.mark.usefixtures("clear_find_static_lib_cache")
def test_find_static_lib_not_found_error_includes_cuda_home_directory_listing(monkeypatch, tmp_path):
    filename = CUDADEVRT_INFO["filename"]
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
    filename = CUDADEVRT_INFO["filename"]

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
