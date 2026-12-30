# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural invariant tests for the authored descriptor catalog.

These verify properties that should always hold for any valid catalog
entry, rather than comparing the catalog against itself.
"""

from __future__ import annotations

import re

import pytest

from cuda.pathfinder._dynamic_libs.descriptor_catalog import DESCRIPTOR_CATALOG, DescriptorSpec, WindowsSearchDirs

_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VALID_PACKAGED_WITH_VALUES = {"ctk", "other", "driver"}
_VALID_WINDOWS_ARCHES = ("x64", "arm64")
_CATALOG_BY_NAME = {spec.name: spec for spec in DESCRIPTOR_CATALOG}


def test_catalog_names_are_unique():
    names = [spec.name for spec in DESCRIPTOR_CATALOG]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_name_is_valid_identifier(spec: DescriptorSpec):
    assert _VALID_NAME_RE.match(spec.name), f"{spec.name!r} is not a valid Python identifier"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_packaged_with_is_valid(spec: DescriptorSpec):
    assert spec.packaged_with in _VALID_PACKAGED_WITH_VALUES


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_has_at_least_one_soname_or_dll(spec: DescriptorSpec):
    assert spec.linux.sonames or spec.windows.dlls, f"{spec.name} has no sonames or DLLs"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_platform_load_flags_require_that_platform_filenames(spec: DescriptorSpec):
    assert not spec.requires_add_dll_directory or spec.windows.dlls
    assert not spec.requires_rtld_deepbind or spec.linux.sonames


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_dependencies_reference_existing_entries(spec: DescriptorSpec):
    for dep in spec.dependencies:
        assert dep in _CATALOG_BY_NAME, f"{spec.name} depends on unknown library {dep!r}"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_no_self_dependency(spec: DescriptorSpec):
    assert spec.name not in spec.dependencies, f"{spec.name} lists itself as a dependency"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="gpt-5")
def test_optional_dependencies_reference_existing_entries(spec: DescriptorSpec):
    for dep in spec.optional_dependencies:
        assert dep in _CATALOG_BY_NAME, f"{spec.name} optionally depends on unknown library {dep!r}"
        assert dep != spec.name, f"{spec.name} lists itself as an optional dependency"
        assert dep not in spec.dependencies, f"{spec.name} lists {dep!r} as both required and optional"


@pytest.mark.parametrize(
    "spec",
    [s for s in DESCRIPTOR_CATALOG if s.packaged_with == "driver"],
    ids=lambda s: s.name,
)
def test_driver_libs_have_no_site_packages(spec: DescriptorSpec):
    """Driver libs are system-search-only; site-packages paths would be unused."""
    assert not spec.linux.site_packages, f"driver lib {spec.name} has Linux site_packages"
    assert spec.windows.site_packages == WindowsSearchDirs(), f"driver lib {spec.name} has Windows site_packages"


@pytest.mark.parametrize(
    "spec",
    [s for s in DESCRIPTOR_CATALOG if s.packaged_with == "driver"],
    ids=lambda s: s.name,
)
def test_driver_libs_have_no_dependencies(spec: DescriptorSpec):
    """Driver libs skip the full cascade and shouldn't declare deps."""
    assert not spec.dependencies, f"driver lib {spec.name} has dependencies"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_linux_sonames_look_like_sonames(spec: DescriptorSpec):
    for soname in spec.linux.sonames:
        assert soname.startswith("lib"), f"Unexpected Linux soname format: {soname}"
        assert ".so" in soname, f"Unexpected Linux soname format: {soname}"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_library_filenames_are_unique_per_platform(spec: DescriptorSpec):
    assert len(spec.linux.sonames) == len(set(spec.linux.sonames))
    assert len(spec.windows.dlls) == len({dll.casefold() for dll in spec.windows.dlls})


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_windows_dlls_look_like_dlls(spec: DescriptorSpec):
    for dll in spec.windows.dlls:
        assert dll.endswith(".dll"), f"Unexpected Windows DLL format: {dll}"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="gpt-5")
def test_windows_arches_are_explicit_and_canonical(spec: DescriptorSpec):
    expected = tuple(arch for arch in _VALID_WINDOWS_ARCHES if arch in spec.windows.arches)
    assert spec.windows.arches == expected
    assert bool(spec.windows.arches) == bool(spec.windows.dlls)


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="gpt-5")
def test_windows_search_dirs_do_not_include_unsupported_arches(spec: DescriptorSpec):
    if not spec.windows.dlls:
        return
    for arch in _VALID_WINDOWS_ARCHES:
        if arch not in spec.windows.arches:
            assert not spec.windows.site_packages.for_arch(arch)
            assert not spec.windows.anchor_rel_dirs.for_arch(arch)
            assert not spec.windows.install_root_env_rel_dirs.for_arch(arch)
            assert not spec.windows.program_files_root_globs.for_arch(arch)


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="gpt-5")
def test_windows_install_root_env_metadata_is_complete(spec: DescriptorSpec):
    has_env_vars = bool(spec.windows.install_root_env_vars)
    has_rel_dirs = any(spec.windows.install_root_env_rel_dirs.for_arch(arch) for arch in _VALID_WINDOWS_ARCHES)

    assert has_env_vars == has_rel_dirs, f"{spec.name} must define both installation-root env vars and relative dirs"
    if has_env_vars:
        for arch in spec.windows.arches:
            assert spec.windows.install_root_env_rel_dirs.for_arch(arch), (
                f"{spec.name} exposes installation-root env vars without {arch} relative dirs"
            )


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_linux_install_root_env_metadata_is_complete(spec: DescriptorSpec):
    has_env_vars = bool(spec.linux.install_root_env_vars)
    has_rel_dirs = bool(spec.linux.install_root_env_rel_dirs)

    assert has_env_vars == has_rel_dirs, f"{spec.name} must define both Linux installation-root env vars and dirs"


@pytest.mark.agent_authored(model="gpt-5")
def test_cusparselt_windows_metadata_matches_wheel_layouts():
    spec = _CATALOG_BY_NAME["cusparseLt"]
    assert spec.windows.arches == ("x64", "arm64")
    assert spec.windows.site_packages == WindowsSearchDirs(
        x64=("nvidia/cu13/bin/x64", "nvidia/cusparselt/bin"),
        arm64=("nvidia/cu13/bin/arm64",),
    )


@pytest.mark.agent_authored(model="gpt-5")
def test_cudnn_metadata_matches_supported_layouts():
    spec = _CATALOG_BY_NAME["cudnn"]
    assert spec.packaged_with == "other"
    assert spec.linux.sonames == ("libcudnn.so.9",)
    assert spec.windows.dlls == ("cudnn64_9.dll",)
    assert spec.windows.arches == ("x64", "arm64")
    assert spec.linux.site_packages == ("nvidia/cudnn/lib",)
    assert spec.windows.site_packages == WindowsSearchDirs(
        x64=("nvidia/cudnn/bin",),
        arm64=("nvidia/cudnn/bin",),
    )
    assert spec.windows.anchor_rel_dirs == WindowsSearchDirs.x64_only("bin/x64", "bin")
    assert spec.dependencies == ("cublasLt",)
    assert spec.optional_dependencies == ("nvrtc",)
    assert spec.linux.install_root_env_vars == ("CUDNN_PATH",)
    assert spec.linux.install_root_env_rel_dirs == ("lib", "lib64")
    assert spec.windows.install_root_env_vars == ("CUDNN_PATH",)
    assert spec.windows.install_root_env_rel_dirs == WindowsSearchDirs(
        x64=("bin/x64", "bin"),
        arm64=("bin/arm64",),
    )
    assert spec.windows.program_files_root_globs == WindowsSearchDirs.x64_only("NVIDIA/CUDNN/v9.*")
    assert spec.requires_add_dll_directory


@pytest.mark.agent_authored(model="gpt-5.6-sol")
def test_nccl_metadata_matches_supported_linux_install_layouts():
    spec = _CATALOG_BY_NAME["nccl"]
    assert spec.packaged_with == "other"
    assert spec.linux.sonames == ("libnccl.so.2",)
    assert spec.linux.site_packages == ("nvidia/nccl/lib",)
    assert spec.linux.install_root_env_vars == ("NCCL_HOME",)
    assert spec.linux.install_root_env_rel_dirs == ("lib", "lib64", "build/lib")


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_ctk_root_canary_anchors_reference_known_ctk_libs(spec: DescriptorSpec):
    for anchor in spec.ctk_root_canary_anchor_libnames:
        assert anchor in _CATALOG_BY_NAME, f"{spec.name} has unknown canary anchor {anchor!r}"
        assert _CATALOG_BY_NAME[anchor].packaged_with == "ctk", f"{spec.name} has non-CTK canary anchor {anchor!r}"


@pytest.mark.parametrize("spec", DESCRIPTOR_CATALOG, ids=lambda s: s.name)
def test_only_ctk_libs_define_ctk_root_canary_anchors(spec: DescriptorSpec):
    if spec.ctk_root_canary_anchor_libnames:
        assert spec.packaged_with == "ctk", f"{spec.name} defines canary anchors but is not a CTK lib"


@pytest.mark.agent_authored(model="gpt-5")
def test_windows_binary_arch_checks_cover_architecture_neutral_layouts():
    checked_libs = {spec.name for spec in DESCRIPTOR_CATALOG if spec.windows.check_binary_arch}

    assert checked_libs == {"nvvm", "cudnn"}


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_no_windows_dll_name_is_a_helper_or_32_bit_file():
    """The DLL search used to skip these file kinds at run time. The catalog must never name one."""

    def is_helper_or_32_bit_file(dll_name: str) -> bool:
        if dll_name.startswith("nvrtc"):
            return dll_name.endswith(".alt.dll") or "-builtins" in dll_name
        return dll_name.startswith(("cudart32_", "nvvm32"))

    named = [dll for spec in DESCRIPTOR_CATALOG for dll in spec.windows.dlls if is_helper_or_32_bit_file(dll)]
    assert named == []


@pytest.mark.agent_authored(model="hy4-flash-free")
def test_windows_cupti_catalog_covers_published_wheel_dlls():
    """Published CUPTI wheels ship .0 DLL names alongside their patched counterparts."""
    dlls = _CATALOG_BY_NAME["cupti"].windows.dlls
    assert len(dlls) == len(set(dlls))
    expected = (
        "cupti64_2022.4.0.dll",
        "cupti64_2023.1.0.dll",
        "cupti64_2023.2.0.dll",
        "cupti64_2023.2.1.dll",
        "cupti64_2023.3.0.dll",
        "cupti64_2024.1.0.dll",
        "cupti64_2024.2.0.dll",
        "cupti64_2024.3.0.dll",
        "cupti64_2024.3.1.dll",
        "cupti64_2025.1.0.dll",
        "cupti64_2025.2.0.dll",
        "cupti64_2025.3.0.dll",
        "cupti64_2025.4.0.dll",
    )
    assert set(expected).issubset(set(dlls))
