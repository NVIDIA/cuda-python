# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical authored descriptor catalog for header directories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cuda.pathfinder._utils.platform_aware import Platform

HeaderPackagedWith = Literal["ctk", "other"]


@dataclass(frozen=True, slots=True)
class HeaderPlatformRules:
    """Where one platform keeps a header, beyond the layout that all platforms share."""

    # Subdirectories within the include dir to check before the include dir itself.
    include_subdirs: tuple[str, ...] = ()
    # System install directories (glob patterns; environment variables are expanded).
    system_install_dirs: tuple[str, ...] = ()
    # Whether to search /usr/include/<sysconfig MULTIARCH> before system_install_dirs.
    use_multiarch_include_dir: bool = False
    # Whether the header ships for the platform at all.
    ships: bool = True


NOT_SHIPPED = HeaderPlatformRules(ships=False)


@dataclass(frozen=True, slots=True)
class HeaderDescriptorSpec:
    """Header metadata with ordered alternatives searched first-to-last."""

    name: str
    packaged_with: HeaderPackagedWith
    header_basename: str
    site_packages_dirs: tuple[str, ...] = ()
    # The rules for each OS; ``NOT_SHIPPED`` where the header does not ship.
    linux: HeaderPlatformRules = HeaderPlatformRules()
    windows: HeaderPlatformRules = HeaderPlatformRules()
    # Relative path(s) from anchor point to the include directory.
    anchor_include_rel_dirs: tuple[str, ...] = ("include",)
    # Product-specific environment variables whose values are anchor points.
    product_root_env_vars: tuple[str, ...] = ()

    def on(self, platform: Platform) -> HeaderPlatformRules:
        """Return the rules for *platform*."""
        rules: HeaderPlatformRules = getattr(self, platform.os)
        return rules

    @property
    def conda_targets_layout(self) -> bool:
        """Whether conda keeps the header under targets/<arch>/include where the platform has that layout: CTK headers only."""
        return self.packaged_with == "ctk"

    @property
    def use_ctk_root_canary(self) -> bool:
        """Whether to attempt CTK-root canary probing (spawns a subprocess): CTK headers only."""
        return self.packaged_with == "ctk"


HEADER_DESCRIPTOR_CATALOG: tuple[HeaderDescriptorSpec, ...] = (
    # -----------------------------------------------------------------------
    # CTK (CUDA Toolkit) headers
    # -----------------------------------------------------------------------
    HeaderDescriptorSpec(
        name="cccl",
        packaged_with="ctk",
        header_basename="cuda/std/version",
        site_packages_dirs=(
            "nvidia/cu13/include/cccl",  # cuda-toolkit[cccl]==13.*
            "nvidia/cuda_cccl/include",  # cuda-toolkit[cccl]==12.*
        ),
        linux=HeaderPlatformRules(include_subdirs=("cccl",)),
        windows=HeaderPlatformRules(include_subdirs=("targets/x64/cccl", "targets/x64", "cccl")),
    ),
    HeaderDescriptorSpec(
        name="cublas",
        packaged_with="ctk",
        header_basename="cublas.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cublas/include"),
    ),
    HeaderDescriptorSpec(
        name="cudart",
        packaged_with="ctk",
        header_basename="cuda_runtime.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cuda_runtime/include"),
    ),
    HeaderDescriptorSpec(
        name="cufft",
        packaged_with="ctk",
        header_basename="cufft.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cufft/include"),
    ),
    HeaderDescriptorSpec(
        name="cufile",
        packaged_with="ctk",
        header_basename="cufile.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cufile/include"),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="curand",
        packaged_with="ctk",
        header_basename="curand.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/curand/include"),
    ),
    HeaderDescriptorSpec(
        name="cusolver",
        packaged_with="ctk",
        header_basename="cusolverDn.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cusolver/include"),
    ),
    HeaderDescriptorSpec(
        name="cusparse",
        packaged_with="ctk",
        header_basename="cusparse.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cusparse/include"),
    ),
    HeaderDescriptorSpec(
        name="npp",
        packaged_with="ctk",
        header_basename="npp.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/npp/include"),
    ),
    HeaderDescriptorSpec(
        name="profiler",
        packaged_with="ctk",
        header_basename="cuda_profiler_api.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cuda_profiler_api/include"),
    ),
    HeaderDescriptorSpec(
        name="nvcc",
        packaged_with="ctk",
        header_basename="fatbinary_section.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cuda_nvcc/include"),
    ),
    HeaderDescriptorSpec(
        name="nvfatbin",
        packaged_with="ctk",
        header_basename="nvFatbin.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/nvfatbin/include"),
    ),
    HeaderDescriptorSpec(
        name="nvjitlink",
        packaged_with="ctk",
        header_basename="nvJitLink.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/nvjitlink/include"),
    ),
    HeaderDescriptorSpec(
        name="nvjpeg",
        packaged_with="ctk",
        header_basename="nvjpeg.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/nvjpeg/include"),
    ),
    HeaderDescriptorSpec(
        name="nvrtc",
        packaged_with="ctk",
        header_basename="nvrtc.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cuda_nvrtc/include"),
    ),
    HeaderDescriptorSpec(
        name="nvvm",
        packaged_with="ctk",
        header_basename="nvvm.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cuda_nvcc/nvvm/include"),
        anchor_include_rel_dirs=("nvvm/include",),
    ),
    HeaderDescriptorSpec(
        name="cudla",
        packaged_with="ctk",
        header_basename="cudla.h",
        site_packages_dirs=("nvidia/cu13/include",),
        windows=NOT_SHIPPED,
    ),
    # -----------------------------------------------------------------------
    # Third-party / separately packaged headers
    # -----------------------------------------------------------------------
    HeaderDescriptorSpec(
        name="cudnn",
        packaged_with="other",
        header_basename="cudnn.h",
        site_packages_dirs=("nvidia/cudnn/include",),
        product_root_env_vars=("CUDNN_PATH",),
        linux=HeaderPlatformRules(
            system_install_dirs=("/usr/include", "/usr/local/include"),
            use_multiarch_include_dir=True,
        ),
        windows=HeaderPlatformRules(system_install_dirs=("${ProgramFiles}/NVIDIA/CUDNN/v9.*/include",)),
    ),
    HeaderDescriptorSpec(
        name="cusolverMp",
        packaged_with="other",
        header_basename="cusolverMp.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cu12/include"),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="cusparseLt",
        packaged_with="other",
        header_basename="cusparseLt.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cusparselt/include"),
    ),
    HeaderDescriptorSpec(
        name="cute",
        packaged_with="other",
        header_basename="cute/tensor.hpp",
        site_packages_dirs=("cutlass_library/source/include",),
    ),
    HeaderDescriptorSpec(
        name="cutensor",
        packaged_with="other",
        header_basename="cutensor.h",
        site_packages_dirs=("cutensor/include",),
    ),
    HeaderDescriptorSpec(
        name="cudensitymat",
        packaged_with="other",
        header_basename="cudensitymat.h",
        site_packages_dirs=("cuquantum/include",),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="cupauliprop",
        packaged_with="other",
        header_basename="cupauliprop.h",
        site_packages_dirs=("cuquantum/include",),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="cutensornet",
        packaged_with="other",
        header_basename="cutensornet.h",
        site_packages_dirs=("cuquantum/include",),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="custabilizer",
        packaged_with="other",
        header_basename="custabilizer.h",
        site_packages_dirs=("cuquantum/include",),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="custatevec",
        packaged_with="other",
        header_basename="custatevec.h",
        site_packages_dirs=("cuquantum/include",),
        windows=NOT_SHIPPED,
    ),
    HeaderDescriptorSpec(
        name="cutlass",
        packaged_with="other",
        header_basename="cutlass/cutlass.h",
        site_packages_dirs=("cutlass_library/source/include",),
    ),
    HeaderDescriptorSpec(
        name="mathdx",
        packaged_with="other",
        header_basename="libmathdx.h",
        site_packages_dirs=("nvidia/cu13/include", "nvidia/cu12/include"),
    ),
    HeaderDescriptorSpec(
        name="nccl",
        packaged_with="other",
        header_basename="nccl.h",
        site_packages_dirs=("nvidia/nccl/include",),
        linux=HeaderPlatformRules(system_install_dirs=("/usr/include", "/usr/local/include")),
        windows=NOT_SHIPPED,
        anchor_include_rel_dirs=("include", "build/include"),
        product_root_env_vars=("NCCL_HOME",),
    ),
    HeaderDescriptorSpec(
        name="nvshmem",
        packaged_with="other",
        header_basename="nvshmem.h",
        site_packages_dirs=("nvidia/nvshmem/include",),
        linux=HeaderPlatformRules(system_install_dirs=("/usr/include/nvshmem_*",)),
        windows=NOT_SHIPPED,
    ),
)
