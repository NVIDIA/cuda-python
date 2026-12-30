# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical authored descriptor catalog for dynamic libraries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cuda.pathfinder._utils.ctk_root_canary import CTK_ROOT_CANARY_ANCHOR_LIBNAMES
from cuda.pathfinder._utils.platform_aware import Platform, WindowsArch

PackagedWith = Literal["ctk", "other", "driver"]


@dataclass(frozen=True, slots=True)
class WindowsSearchDirs:
    """Windows search locations, highest priority first, grouped by architecture."""

    x64: tuple[str, ...] = ()
    arm64: tuple[str, ...] = ()

    @classmethod
    def x64_only(cls, *paths: str) -> WindowsSearchDirs:
        return cls(x64=paths)

    @classmethod
    def arm64_only(cls, *paths: str) -> WindowsSearchDirs:
        return cls(arm64=paths)

    def for_arch(self, target_arch: WindowsArch) -> tuple[str, ...]:
        dirs: tuple[str, ...] = getattr(self, target_arch)
        return dirs


# Windows CTK before 13.4 was x64-only and used the common bin directory.
# Native ARM64 support starts with the architecture-qualified 13.4 layout.
DEFAULT_WINDOWS_CTK_ANCHOR_DIRS = WindowsSearchDirs(
    x64=("bin/x64", "bin"),
    arm64=("bin/arm64",),
)


def _ctk_windows_wheel_dirs(cuda12_dir: str) -> WindowsSearchDirs:
    """Search CUDA 13 first, with the x64-only CUDA 12 wheel as an x64 fallback."""
    return WindowsSearchDirs(
        x64=("nvidia/cu13/bin/x86_64", cuda12_dir),
        arm64=("nvidia/cu13/bin/arm64",),
    )


@dataclass(frozen=True, slots=True)
class LibRules:
    """One library's search rules on one platform."""

    is_available: bool
    # Library filenames in search/load preference order, most preferred first.
    filenames: tuple[str, ...]
    site_packages_rel_dirs: tuple[str, ...]
    anchor_rel_dirs: tuple[str, ...]
    install_root_env_vars: tuple[str, ...]
    install_root_env_rel_dirs: tuple[str, ...]
    program_files_rel_globs: tuple[str, ...]
    check_binary_arch: bool


@dataclass(frozen=True, slots=True)
class LinuxLib:
    """Linux metadata of a library; ordered search candidates are tried first-to-last."""

    # Library filenames are authored in search/load preference order, most preferred first.
    sonames: tuple[str, ...] = ()
    site_packages: tuple[str, ...] = ()
    anchor_rel_dirs: tuple[str, ...] = ("lib64", "lib")
    install_root_env_vars: tuple[str, ...] = ()
    install_root_env_rel_dirs: tuple[str, ...] = ()

    def rules(self, _windows_arch: None) -> LibRules:
        # Takes the same argument as WindowsLib.rules; Linux has one layout.
        return LibRules(
            is_available=bool(self.sonames),
            filenames=self.sonames,
            site_packages_rel_dirs=self.site_packages,
            anchor_rel_dirs=self.anchor_rel_dirs,
            install_root_env_vars=self.install_root_env_vars,
            install_root_env_rel_dirs=self.install_root_env_rel_dirs,
            program_files_rel_globs=(),
            check_binary_arch=False,
        )


@dataclass(frozen=True, slots=True)
class WindowsLib:
    """Windows metadata of a library; ordered search candidates are tried first-to-last."""

    # Library filenames are authored in search/load preference order, most preferred first.
    dlls: tuple[str, ...] = ()
    arches: tuple[WindowsArch, ...] = ()
    site_packages: WindowsSearchDirs = WindowsSearchDirs()
    anchor_rel_dirs: WindowsSearchDirs = DEFAULT_WINDOWS_CTK_ANCHOR_DIRS
    install_root_env_vars: tuple[str, ...] = ()
    install_root_env_rel_dirs: WindowsSearchDirs = WindowsSearchDirs()
    program_files_root_globs: WindowsSearchDirs = WindowsSearchDirs()
    check_binary_arch: bool = False

    def rules(self, arch: WindowsArch) -> LibRules:
        return LibRules(
            is_available=arch in self.arches,
            filenames=self.dlls,
            site_packages_rel_dirs=self.site_packages.for_arch(arch),
            anchor_rel_dirs=self.anchor_rel_dirs.for_arch(arch),
            install_root_env_vars=self.install_root_env_vars,
            install_root_env_rel_dirs=self.install_root_env_rel_dirs.for_arch(arch),
            program_files_rel_globs=self.program_files_root_globs.for_arch(arch),
            check_binary_arch=self.check_binary_arch,
        )


@dataclass(frozen=True, slots=True)
class DescriptorSpec:
    """Dynamic-library metadata. The search rules are authored per OS."""

    name: str
    packaged_with: PackagedWith
    linux: LinuxLib = LinuxLib()
    windows: WindowsLib = WindowsLib()
    dependencies: tuple[str, ...] = ()
    optional_dependencies: tuple[str, ...] = ()
    ctk_root_canary_anchor_libnames: tuple[str, ...] = ()
    requires_add_dll_directory: bool = False
    requires_rtld_deepbind: bool = False

    def on(self, platform: Platform) -> LibRules:
        """The search rules of this library on *platform*."""
        rules: LibRules = getattr(self, platform.os).rules(platform.windows_arch)
        return rules


DESCRIPTOR_CATALOG: tuple[DescriptorSpec, ...] = (
    # -----------------------------------------------------------------------
    # CTK (CUDA Toolkit) libraries
    # -----------------------------------------------------------------------
    DescriptorSpec(
        name="cudart",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcudart.so.13", "libcudart.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/cuda_runtime/lib"),
        ),
        windows=WindowsLib(
            dlls=("cudart64_13.dll", "cudart64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cuda_runtime/bin"),
        ),
    ),
    DescriptorSpec(
        name="nvfatbin",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnvfatbin.so.13", "libnvfatbin.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/nvfatbin/lib"),
        ),
        windows=WindowsLib(
            dlls=("nvfatbin_130_0.dll", "nvfatbin_120_0.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/nvfatbin/bin"),
        ),
    ),
    DescriptorSpec(
        name="nvJitLink",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnvJitLink.so.13", "libnvJitLink.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/nvjitlink/lib"),
        ),
        windows=WindowsLib(
            dlls=("nvJitLink_130_0.dll", "nvJitLink_120_0.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/nvjitlink/bin"),
        ),
    ),
    DescriptorSpec(
        name="nvrtc",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnvrtc.so.13", "libnvrtc.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/cuda_nvrtc/lib"),
        ),
        windows=WindowsLib(
            dlls=("nvrtc64_130_0.dll", "nvrtc64_120_0.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cuda_nvrtc/bin"),
        ),
        requires_add_dll_directory=True,
    ),
    DescriptorSpec(
        name="nvvm",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnvvm.so.4", "libnvvm.so"),
            site_packages=("nvidia/cu13/lib", "nvidia/cuda_nvcc/nvvm/lib64"),
            anchor_rel_dirs=("nvvm/lib64",),
        ),
        windows=WindowsLib(
            dlls=("nvvm70.dll", "nvvm64_40_0.dll", "nvvm64.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cuda_nvcc/nvvm/bin"),
            # CTK 13.4 installs the ARM64 DLL directly in nvvm/bin, while x64
            # uses nvvm/bin/x64. Older x64 toolkits also used nvvm/bin, so the
            # binary in the unqualified directory must be checked at runtime.
            anchor_rel_dirs=WindowsSearchDirs(
                x64=("nvvm/bin/x64", "nvvm/bin"),
                arm64=("nvvm/bin",),
            ),
            # check_binary_arch disambiguates pre-13.4 x64 DLLs
            # from 13.4+ Arm64 DLLs in nvvm/bin; see
            # _utils/windows_arch.py for the validation.
            check_binary_arch=True,
        ),
        ctk_root_canary_anchor_libnames=CTK_ROOT_CANARY_ANCHOR_LIBNAMES,
    ),
    DescriptorSpec(
        name="cublas",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcublas.so.13", "libcublas.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/cublas/lib"),
        ),
        windows=WindowsLib(
            dlls=("cublas64_13.dll", "cublas64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cublas/bin"),
        ),
        dependencies=("cublasLt",),
    ),
    DescriptorSpec(
        name="cublasLt",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcublasLt.so.13", "libcublasLt.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/cublas/lib"),
        ),
        windows=WindowsLib(
            dlls=("cublasLt64_13.dll", "cublasLt64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cublas/bin"),
        ),
    ),
    DescriptorSpec(
        name="cufft",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcufft.so.12", "libcufft.so.11"),
            site_packages=("nvidia/cu13/lib", "nvidia/cufft/lib"),
        ),
        windows=WindowsLib(
            dlls=("cufft64_12.dll", "cufft64_11.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cufft/bin"),
        ),
        requires_add_dll_directory=True,
    ),
    DescriptorSpec(
        name="cufftw",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcufftw.so.12", "libcufftw.so.11"),
            site_packages=("nvidia/cu13/lib", "nvidia/cufft/lib"),
        ),
        windows=WindowsLib(
            dlls=("cufftw64_12.dll", "cufftw64_11.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cufft/bin"),
        ),
        dependencies=("cufft",),
    ),
    DescriptorSpec(
        name="curand",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcurand.so.11", "libcurand.so.10"),
            site_packages=("nvidia/cu13/lib", "nvidia/curand/lib"),
        ),
        windows=WindowsLib(
            dlls=("curand64_11.dll", "curand64_10.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/curand/bin"),
        ),
    ),
    DescriptorSpec(
        name="cusolver",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcusolver.so.12", "libcusolver.so.11"),
            site_packages=("nvidia/cu13/lib", "nvidia/cusolver/lib"),
        ),
        windows=WindowsLib(
            dlls=("cusolver64_12.dll", "cusolver64_11.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cusolver/bin"),
        ),
        dependencies=("nvJitLink", "cusparse", "cublasLt", "cublas"),
    ),
    DescriptorSpec(
        name="cusolverMg",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcusolverMg.so.12", "libcusolverMg.so.11"),
            site_packages=("nvidia/cu13/lib", "nvidia/cusolver/lib"),
        ),
        windows=WindowsLib(
            dlls=("cusolverMg64_12.dll", "cusolverMg64_11.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cusolver/bin"),
        ),
        dependencies=("nvJitLink", "cublasLt", "cublas"),
    ),
    DescriptorSpec(
        name="cusparse",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcusparse.so.12",),
            site_packages=("nvidia/cu13/lib", "nvidia/cusparse/lib"),
        ),
        windows=WindowsLib(
            dlls=("cusparse64_12.dll",),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cusparse/bin"),
        ),
        dependencies=("nvJitLink",),
    ),
    # Prefer the standard NPP 13 names, with fallbacks for CUDA 13.5.1
    # and the Windows ARM64 build of CUDA 13.5.0.
    DescriptorSpec(
        name="nppc",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppc.so.13", "libnppc.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppc64_13.dll", "nppc64_133_0.dll", "nppc64_132_0.dll", "nppc64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
    ),
    DescriptorSpec(
        name="nppial",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppial.so.13", "libnppial.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppial64_13.dll", "nppial64_133_0.dll", "nppial64_132_0.dll", "nppial64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppicc",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppicc.so.13", "libnppicc.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppicc64_13.dll", "nppicc64_133_0.dll", "nppicc64_132_0.dll", "nppicc64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppidei",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppidei.so.13", "libnppidei.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppidei64_13.dll", "nppidei64_133_0.dll", "nppidei64_132_0.dll", "nppidei64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppif",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppif.so.13", "libnppif.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppif64_13.dll", "nppif64_133_0.dll", "nppif64_132_0.dll", "nppif64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppig",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppig.so.13", "libnppig.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppig64_13.dll", "nppig64_133_0.dll", "nppig64_132_0.dll", "nppig64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppim",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppim.so.13", "libnppim.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppim64_13.dll", "nppim64_133_0.dll", "nppim64_132_0.dll", "nppim64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppist",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppist.so.13", "libnppist.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppist64_13.dll", "nppist64_133_0.dll", "nppist64_132_0.dll", "nppist64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppisu",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppisu.so.13", "libnppisu.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppisu64_13.dll", "nppisu64_133_0.dll", "nppisu64_132_0.dll", "nppisu64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nppitc",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnppitc.so.13", "libnppitc.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("nppitc64_13.dll", "nppitc64_133_0.dll", "nppitc64_132_0.dll", "nppitc64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="npps",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnpps.so.13", "libnpps.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/npp/lib"),
        ),
        windows=WindowsLib(
            dlls=("npps64_13.dll", "npps64_133_0.dll", "npps64_132_0.dll", "npps64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/npp/bin"),
        ),
        dependencies=("nppc",),
    ),
    DescriptorSpec(
        name="nvblas",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnvblas.so.13", "libnvblas.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/cublas/lib"),
        ),
        windows=WindowsLib(
            dlls=("nvblas64_13.dll", "nvblas64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cublas/bin"),
        ),
        dependencies=("cublas", "cublasLt"),
    ),
    DescriptorSpec(
        name="nvjpeg",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libnvjpeg.so.13", "libnvjpeg.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/nvjpeg/lib"),
        ),
        windows=WindowsLib(
            dlls=("nvjpeg64_13.dll", "nvjpeg64_12.dll"),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/nvjpeg/bin"),
        ),
    ),
    DescriptorSpec(
        name="cufile",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcufile.so.0",),
            site_packages=("nvidia/cu13/lib", "nvidia/cufile/lib"),
        ),
    ),
    DescriptorSpec(
        name="cupti",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcupti.so.13", "libcupti.so.12"),
            site_packages=("nvidia/cu13/lib", "nvidia/cuda_cupti/lib"),
            anchor_rel_dirs=("extras/CUPTI/lib64", "lib"),
        ),
        windows=WindowsLib(
            dlls=(
                "cupti64_13.dll",
                "cupti64_2026.3.1.dll",
                "cupti64_2026.3.0.dll",
                "cupti64_2026.2.1.dll",
                "cupti64_2026.2.0.dll",
                "cupti64_2026.1.2.dll",
                "cupti64_2026.1.1.dll",
                "cupti64_2026.1.0.dll",
                "cupti64_2025.4.1.dll",
                "cupti64_2025.4.0.dll",
                "cupti64_2025.3.1.dll",
                "cupti64_2025.3.0.dll",
                "cupti64_2025.2.1.dll",
                "cupti64_2025.2.0.dll",
                "cupti64_2025.1.1.dll",
                "cupti64_2025.1.0.dll",
                "cupti64_2024.3.2.dll",
                "cupti64_2024.3.1.dll",
                "cupti64_2024.3.0.dll",
                "cupti64_2024.2.1.dll",
                "cupti64_2024.2.0.dll",
                "cupti64_2024.1.1.dll",
                "cupti64_2024.1.0.dll",
                "cupti64_2023.3.1.dll",
                "cupti64_2023.3.0.dll",
                "cupti64_2023.2.2.dll",
                "cupti64_2023.2.1.dll",
                "cupti64_2023.2.0.dll",
                "cupti64_2023.1.1.dll",
                "cupti64_2023.1.0.dll",
                "cupti64_2022.4.1.dll",
                "cupti64_2022.4.0.dll",
            ),
            arches=("x64", "arm64"),
            site_packages=_ctk_windows_wheel_dirs("nvidia/cuda_cupti/bin"),
            # CTK 13.4 uses architecture-qualified CUPTI directories. Older
            # Windows CUPTI toolkits were x64-only and used extras/CUPTI/lib64.
            anchor_rel_dirs=WindowsSearchDirs(
                x64=("extras/CUPTI/lib/x64", "extras/CUPTI/lib64", "bin"),
                arm64=("extras/CUPTI/lib/arm64",),
            ),
        ),
        ctk_root_canary_anchor_libnames=CTK_ROOT_CANARY_ANCHOR_LIBNAMES,
    ),
    DescriptorSpec(
        name="cudla",
        packaged_with="ctk",
        linux=LinuxLib(
            sonames=("libcudla.so.1",),
            site_packages=("nvidia/cu13/lib",),
        ),
        windows=WindowsLib(
            dlls=("cudla.dll",),
            arches=("arm64",),
            # No Windows pip wheel ships cudla.dll today; it is loaded from the local
            # CUDA Toolkit only, so its Windows site_packages is intentionally left empty.
            anchor_rel_dirs=WindowsSearchDirs.arm64_only("bin/arm64"),
        ),
    ),
    # -----------------------------------------------------------------------
    # Third-party / separately packaged libraries
    # -----------------------------------------------------------------------
    DescriptorSpec(
        name="cublasmp",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcublasmp.so.0",),
            site_packages=("nvidia/cublasmp/cu13/lib", "nvidia/cublasmp/cu12/lib"),
        ),
        # Let the dynamic linker resolve cuBLASMp's NCCL and NVSHMEM requirements.
        # See https://github.com/NVIDIA/cuda-python/pull/3783 for full background.
        dependencies=("cublas", "cublasLt"),
    ),
    DescriptorSpec(
        name="cufftMp",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcufftMp.so.12", "libcufftMp.so.11"),
            site_packages=("nvidia/cufftmp/cu13/lib", "nvidia/cufftmp/cu12/lib"),
        ),
        dependencies=("nvshmem_host",),
        requires_rtld_deepbind=True,
    ),
    DescriptorSpec(
        name="cudnn",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcudnn.so.9",),
            site_packages=("nvidia/cudnn/lib",),
            install_root_env_vars=("CUDNN_PATH",),
            install_root_env_rel_dirs=("lib", "lib64"),
        ),
        windows=WindowsLib(
            dlls=("cudnn64_9.dll",),
            arches=("x64", "arm64"),
            # Skip DLLs that do not match the running Python interpreter's architecture,
            # allowing the search to continue to a compatible installation.
            check_binary_arch=True,
            site_packages=WindowsSearchDirs(
                x64=("nvidia/cudnn/bin",),
                arm64=("nvidia/cudnn/bin",),
            ),
            # The ARM64 layouts are verified only for the nvidia-cudnn-cu13 wheel and
            # the standalone archive rooted at CUDNN_PATH, not for conda, CUDA_PATH,
            # or Program Files installs.
            anchor_rel_dirs=WindowsSearchDirs.x64_only("bin/x64", "bin"),
            install_root_env_vars=("CUDNN_PATH",),
            install_root_env_rel_dirs=WindowsSearchDirs(
                x64=("bin/x64", "bin"),
                arm64=("bin/arm64",),
            ),
            program_files_root_globs=WindowsSearchDirs.x64_only("NVIDIA/CUDNN/v9.*"),
        ),
        dependencies=("cublasLt",),
        optional_dependencies=("nvrtc",),
        requires_add_dll_directory=True,
    ),
    DescriptorSpec(
        name="cusolverMp",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcusolverMp.so.0",),
            site_packages=("nvidia/cu13/lib", "nvidia/cu12/lib"),
        ),
        dependencies=("cublas", "cudart", "cusolver", "nccl"),
    ),
    DescriptorSpec(
        name="mathdx",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libmathdx.so.0",),
            site_packages=("nvidia/cu13/lib", "nvidia/cu12/lib"),
        ),
        windows=WindowsLib(
            dlls=("mathdx64_0.dll",),
            arches=("x64", "arm64"),
            site_packages=WindowsSearchDirs(
                x64=("nvidia/cu13/bin/x86_64", "nvidia/cu13/bin", "nvidia/cu12/bin"),
                arm64=("nvidia/cu13/bin/arm64", "nvidia/cu13/bin", "nvidia/cu12/bin"),
            ),
        ),
        dependencies=("nvrtc",),
    ),
    DescriptorSpec(
        name="cudss",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcudss.so.1", "libcudss.so.0"),
            site_packages=("nvidia/cu13/lib", "nvidia/cu12/lib"),
        ),
        windows=WindowsLib(
            dlls=("cudss64_1.dll", "cudss64_0.dll"),
            arches=("x64", "arm64"),
            site_packages=WindowsSearchDirs(
                x64=("nvidia/cu13/bin", "nvidia/cu12/bin"),
                arm64=("nvidia/cu13/bin", "nvidia/cu12/bin"),
            ),
        ),
        dependencies=("cublas", "cublasLt"),
        optional_dependencies=("nvrtc",),
    ),
    DescriptorSpec(
        name="cusparseLt",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcusparseLt.so.0",),
            site_packages=("nvidia/cu13/lib", "nvidia/cusparselt/lib"),
        ),
        windows=WindowsLib(
            dlls=("cusparseLt_13.dll", "cusparseLt.dll"),
            arches=("x64", "arm64"),
            site_packages=WindowsSearchDirs(
                x64=("nvidia/cu13/bin/x64", "nvidia/cusparselt/bin"),
                arm64=("nvidia/cu13/bin/arm64",),
            ),
        ),
    ),
    DescriptorSpec(
        name="cutensor",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcutensor.so.2",),
            site_packages=("cutensor/lib",),
        ),
        windows=WindowsLib(
            dlls=("cutensor.dll",),
            arches=("x64", "arm64"),
            site_packages=WindowsSearchDirs(x64=("cutensor/bin",), arm64=("cutensor/bin",)),
        ),
        dependencies=("cublasLt",),
    ),
    DescriptorSpec(
        name="cutensorMg",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcutensorMg.so.2",),
            site_packages=("cutensor/lib",),
        ),
        windows=WindowsLib(
            dlls=("cutensorMg.dll",),
            arches=("x64", "arm64"),
            site_packages=WindowsSearchDirs(x64=("cutensor/bin",), arm64=("cutensor/bin",)),
        ),
        dependencies=("cutensor", "cublasLt"),
    ),
    DescriptorSpec(
        name="cutensorMp",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcutensorMp.so.2",),
            site_packages=("cutensor/lib",),
        ),
        dependencies=("cutensor", "cublasLt", "cudart", "nccl"),
    ),
    DescriptorSpec(
        name="cudensitymat",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcudensitymat.so.0",),
            site_packages=("cuquantum/lib",),
        ),
        dependencies=(
            "cutensornet",
            "cutensor",
            "cusolver",
            "cublasLt",
            "cublas",
            "curand",
            "cusparse",
            "nvJitLink",
        ),
    ),
    DescriptorSpec(
        name="cupauliprop",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcupauliprop.so.0",),
            site_packages=("cuquantum/lib",),
        ),
    ),
    DescriptorSpec(
        name="cutensornet",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcutensornet.so.2",),
            site_packages=("cuquantum/lib",),
        ),
        dependencies=("cutensor", "cublas", "cusolver"),
    ),
    DescriptorSpec(
        name="custabilizer",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcustabilizer.so.0",),
            site_packages=("cuquantum/lib",),
        ),
    ),
    DescriptorSpec(
        name="custatevec",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libcustatevec.so.1",),
            site_packages=("cuquantum/lib",),
        ),
        dependencies=("cublas", "cublasLt"),
    ),
    DescriptorSpec(
        name="nccl",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libnccl.so.2",),
            site_packages=("nvidia/nccl/lib",),
            install_root_env_vars=("NCCL_HOME",),
            install_root_env_rel_dirs=("lib", "lib64", "build/lib"),
        ),
    ),
    DescriptorSpec(
        name="nvpl_fftw",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libnvpl_fftw.so.0",),
            site_packages=("nvpl/lib",),
        ),
    ),
    DescriptorSpec(
        name="nvshmem_host",
        packaged_with="other",
        linux=LinuxLib(
            sonames=("libnvshmem_host.so.3",),
            site_packages=("nvidia/nvshmem/lib",),
        ),
    ),
    # -----------------------------------------------------------------------
    # Driver libraries (system-search only, no CTK cascade)
    # -----------------------------------------------------------------------
    DescriptorSpec(
        name="cuda",
        packaged_with="driver",
        linux=LinuxLib(
            sonames=("libcuda.so.1",),
        ),
        windows=WindowsLib(
            dlls=("nvcuda.dll",),
            arches=("x64", "arm64"),
        ),
    ),
    DescriptorSpec(
        name="nvcudla",
        packaged_with="driver",
        linux=LinuxLib(
            sonames=("libnvcudla.so",),
        ),
    ),
    DescriptorSpec(
        name="nvml",
        packaged_with="driver",
        linux=LinuxLib(
            sonames=("libnvidia-ml.so.1",),
        ),
        windows=WindowsLib(
            dlls=("nvml.dll",),
            arches=("x64", "arm64"),
        ),
    ),
)
