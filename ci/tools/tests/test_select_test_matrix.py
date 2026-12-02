# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ci.tools.select_test_matrix import installer_url, latest_driver_entry, select_test_matrix

PACKAGES = [
    {
        "package_root": "bindings12",
        "toolkit_version": "12.9.1",
        "ctk_target": "12.9",
        "cuda_variant": "cu12",
        "release_status": "maintenance",
    },
    {
        "package_root": "bindings13",
        "toolkit_version": "13.4.2",
        "ctk_target": "13.4",
        "cuda_variant": "cu13",
        "release_status": "current",
    },
]


def rows(*toolkits):
    return [{"CUDA_VER": toolkit, "DRIVER": "latest"} for toolkit in toolkits]


def plan(*, bindings=False, core=True, meta=False):
    return {
        "jobs": {"test_cuda_majors": {"cu12": True, "cu13": False}},
        "sources": {"pathfinder": "artifact"},
        "modules": {
            "pathfinder": {"needs_test": False},
            "bindings": {
                "needs_test": bindings,
                "package_roots": {package["package_root"]: {"needs_test": bindings} for package in PACKAGES},
            },
            "core": {"needs_test": core, "cuda_majors": {"cu12": {"needs_test": core}, "cu13": {"needs_test": core}}},
            "python": {
                "needs_test": meta,
                "package_roots": {package["package_root"]: {"needs_test": meta} for package in PACKAGES},
            },
        },
    }


@pytest.mark.agent_authored(model="gpt-6")
def test_exact_toolkit_rows_use_local_bindings_and_older_toolkits_use_published_floors():
    matrix = select_test_matrix(rows("12.9.1", "12.6.3", "13.4.2", "13.0.2"), PACKAGES)

    assert [
        (row["BINDINGS_SOURCE"], row["BINDINGS_SOURCE_DIR"], row["BINDINGS_BUILD_VERSION"]) for row in matrix["include"]
    ] == [
        ("local", "bindings12", "12.9.1"),
        ("floor", "bindings13", "13.4.2"),
        ("local", "bindings13", "13.4.2"),
        ("floor", "bindings13", "13.4.2"),
    ]


@pytest.mark.agent_authored(model="gpt-6")
def test_workplan_retains_only_the_required_cuda_major_and_suites():
    matrix = select_test_matrix(
        rows("12.9.1", "12.6.3", "13.4.2"), PACKAGES, workplan=plan(bindings=True, core=False, meta=True)
    )

    # Without Core or Pathfinder tests the older-toolkit row has no applicable
    # suites. The required maintenance bindings/metapackage row must remain.
    assert [(row["CUDA_VER"], row["BINDINGS_SOURCE_DIR"]) for row in matrix["include"]] == [("12.9.1", "bindings12")]
    row = matrix["include"][0]
    assert row["TEST_BINDINGS"] == row["TEST_PYTHON"] == "true"
    assert row["TEST_PATHFINDER"] == row["TEST_CORE"] == "false"
    assert row["SUITES"] == "bindings12+meta12"


@pytest.mark.parametrize("component", ("bindings", "meta"))
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_filter_cannot_silently_drop_required_local_wheel_coverage(component):
    with pytest.raises(ValueError, match="omits required local-wheel coverage: bindings12"):
        select_test_matrix(rows("12.6.3", "13.4.2"), PACKAGES, workplan=plan(**{component: True}))


@pytest.mark.parametrize("test_mode", ("nightly-pytorch", "standard"))
@pytest.mark.agent_authored(model="gpt-6.1-sol")
def test_nightly_subsets_may_use_published_floor_bindings(test_mode):
    matrix = select_test_matrix(rows("12.6.3"), PACKAGES, build_type="nightly", test_mode=test_mode)

    assert [row["BINDINGS_SOURCE"] for row in matrix["include"]] == ["floor"]


@pytest.mark.agent_authored(model="claude-fable-5-2")
def test_published_floor_rows_never_select_local_wheel_suites():
    row = select_test_matrix(rows("12.6.3"), PACKAGES, build_type="nightly")["include"][0]

    # Workflows gate local-wheel downloads and suites on these flags alone.
    assert row["TEST_BINDINGS"] == row["TEST_PYTHON"] == "false"


@pytest.mark.agent_authored(model="gpt-6")
def test_toolkit_patch_updates_keep_nightly_bindings_coverage():
    packages = [dict(package) for package in PACKAGES]
    packages[1]["toolkit_version"] = "13.4.3"

    row = select_test_matrix(rows("13.4.2"), packages, build_type="nightly")["include"][0]

    assert row["BINDINGS_SOURCE"] == "local"
    assert row["BINDINGS_BUILD_VERSION"] == "13.4.3"
    assert {"bindings13", "meta13"} <= set(row["SUITES"].split("+"))


@pytest.mark.agent_authored(model="gpt-6")
def test_core_only_workplan_retains_floor_tests_without_enabling_local_binding_tests():
    matrix = select_test_matrix(rows("12.9.1", "12.6.3"), PACKAGES, workplan=plan())

    assert [row["BINDINGS_SOURCE"] for row in matrix["include"]] == ["local", "floor"]
    for row in matrix["include"]:
        assert row["TEST_CORE"] == "true"
        assert row["TEST_BINDINGS"] == row["TEST_PYTHON"] == "false"
        assert row["SUITES"] == "core12"


LATEST_DRIVERS = [
    {"VERSION": "620.70.10", "SHA256": {"amd64": "a" * 64}},
    {"GPUS": ["v100"], "VERSION": "580.196.11", "SHA256": {"amd64": "b" * 64}},
]


def driver_rows(*specs):
    return [
        {"CUDA_VER": "12.9.1", "ARCH": "amd64", "GPU": gpu, "DRIVER": driver, **extra} for gpu, driver, extra in specs
    ]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_latest_rows_install_the_pinned_driver_for_their_gpu():
    matrix = select_test_matrix(
        driver_rows(
            ("l4", "latest", {}),
            ("v100", "latest", {}),
            ("t4", "latest", {"FLAVOR": "wsl"}),
            ("l4", "earliest", {}),
            ("l4", "610.43.02", {"DRIVER_SHA256": "c" * 64}),
        ),
        PACKAGES,
        build_type="nightly",
        latest_drivers=LATEST_DRIVERS,
    )

    assert [(row["DRIVER_INSTALL"], row["DRIVER_SHA256"], row["DRIVER_URL"]) for row in matrix["include"]] == [
        ("620.70.10", "a" * 64, "https://us.download.nvidia.com/tesla/620.70.10/NVIDIA-Linux-x86_64-620.70.10.run"),
        # GPUs dropped by the newest branch get their own pin.
        ("580.196.11", "b" * 64, "https://us.download.nvidia.com/tesla/580.196.11/NVIDIA-Linux-x86_64-580.196.11.run"),
        # WSL cannot replace the host's driver; 'earliest' keeps the runner's.
        ("", "", ""),
        ("", "", ""),
        # Custom Linux versions keep their own hash and come from XFree86.
        (
            "610.43.02",
            "c" * 64,
            "https://us.download.nvidia.com/XFree86/Linux-x86_64/610.43.02/NVIDIA-Linux-x86_64-610.43.02.run",
        ),
    ]
    assert [row["RUNNER_DRIVER"] for row in matrix["include"]] == ["latest", "latest", "latest", "earliest", "latest"]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_matrices_without_latest_drivers_keep_the_runner_driver():
    # Nightly runs can select a source commit that predates latest-drivers.
    row = select_test_matrix(driver_rows(("l4", "latest", {})), PACKAGES, build_type="nightly")["include"][0]

    assert row["DRIVER_INSTALL"] == ""


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_latest_row_without_an_installer_for_its_arch_is_rejected():
    rows = driver_rows(("l4", "latest", {}))
    rows[0]["ARCH"] = "arm64"

    with pytest.raises(ValueError, match="no arm64 SHA256 for GPU 'l4'"):
        select_test_matrix(rows, PACKAGES, build_type="nightly", latest_drivers=LATEST_DRIVERS)


@pytest.mark.agent_authored(model="claude-opus-5-5")
@pytest.mark.parametrize(
    ("platform", "arch", "data_center", "url"),
    [
        ("linux", "amd64", True, "tesla/620.70.10/NVIDIA-Linux-x86_64-620.70.10.run"),
        ("linux", "arm64", True, "tesla/620.70.10/NVIDIA-Linux-aarch64-620.70.10.run"),
        ("linux", "amd64", False, "XFree86/Linux-x86_64/620.70.10/NVIDIA-Linux-x86_64-620.70.10.run"),
        # us.download.nvidia.com has no XFree86/Linux-aarch64/ directory.
        ("linux", "arm64", False, "XFree86/aarch64/620.70.10/NVIDIA-Linux-aarch64-620.70.10.run"),
        (
            "windows",
            "amd64",
            True,
            "tesla/620.70.10/620.70.10-data-center-tesla-desktop-winserver-2022-2025-dch-international.exe",
        ),
        ("windows", "amd64", False, "Windows/620.70.10/620.70.10-desktop-win10-win11-64bit-international-dch-whql.exe"),
    ],
)
def test_installer_urls_follow_nvidia_download_layout(platform, arch, data_center, url):
    assert installer_url(platform, arch, "620.70.10", data_center=data_center) == (
        f"https://us.download.nvidia.com/{url}"
    )


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_windows_rows_install_the_driver_line_of_their_gpu():
    windows_rows = driver_rows(("rtx4090", "latest", {}), ("rtxpro6000", "latest", {}), ("l4", "596.36", {}))
    drivers = [
        {"VERSION": "621.14", "SHA256": {"amd64": "a" * 64}},
        {"GPUS": ["rtx4090"], "VERSION": "621.47", "SHA256": {"amd64": "b" * 64}},
    ]

    matrix = select_test_matrix(
        windows_rows, PACKAGES, build_type="nightly", platform="windows", latest_drivers=drivers
    )

    assert [row["DRIVER_URL"].split("/")[3] for row in matrix["include"]] == ["Windows", "tesla", "tesla"]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_installing_rows_need_a_gpu_with_a_known_driver_line():
    with pytest.raises(ValueError, match="'h999' is in neither"):
        select_test_matrix(
            driver_rows(("h999", "latest", {})), PACKAGES, build_type="nightly", latest_drivers=LATEST_DRIVERS
        )


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([{"GPUS": ["v100"], "VERSION": "1"}], "found 0"),
        ([{"VERSION": "1"}, {"VERSION": "2"}], "found 2"),
        ([{"VERSION": "1"}, {"GPUS": ["v100"], "VERSION": "2"}, {"GPUS": ["v100"], "VERSION": "3"}], "more than one"),
    ],
)
def test_latest_drivers_entries_are_validated(entries, message):
    with pytest.raises(ValueError, match=message):
        latest_driver_entry(entries, "v100")
