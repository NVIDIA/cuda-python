# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ci.tools import check_latest_drivers
from ci.tools.check_latest_drivers import EntryStatus, check, version_from_url


def installer(version):
    return {"amd64": {"URL": f"https://us.download.nvidia.com/tesla/{version}/NVIDIA-Linux-x86_64-{version}.run"}}


MATRIX = {
    "linux": {
        "pull-request": [
            {"ARCH": "amd64", "GPU": "l4", "DRIVER": "latest"},
            {"ARCH": "amd64", "GPU": "t4", "DRIVER": "latest"},
            {"ARCH": "amd64", "GPU": "gb300", "DRIVER": "latest"},
            {"ARCH": "amd64", "GPU": "v100", "DRIVER": "latest"},
            # Neither row installs a latest-drivers pin.
            {"ARCH": "amd64", "GPU": "rtx4090", "DRIVER": "latest", "FLAVOR": "wsl"},
            {"ARCH": "amd64", "GPU": "h100", "DRIVER": "610.43.02"},
        ]
    },
    "latest-drivers": {
        "linux": [
            {"VERSION": "620.70.10", "INSTALLERS": installer("620.70.10")},
            {"GPUS": ["v100"], "VERSION": "580.196.11", "INSTALLERS": installer("580.196.11")},
        ]
    },
}


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_version_comes_from_the_installer_directory():
    # The lookup's Version field reports this driver as "580.1960".
    assert version_from_url(installer("580.196.11")["amd64"]["URL"]) == "580.196.11"


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_a_pin_is_stale_only_once_every_gpu_it_covers_has_a_newer_driver():
    offers = {"l4": "625.10.01", "t4": "620.70.10", "v100": "580.200.01"}
    queried = []

    def fetch(gpu, platform, arch):
        queried.append(gpu)
        return [offers[gpu]]

    statuses = {tuple(item.gpus): item for item in check(MATRIX, fetch)}

    # gb300 has no lookup product; wsl and custom-driver rows are not pinned.
    assert sorted(queried) == ["l4", "t4", "v100"]
    default = statuses[("gb300", "l4", "t4")]
    assert (default.offered, default.stale) == ("620.70.10", False)
    legacy = statuses[("v100",)]
    assert (legacy.offered, legacy.stale) == ("580.200.01", True)
    assert legacy.new_url() == installer("580.200.01")["amd64"]["URL"]


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_gpus_without_lookup_ids_are_reported(monkeypatch):
    monkeypatch.delitem(check_latest_drivers.PRODUCTS, "t4")

    with pytest.raises(LookupError, match="'t4'"):
        check(MATRIX, lambda *_: ["620.70.10"])


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_pin_without_an_installer_for_a_row_arch_is_reported():
    matrix = {
        "linux": {"nightly": [{"ARCH": "arm64", "GPU": "l4", "DRIVER": "latest"}]},
        "latest-drivers": MATRIX["latest-drivers"],
    }

    with pytest.raises(LookupError, match="no arm64 installer for GPU 'l4'"):
        check(matrix, lambda *_: ["620.70.10"])


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_new_url_bumps_only_the_version_directory_and_filename():
    status = EntryStatus("linux", MATRIX["latest-drivers"]["linux"][0], "amd64", ["l4"], "625.10.01")

    assert status.new_url() == installer("625.10.01")["amd64"]["URL"]


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_new_url_rejects_an_unexpected_layout():
    entry = {"VERSION": "620.70.10", "INSTALLERS": {"amd64": {"URL": "https://example/other/NVIDIA-620.70.10.run"}}}

    with pytest.raises(ValueError, match="not laid out"):
        EntryStatus("linux", entry, "amd64", ["l4"], "625.10.01").new_url()
