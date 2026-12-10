# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import yaml

from ci.tools.check_newest_drivers import Offer, apply_updates, auto_update_pins, newer_pins, offer_from_url

MATRIX = """\
linux:
  pull-request:
    - { ARCH: 'amd64', GPU: 'l4',   DRIVER: '620.70.10', DRIVER_SHA256: 'aaaa', DRIVER_SOURCE: 'tesla', AUTO_UPDATE: true }
    - { ARCH: 'amd64', GPU: 'l4',   DRIVER: '610.43.02', DRIVER_SHA256: 'cccc' }
    - { ARCH: 'amd64', GPU: 'v100', DRIVER: '580.196.11', DRIVER_SHA256: 'bbbb', AUTO_UPDATE: true, ENV: { MODE: 'x' } }
  nightly:
    - { ARCH: 'amd64', GPU: 'l4',   DRIVER: '620.70.10', DRIVER_SHA256: 'aaaa', DRIVER_SOURCE: 'tesla', AUTO_UPDATE: true }
windows:
  pull-request:
    - { ARCH: 'amd64', GPU: 'l4',   DRIVER: '621.14', DRIVER_SHA256: 'dddd', AUTO_UPDATE: true, DRIVER_MODE: 'MCDM' }
"""


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_offer_comes_from_the_installer_url():
    # The lookup's Version field reports this driver as "580.1960".
    url = "https://us.download.nvidia.com/tesla/580.196.11/NVIDIA-Linux-x86_64-580.196.11.run"
    assert offer_from_url(url) == Offer("580.196.11", "tesla")


@pytest.mark.agent_authored(model="claude-opus-5-5")
def test_write_updates_only_the_superseded_auto_update_rows():
    offers = {
        ("l4", "linux", "amd64"): Offer("625.01.01", "tesla"),
        ("v100", "linux", "amd64"): Offer("580.200.01", "XFree86"),
        ("l4", "windows", "amd64"): Offer("621.14", "tesla"),
    }
    pins = auto_update_pins(yaml.safe_load(MATRIX))
    stale = newer_pins(pins, lambda *target: offers[target])
    updates = {
        pin: replace(pin, version=offer.version, source=offer.source, sha256="new") for pin, offer in stale.items()
    }

    matrix = yaml.safe_load(apply_updates(MATRIX, updates))

    l4, custom, v100 = matrix["linux"]["pull-request"]
    windows = matrix["windows"]["pull-request"]
    # Every AUTO_UPDATE row of a superseded pin moves, in any section.
    assert (l4["DRIVER"], l4["DRIVER_SHA256"], l4["DRIVER_SOURCE"]) == ("625.01.01", "new", "tesla")
    assert matrix["linux"]["nightly"][0]["DRIVER"] == "625.01.01"
    # A row without AUTO_UPDATE keeps its driver, even on the same GPU.
    assert (custom["DRIVER"], custom["DRIVER_SHA256"]) == ("610.43.02", "cccc")
    # The source follows the new driver, and other keys survive.
    assert (v100["DRIVER"], v100["DRIVER_SOURCE"], v100["ENV"]) == ("580.200.01", "XFree86", {"MODE": "x"})
    # A current pin is left alone.
    assert (windows[0]["DRIVER"], windows[0]["DRIVER_SHA256"]) == ("621.14", "dddd")
