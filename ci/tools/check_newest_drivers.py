# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Update the AUTO_UPDATE driver pins in ci/test-matrix.yml to NVIDIA's newest drivers.

Rows with ``AUTO_UPDATE: true`` install a specific DRIVER and track the newest
driver NVIDIA's download lookup offers for their GPU and arch. This reports
the pins a newer driver has superseded; ``--write`` also downloads each new
installer and rewrites DRIVER, DRIVER_SHA256 and (on Linux) DRIVER_SOURCE in
those rows.

    python -m ci.tools.check_newest_drivers           # report only
    python -m ci.tools.check_newest_drivers --write   # update test-matrix.yml
    python -m ci.tools.check_newest_drivers --verify  # recompute pinned hashes

``--verify`` checks DRIVER_SHA256 in every row that installs a driver,
AUTO_UPDATE or not, and does not look up newer drivers.

Exit status: 0 when every pin is current or was updated (or, with
``--verify``, every hash matches), 1 when a pin is stale (without
``--write``) or a pinned hash does not match, 2 on errors.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

MATRIX_PATH = Path(__file__).resolve().parents[1] / "test-matrix.yml"
PLATFORMS = ("linux", "windows")
PREINSTALLED_DRIVERS = ("latest", "earliest")
LOOKUP_URL = "https://gfwsl.geforce.com/services_toolkit/services/com/nvidia/services/AjaxDriverService.php"
DOWNLOAD_ROOT = "https://us.download.nvidia.com"

# NVIDIA download-lookup (product series, product) IDs for each matrix GPU
# label, from https://www.nvidia.com/Download/API/lookupValueSearch.aspx
# (TypeID=2 lists series, TypeID=3&ParentID=<series> lists products).
PRODUCTS: dict[str, tuple[int, int]] = {
    "a100": (118, 923),  # NVIDIA A100
    "h100": (126, 994),  # NVIDIA H100 PCIe
    "l4": (128, 1009),  # L4
    "rtx2080": (107, 879),  # GeForce RTX 2080
    "rtx4090": (127, 995),  # NVIDIA GeForce RTX 4090
    "rtxpro6000": (119, 1081),  # NVIDIA RTX PRO 6000 Blackwell Server Edition
    "t4": (110, 883),  # Tesla T4
    "v100": (105, 857),  # Tesla V100
}

# Download-lookup operating-system IDs (TypeID=4).
LINUX_OS_IDS = {"amd64": 12, "arm64": 124}  # Linux 64-bit, Linux aarch64
# Data-center GPUs install the Windows Server package, which the lookup offers
# only for Windows Server; for Windows 10 it offers the win10-win11 package.
WINDOWS_SERVER_OS_ID = 134  # Windows Server 2022
WINDOWS_DESKTOP_OS_ID = 57  # Windows 10 64-bit

# The installer URLs below must match the ones install_gpu_driver.sh and
# install_gpu_driver.ps1 build, since DRIVER_SHA256 is the hash of that file.
LINUX_MACHINES = {"amd64": "x86_64", "arm64": "aarch64"}
XFREE86_DIRECTORIES = {"x86_64": "Linux-x86_64", "aarch64": "aarch64"}
LINUX_SOURCES = ("XFree86", "tesla")
# $data_center_gpus in install_gpu_driver.ps1.
WINDOWS_DATA_CENTER_GPUS = frozenset({"a100", "h100", "l4", "t4", "v100", "rtxa6000", "rtx6000ada", "rtxpro6000"})

VERSION_IN_URL = re.compile(r"/(\d+\.\d+(?:\.\d+)?)/[^/]+$")
TOP_LEVEL_KEY = re.compile(r"^(\w[\w-]*):")


def open_https(url: str, timeout: int):
    if urllib.parse.urlparse(url).scheme != "https":
        raise ValueError(f"refusing non-HTTPS URL {url!r}")
    return urllib.request.urlopen(url, timeout=timeout)  # noqa: S310 -- scheme checked above


def parse_version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def installer_url(platform: str, arch: str, gpu: str, version: str, source: str) -> str:
    """Return the installer URL the install script builds for a row."""
    if platform == "linux":
        machine = LINUX_MACHINES[arch]
        filename = f"NVIDIA-Linux-{machine}-{version}.run"
        if source == "XFree86":
            return f"{DOWNLOAD_ROOT}/XFree86/{XFREE86_DIRECTORIES[machine]}/{version}/{filename}"
        if source == "tesla":
            return f"{DOWNLOAD_ROOT}/tesla/{version}/{filename}"
        raise ValueError(f"DRIVER_SOURCE must be one of {LINUX_SOURCES}, got {source!r}")
    if gpu in WINDOWS_DATA_CENTER_GPUS:
        return f"{DOWNLOAD_ROOT}/tesla/{version}/{version}-data-center-tesla-desktop-winserver-2022-2025-dch-international.exe"
    return f"{DOWNLOAD_ROOT}/Windows/{version}/{version}-desktop-win10-win11-64bit-international-dch-whql.exe"


@dataclass(frozen=True)
class Offer:
    version: str
    # Top-level download directory: 'XFree86' or 'tesla' on Linux.
    source: str


def offer_from_url(url: str) -> Offer:
    """Return the driver an installer URL serves.

    The lookup's own Version field is not usable for Linux (it reports
    580.196.11 as "580.1960"), but every installer lives in a directory
    named for its full version.
    """
    path = urllib.parse.urlparse(url).path
    match = VERSION_IN_URL.search(path)
    if match is None:
        raise ValueError(f"no driver version in installer URL {url!r}")
    return Offer(match.group(1), path.split("/")[1])


def lookup_os_id(gpu: str, platform: str, arch: str) -> int:
    if platform == "linux":
        return LINUX_OS_IDS[arch]
    if arch != "amd64":
        raise ValueError(f"no Windows driver lookup for arch {arch!r}")
    if gpu in WINDOWS_DATA_CENTER_GPUS:
        return WINDOWS_SERVER_OS_ID
    return WINDOWS_DESKTOP_OS_ID


def fetch_newest_offer(gpu: str, platform: str, arch: str) -> Offer:
    """Return the newest non-beta driver NVIDIA's lookup offers as the installer CI downloads."""
    psid, pfid = PRODUCTS[gpu]
    params = {
        "func": "DriverManualLookup",
        "psid": psid,
        "pfid": pfid,
        "osID": lookup_os_id(gpu, platform, arch),
        "languageCode": 1033,
        "isWHQL": 0,
        "sort1": 0,
        "numberOfResults": 5,
    }
    if platform == "windows":
        # DCH packages only; the lookup returns no Linux drivers with dch set.
        params["dch"] = 1
    query = urllib.parse.urlencode(params)
    with open_https(f"{LOOKUP_URL}?{query}", timeout=60) as response:
        # The service's JSON can carry raw control characters in descriptions.
        payload = json.loads(response.read().decode("utf-8", "replace"), strict=False)
    offers = []
    for item in payload.get("IDS", []):
        info = item["downloadInfo"]
        # Unmatched queries return one placeholder with Success "0".
        if info.get("Success") != "1" or info.get("IsBeta") == "1":
            continue
        url = info["DownloadURL"]
        offer = offer_from_url(url)
        # Skip other packages of the same driver, such as the GeForce Studio
        # (-nsd-) build, which can be released on a different schedule.
        if url != installer_url(platform, arch, gpu, offer.version, offer.source):
            continue
        offers.append(offer)
    if not offers:
        raise LookupError(f"NVIDIA's driver lookup offers no driver for {gpu} on {platform}/{arch}")
    return max(offers, key=lambda offer: parse_version(offer.version))


@dataclass(frozen=True)
class Pin:
    platform: str
    gpu: str
    arch: str
    version: str
    source: str
    sha256: str

    @property
    def url(self) -> str:
        return installer_url(self.platform, self.arch, self.gpu, self.version, self.source)

    @classmethod
    def of_row(cls, platform: str, row: dict[str, Any]) -> Pin:
        # Windows installers are chosen by GPU, not DRIVER_SOURCE.
        source = ""
        if platform == "linux":
            source = row.get("DRIVER_SOURCE", "XFree86")
        return cls(platform, str(row["GPU"]), str(row["ARCH"]), row["DRIVER"], source, row["DRIVER_SHA256"])


def installed_driver_pins(matrix: dict[str, Any]) -> list[Pin]:
    """Return the distinct pins of every row that installs a driver."""
    pins = set()
    for platform in PLATFORMS:
        for rows in matrix[platform].values():
            for row in rows:
                if row["DRIVER"] not in PREINSTALLED_DRIVERS:
                    pins.add(Pin.of_row(platform, row))
    return sorted(pins, key=lambda pin: (pin.platform, pin.gpu, pin.arch, pin.version))


def auto_update_pins(matrix: dict[str, Any]) -> list[Pin]:
    """Return the distinct pins of the AUTO_UPDATE rows."""
    pins = set()
    for platform in PLATFORMS:
        for rows in matrix[platform].values():
            for row in rows:
                if not row.get("AUTO_UPDATE"):
                    continue
                gpu = str(row["GPU"])
                if row["DRIVER"] in PREINSTALLED_DRIVERS:
                    raise ValueError(f"AUTO_UPDATE row for {gpu} needs a version-string DRIVER, not {row['DRIVER']!r}")
                if gpu not in PRODUCTS:
                    raise LookupError(f"no NVIDIA lookup IDs for GPU {gpu!r}; add it to PRODUCTS in {__file__}")
                pins.add(Pin.of_row(platform, row))
    return sorted(pins, key=lambda pin: (pin.platform, pin.gpu, pin.arch, pin.version))


def newer_pins(pins: list[Pin], fetch=fetch_newest_offer) -> dict[Pin, Offer]:
    """Map each pin a newer driver supersedes to that driver."""
    offers: dict[tuple[str, str, str], Offer] = {}
    stale = {}
    for pin in pins:
        target = (pin.gpu, pin.platform, pin.arch)
        if target not in offers:
            offers[target] = fetch(*target)
        offer = offers[target]
        if parse_version(offer.version) > parse_version(pin.version):
            stale[pin] = offer
    return stale


# Pins of several GPUs share an installer; download each one once.
@functools.cache
def sha256_of_url(url: str) -> str:
    digest = hashlib.sha256()
    size = 0
    with open_https(url, timeout=600) as response:
        # Chunked reads end quietly on a dropped connection, so check the length.
        expected = response.headers.get("Content-Length")
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    if expected is not None and size != int(expected):
        raise OSError(f"incomplete download of {url}: {size} of {expected} bytes")
    return digest.hexdigest()


def replace_value(line: str, key: str, value: str) -> str:
    """Set ``key: 'value'`` in a one-line flow-mapping row, appending it if absent."""
    pattern = re.compile(rf"\b{key}: '[^']*'")
    if pattern.search(line):
        return pattern.sub(f"{key}: '{value}'", line, count=1)
    return re.sub(r"(DRIVER_SHA256: '[^']*')", rf"\1, {key}: '{value}'", line, count=1)


def apply_updates(text: str, updates: dict[Pin, Pin]) -> str:
    """Rewrite the AUTO_UPDATE rows whose pin is a key of ``updates``."""
    lines = text.split("\n")
    platform = None
    for index, line in enumerate(lines):
        key = TOP_LEVEL_KEY.match(line)
        if key:
            platform = key.group(1)
        if platform not in PLATFORMS or not line.lstrip().startswith("- {"):
            continue
        row = yaml.safe_load(line.lstrip()[2:])
        if not row.get("AUTO_UPDATE"):
            continue
        new = updates.get(Pin.of_row(platform, row))
        if new is None:
            continue
        line = replace_value(line, "DRIVER", new.version)
        line = replace_value(line, "DRIVER_SHA256", new.sha256)
        if platform == "linux":
            line = replace_value(line, "DRIVER_SOURCE", new.source)
        rewritten = yaml.safe_load(line.lstrip()[2:])
        expected = {**row, "DRIVER": new.version, "DRIVER_SHA256": new.sha256}
        if platform == "linux":
            expected["DRIVER_SOURCE"] = new.source
        if rewritten != expected:
            raise ValueError(f"rewriting row failed: {lines[index]!r} -> {line!r}")
        lines[index] = line
    return "\n".join(lines)


def verify(pins: list[Pin]) -> int:
    """Check each pin's DRIVER_SHA256 against its installer; return the exit status."""
    status = 0
    for pin in pins:
        actual = sha256_of_url(pin.url)
        if actual == pin.sha256:
            print(f"OK       {pin.platform}/{pin.arch} {pin.gpu} {pin.version}: {pin.url}")
        else:
            status = 1
            print(f"MISMATCH {pin.platform}/{pin.arch} {pin.gpu} {pin.version}: {pin.url} hashes to {actual}")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="hash newer installers and update test-matrix.yml")
    mode.add_argument(
        "--verify", action="store_true", help="download every pinned installer and check its SHA-256; no lookup"
    )
    args = parser.parse_args()

    text = MATRIX_PATH.read_text(encoding="utf-8")
    status = 0
    try:
        if args.verify:
            return verify(installed_driver_pins(yaml.safe_load(text)))
        pins = auto_update_pins(yaml.safe_load(text))
        stale = newer_pins(pins)
        updates = {}
        for pin in pins:
            label = f"{pin.platform}/{pin.arch} {pin.gpu}"
            offer = stale.get(pin)
            if offer is None:
                print(f"CURRENT {label}: {pin.version}")
            else:
                print(f"STALE   {label}: pinned {pin.version}, NVIDIA offers {offer.version}")
                if args.write:
                    new = replace(pin, version=offer.version, source=offer.source, sha256="")
                    updates[pin] = replace(new, sha256=sha256_of_url(new.url))
                    print(f"        {new.url}\n        SHA256 '{updates[pin].sha256}'")
                else:
                    status = 1
        if updates:
            MATRIX_PATH.write_text(apply_updates(text, updates), encoding="utf-8")
    except (LookupError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return status


if __name__ == "__main__":
    sys.exit(main())
