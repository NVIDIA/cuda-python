# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the latest-drivers pins in ci/test-matrix.yml against NVIDIA's releases.

DRIVER: 'latest' rows install the driver pinned for their GPU in
latest-drivers. This asks NVIDIA's driver download lookup which driver it
offers for each GPU those rows use, and reports pins that a newer driver has
superseded.

    python -m ci.tools.check_latest_drivers           # report only
    python -m ci.tools.check_latest_drivers --hash    # also hash new installers
    python -m ci.tools.check_latest_drivers --verify  # recompute pinned hashes

``--hash`` downloads each newer installer and prints its SHA-256 for the
replacement entry. ``--verify`` downloads every pinned installer and checks
its hash, for reviewing a pin bump. Installer URLs are built from the version
by ``select_test_matrix.installer_url``, as CI builds them.

Exit status: 0 when every pin is current (and verified), 1 when a pin is
stale or a hash does not match, 2 on lookup errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .select_test_matrix import installer_url, installs_pinned_driver, is_data_center_gpu, latest_driver_entry

MATRIX_PATH = Path(__file__).resolve().parents[1] / "test-matrix.yml"
LOOKUP_URL = "https://gfwsl.geforce.com/services_toolkit/services/com/nvidia/services/AjaxDriverService.php"

# NVIDIA download-lookup (product series, product) IDs for each matrix GPU
# label, from https://www.nvidia.com/Download/API/lookupValueSearch.aspx
# (TypeID=2 lists series, TypeID=3&ParentID=<series> lists products).
PRODUCTS: dict[str, tuple[int, int]] = {
    "a100": (118, 923),  # NVIDIA A100
    "gh200": (114, 1034),  # GH200
    "h100": (126, 994),  # NVIDIA H100 PCIe
    "h200": (126, 1062),  # NVIDIA H200 NVL
    "l4": (128, 1009),  # L4
    "rtx2080": (107, 879),  # GeForce RTX 2080
    "rtx4090": (127, 995),  # NVIDIA GeForce RTX 4090
    "rtxpro6000": (119, 1081),  # NVIDIA RTX PRO 6000 Blackwell Server Edition
    "t4": (110, 883),  # Tesla T4
    "v100": (105, 857),  # Tesla V100
}

# GPUs the lookup offers no driver for ("HGX GB300" (114, 1096) lists no
# downloads). Their entry is checked through the entry's other GPUs.
NOT_IN_LOOKUP = frozenset({"gb300"})

# Download-lookup operating-system IDs (TypeID=4).
OS_IDS = {
    ("linux", "amd64"): 12,  # Linux 64-bit
    ("linux", "arm64"): 124,  # Linux aarch64
    ("windows", "amd64"): 57,  # Windows 10 64-bit
}

VERSION_IN_URL = re.compile(r"/(\d+\.\d+(?:\.\d+)?)/[^/]+$")


def open_https(url: str, timeout: int):
    if urllib.parse.urlparse(url).scheme != "https":
        raise ValueError(f"refusing non-HTTPS URL {url!r}")
    return urllib.request.urlopen(url, timeout=timeout)  # noqa: S310 -- scheme checked above


def parse_version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def version_from_url(url: str) -> str:
    """Return the driver version from an installer URL's directory.

    The lookup's own Version field is not usable for Linux (it reports
    580.196.11 as "580.1960"), but every installer lives in a directory
    named for its full version.
    """
    match = VERSION_IN_URL.search(urllib.parse.urlparse(url).path)
    if match is None:
        raise ValueError(f"no driver version in installer URL {url!r}")
    return match.group(1)


def fetch_offered_versions(gpu: str, platform: str, arch: str) -> list[str]:
    """Return the non-beta driver versions NVIDIA's lookup offers, newest first."""
    psid, pfid = PRODUCTS[gpu]
    params = {
        "func": "DriverManualLookup",
        "psid": psid,
        "pfid": pfid,
        "osID": OS_IDS[(platform, arch)],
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
    versions = []
    for item in payload.get("IDS", []):
        info = item["downloadInfo"]
        # Unmatched queries return one placeholder with Success "0".
        if info.get("Success") != "1" or info.get("IsBeta") == "1":
            continue
        versions.append(version_from_url(info["DownloadURL"]))
    if not versions:
        raise LookupError(f"NVIDIA's driver lookup offers no driver for {gpu} on {platform}/{arch}")
    return sorted(set(versions), key=parse_version, reverse=True)


def latest_rows(matrix: dict[str, Any], platform: str) -> set[tuple[str, str]]:
    """Return the (GPU, ARCH) pairs of rows that install a latest-drivers pin."""
    pairs = set()
    for rows in matrix[platform].values():
        for row in rows:
            if installs_pinned_driver(row, platform):
                pairs.add((str(row["GPU"]), str(row["ARCH"])))
    return pairs


@dataclass
class EntryStatus:
    platform: str
    entry: dict[str, Any]
    arch: str
    gpus: list[str]
    data_center: bool
    offered: str  # newest driver the lookup offers for every GPU of the entry

    @property
    def pinned(self) -> str:
        return self.entry["VERSION"]

    @property
    def pinned_sha256(self) -> str:
        return self.entry["SHA256"][self.arch]

    @property
    def stale(self) -> bool:
        return parse_version(self.offered) > parse_version(self.pinned)

    def url(self, version: str) -> str:
        return installer_url(self.platform, self.arch, version, data_center=self.data_center)


def check(matrix: dict[str, Any], fetch=fetch_offered_versions) -> list[EntryStatus]:
    statuses = []
    for platform, entries in matrix["latest-drivers"].items():
        groups: dict[tuple[int, str], list[str]] = {}
        for gpu, arch in sorted(latest_rows(matrix, platform)):
            if gpu not in PRODUCTS and gpu not in NOT_IN_LOOKUP:
                raise LookupError(f"no NVIDIA lookup IDs for GPU {gpu!r}; add it to PRODUCTS in {__file__}")
            entry = latest_driver_entry(entries, gpu)
            if arch not in entry["SHA256"]:
                raise LookupError(f"latest-drivers entry {entry['VERSION']} has no {arch} SHA256 for GPU {gpu!r}")
            groups.setdefault((entries.index(entry), arch), []).append(gpu)
        for (index, arch), gpus in sorted(groups.items()):
            version = entries[index]["VERSION"]
            # One entry has one installer, so its GPUs must share a driver line.
            lines = {is_data_center_gpu(gpu) for gpu in gpus}
            if len(lines) != 1:
                raise LookupError(
                    f"latest-drivers entry {version} mixes data-center and desktop GPUs ({', '.join(gpus)}) on {arch}"
                )
            # The pin has to suit every GPU of the entry, so the candidate is
            # the oldest of the per-GPU newest offers.
            looked_up = [gpu for gpu in gpus if gpu not in NOT_IN_LOOKUP]
            if not looked_up:
                raise LookupError(f"no GPU of {platform}/{arch} entry {version} has lookup IDs")
            newest = [fetch(gpu, platform, arch)[0] for gpu in looked_up]
            offered = min(newest, key=parse_version)
            statuses.append(EntryStatus(platform, entries[index], arch, gpus, lines.pop(), offered))
    return statuses


def sha256_of_url(url: str) -> str:
    digest = hashlib.sha256()
    with open_https(url, timeout=600) as response:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def report(statuses: list[EntryStatus], *, hash_new: bool, verify: bool) -> int:
    status = 0
    for item in statuses:
        label = f"{item.platform}/{item.arch} {', '.join(item.gpus)}"
        if item.stale:
            status = 1
            print(f"STALE   {label}: pinned {item.pinned}, NVIDIA offers {item.offered}")
            print(f"        new installer: {item.url(item.offered)}")
            if hash_new:
                print(f"        SHA256 {item.arch}: '{sha256_of_url(item.url(item.offered))}'")
        elif parse_version(item.offered) < parse_version(item.pinned):
            print(f"NOTE    {label}: pinned {item.pinned} is newer than NVIDIA's lookup offers ({item.offered})")
        else:
            print(f"CURRENT {label}: {item.pinned}")
        if verify:
            url = item.url(item.pinned)
            actual = sha256_of_url(url)
            if actual == item.pinned_sha256:
                print(f"        verified {url}")
            else:
                status = 1
                print(f"        SHA-256 MISMATCH for {url}: computed {actual}")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hash", action="store_true", help="download newer installers and print their SHA-256")
    parser.add_argument("--verify", action="store_true", help="download pinned installers and check their SHA-256")
    args = parser.parse_args()

    matrix = yaml.safe_load(MATRIX_PATH.read_text(encoding="utf-8"))
    try:
        return report(check(matrix), hash_new=args.hash, verify=args.verify)
    except (LookupError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
