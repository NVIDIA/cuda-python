# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
from urllib.error import HTTPError
from urllib.response import addinfourl

import pytest

from ci.tools import verify_release

TAG = "v12.9.11"
VERSION = "12.9.11"
BINDINGS = "cuda_bindings-12.9.11-cp311-cp311-win_amd64.whl"
METAPACKAGE = "cuda_python-12.9.11-py3-none-any.whl"
DIGEST = hashlib.sha256(b"staged wheel").hexdigest()
ARCHIVE = f"cuda-python-{TAG}.tar.gz"
RELEASE_API = f"https://api.github.com/repos/NVIDIA/cuda-python/releases/tags/{TAG}"
DOWNLOAD = f"https://github.com/NVIDIA/cuda-python/releases/download/{TAG}"


def _pypi_url(component):
    return f"https://pypi.org/pypi/{component}/{VERSION}/json"


def _testpypi_url(component):
    return f"https://test.pypi.org/pypi/{component}/{VERSION}/json"


def _pypi_response(name, digest=DIGEST):
    return {
        "urls": [
            {"filename": name, "digests": {"sha256": digest}, "packagetype": "bdist_wheel", "yanked": False},
        ],
    }


@pytest.fixture
def public_server(monkeypatch):
    responses = {
        _pypi_url("cuda-bindings"): _pypi_response(BINDINGS),
        _pypi_url("cuda-python"): _pypi_response(METAPACKAGE),
        _testpypi_url("cuda-bindings"): _pypi_response(BINDINGS),
        RELEASE_API: {
            "draft": False,
            "tag_name": TAG,
            "assets": [
                {"name": BINDINGS, "digest": f"sha256:{DIGEST}"},
                {"name": METAPACKAGE, "digest": f"sha256:{DIGEST}"},
                {"name": ARCHIVE},
                {"name": f"{ARCHIVE}.sha256sum"},
            ],
        },
        f"{DOWNLOAD}/{ARCHIVE}": b"archive content",
        f"{DOWNLOAD}/{ARCHIVE}.sha256sum": hashlib.sha256(b"archive content").hexdigest().encode(),
    }
    requested = []

    def urlopen(request, *, timeout):
        url = request.full_url
        requested.append(url)
        if url.startswith("https://nvidia.github.io/"):
            return io.BytesIO()
        payload = responses.get(url)
        if payload is None:
            raise HTTPError(url, 404, "Not found", {}, None)
        if isinstance(payload, list):
            payload = payload.pop(0)
        if isinstance(payload, tuple):
            url, payload = payload
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        return addinfourl(io.BytesIO(data), {}, url)

    monkeypatch.setattr(verify_release, "urlopen", urlopen)
    monkeypatch.setattr(verify_release.time, "sleep", lambda _: None)
    return responses, requested


@pytest.mark.agent_authored(model="GPT-6")
def test_dry_run_does_not_probe_public_surfaces(public_server, tmp_path):
    (tmp_path / BINDINGS).write_bytes(b"staged wheel")
    manifest = verify_release.make_manifest(TAG, "cuda-bindings", "dry-run", tmp_path)

    assert manifest["wheels"] == {BINDINGS: DIGEST}
    _, errors = verify_release.verify_manifest(manifest)
    assert errors == []
    assert public_server[1] == []


@pytest.mark.agent_authored(model="GPT-6")
def test_commit_dry_run_does_not_probe_public_surfaces(public_server):
    commit = "a" * 40
    passed, errors = verify_release.verify_manifest({"commit": commit, "component": "cuda-python", "mode": "dry-run"})

    assert passed == [f"Commit dry run for cuda-python at {commit}. Public verification skipped."]
    assert errors == []
    assert public_server[1] == []


@pytest.mark.agent_authored(model="GPT-6")
def test_commit_metadata_cannot_suppress_tagged_verification():
    metadata = {"commit": "a" * 40, "tag": TAG, "component": "cuda-bindings", "mode": "dry-run"}
    with pytest.raises(ValueError, match="Invalid commit dry-run verification metadata"):
        verify_release.verify_manifest(metadata)


@pytest.mark.agent_authored(model="GPT-6")
@pytest.mark.parametrize("digest", [DIGEST, "a" * 64])
def test_automatic_report_compares_selected_release_to_staged_wheels(public_server, digest):
    manifest = {"tag": TAG, "component": "cuda-bindings", "mode": "full-release", "wheels": {BINDINGS: DIGEST}}
    responses, requested = public_server
    responses[_pypi_url("cuda-bindings")] = _pypi_response(BINDINGS, digest)

    _, errors = verify_release.verify_manifest(manifest)
    if digest == DIGEST:
        assert errors == []
    else:
        assert errors == [f"PyPI cuda-bindings {VERSION}: SHA-256 mismatch for {BINDINGS}"]
    assert requested == [
        _testpypi_url("cuda-bindings"),
        _pypi_url("cuda-bindings"),
        f"https://nvidia.github.io/cuda-python/cuda-bindings/{VERSION}/",
        f"https://nvidia.github.io/cuda-python/cuda-bindings/{VERSION}/release/{VERSION}-notes.html",
    ]


@pytest.mark.agent_authored(model="GPT-6")
@pytest.mark.parametrize("redirect", [False, True])
def test_testpypi_verification_requires_wheels_from_testpypi(public_server, redirect):
    manifest = {"tag": TAG, "component": "cuda-bindings", "mode": "full-release", "wheels": {BINDINGS: DIGEST}}
    responses, _ = public_server
    testpypi_url = _testpypi_url("cuda-bindings")
    if redirect:
        pypi_url = _pypi_url("cuda-bindings")
        responses[testpypi_url] = (pypi_url, responses[pypi_url])
        expected_error = "index redirected to https://pypi.org"
    else:
        del responses[testpypi_url]
        expected_error = "HTTP 404"

    passed, errors = verify_release.verify_manifest(manifest)
    assert f"PyPI cuda-bindings {VERSION}: 1 non-yanked wheels" in passed
    assert len(errors) == 1
    assert errors[0].startswith("TestPyPI cuda-bindings")
    assert expected_error in errors[0]


@pytest.mark.agent_authored(model="GPT-6")
def test_paired_body_requires_both_tagged_notes(tmp_path):
    bindings_package = {"package_root": "cuda_bindings_12", "release_version": VERSION}
    for package in ("cuda_bindings_12", "cuda_python"):
        path = tmp_path / package / "docs" / "source" / "release" / f"{VERSION}-notes.rst"
        path.parent.mkdir(parents=True)
        path.write_text(f"{package} release notes", encoding="utf-8")

    body = verify_release.preview_paired_body(TAG, tmp_path, bindings_package)
    assert f"https://nvidia.github.io/cuda-python/cuda-bindings/{VERSION}/release/{VERSION}-notes.html" in body
    assert f"https://nvidia.github.io/cuda-python/{VERSION}/release/{VERSION}-notes.html" in body

    path.unlink()
    with pytest.raises(ValueError, match=r"cuda-python release notes.*\(missing\)"):
        verify_release.preview_paired_body(TAG, tmp_path, bindings_package)


@pytest.mark.agent_authored(model="GPT-6")
def test_automatic_report_retries_missing_wheels_and_fails_if_still_missing(public_server):
    manifest = {"tag": TAG, "component": "cuda-bindings", "mode": "full-release", "wheels": {BINDINGS: DIGEST}}
    responses, requested = public_server
    url = _pypi_url("cuda-bindings")
    responses[url] = [{"urls": []}, _pypi_response(BINDINGS)]

    _, errors = verify_release.verify_manifest(manifest)
    assert errors == []
    assert requested.count(url) == 2

    responses[url] = {"urls": []}
    _, errors = verify_release.verify_manifest(manifest)
    assert len(errors) == 1
    assert f"missing non-yanked wheels: {BINDINGS}" in errors[0]


@pytest.mark.agent_authored(model="GPT-6")
def test_manual_report_checks_both_components_and_downloaded_archive(public_server):
    _, requested = public_server
    passed, errors = verify_release.verify_tag(TAG)
    assert errors == []
    assert _pypi_url("cuda-bindings") in requested
    assert _pypi_url("cuda-python") in requested
    assert f"{DOWNLOAD}/{ARCHIVE}" in requested
    assert f"{DOWNLOAD}/{ARCHIVE}.sha256sum" in requested
    assert f"GitHub release {TAG}: 2 wheels match PyPI" in passed


@pytest.mark.agent_authored(model="GPT-6")
def test_manual_report_fails_for_partial_publication_and_corrupt_archive(public_server):
    responses, _ = public_server
    del responses[_pypi_url("cuda-python")]
    responses[f"{DOWNLOAD}/{ARCHIVE}"] = b"wrong archive content"

    _, errors = verify_release.verify_tag(TAG)
    assert len(errors) == 2
    assert any("PyPI cuda-python" in error and "HTTP 404" in error for error in errors)
    assert any("does not match its published SHA-256 checksum" in error for error in errors)


@pytest.mark.agent_authored(model="GPT-6")
def test_pathfinder_post_release_uses_its_versioned_landing_page(public_server):
    filename = "cuda_pathfinder-1.9.1.post1-py3-none-any.whl"
    pypi_url = "https://pypi.org/pypi/cuda-pathfinder/1.9.1.post1/json"
    manifest = {
        "tag": "cuda-pathfinder-v1.9.1.post1",
        "component": "cuda-pathfinder",
        "mode": "full-release",
        "wheels": {filename: DIGEST},
    }
    responses, requested = public_server
    responses[pypi_url] = _pypi_response(filename)

    _, errors = verify_release.verify_manifest(manifest)
    assert errors == []
    assert requested == [pypi_url, "https://nvidia.github.io/cuda-python/cuda-pathfinder/1.9.1/"]
