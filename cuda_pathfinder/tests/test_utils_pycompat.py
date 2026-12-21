# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
from pathlib import Path

import pytest

from cuda.pathfinder._utils import pycompat
from cuda.pathfinder._utils.find_sub_dirs import find_sub_dirs_cached
from cuda.pathfinder._utils.pycompat import is_dir, is_file

_ERRNOS = [errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM, errno.ELOOP, errno.EIO]


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_predicates_report_real_files_and_directories(tmp_path):
    file_path = tmp_path / "f"
    file_path.write_text("x", encoding="utf-8")

    assert is_file(file_path) and not is_dir(file_path)
    assert is_dir(tmp_path) and not is_file(tmp_path)
    assert not is_file(tmp_path / "missing") and not is_dir(tmp_path / "missing")


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize("name", ["is_file", "is_dir"])
@pytest.mark.parametrize("err", _ERRNOS)
def test_path_that_cannot_be_examined_is_reported_as_absent(name, err, tmp_path, monkeypatch):
    # Like os.path.isfile()/isdir(); before Python 3.14 the Path methods raise for some of these.
    def fail(self):
        raise OSError(err, "injected", str(self))

    monkeypatch.setattr(Path, name, fail)

    assert getattr(pycompat, name)(tmp_path) is False


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_find_sub_dirs_skips_an_unreadable_parent(tmp_path, monkeypatch):
    denied = tmp_path / "denied"
    readable = tmp_path / "readable"
    (denied / "lib").mkdir(parents=True)
    (readable / "lib").mkdir(parents=True)
    real_is_dir = Path.is_dir

    def is_dir(self):
        if denied in self.parents:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    find_sub_dirs_cached.cache_clear()

    assert find_sub_dirs_cached((str(denied), str(readable)), ("lib",)) == [readable / "lib"]
