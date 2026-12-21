# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from cuda.pathfinder._utils import pycompat
from cuda.pathfinder._utils.find_sub_dirs import find_sub_dirs_cached

_PREDICATES = ("is_file", "is_dir", "exists")


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize("name", _PREDICATES)
def test_unreadable_path_is_reported_as_missing(name, tmp_path, monkeypatch):
    # Before Python 3.14 the Path methods raise here; os.path.isfile() returned False.
    def deny(self):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, name, deny)

    assert getattr(pycompat, name)(tmp_path) is False


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
@pytest.mark.parametrize("name", _PREDICATES)
def test_other_os_errors_still_propagate(name, tmp_path, monkeypatch):
    def fail(self):
        raise OSError(5, "Input/output error", str(self))

    monkeypatch.setattr(Path, name, fail)

    with pytest.raises(OSError, match="Input/output error"):
        getattr(pycompat, name)(tmp_path)


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_find_sub_dirs_skips_an_unreadable_parent(tmp_path, monkeypatch):
    denied = tmp_path / "denied"
    readable = tmp_path / "readable"
    (denied / "lib").mkdir(parents=True)
    (readable / "lib").mkdir(parents=True)
    real_is_dir = Path.is_dir

    def is_dir(self):
        if denied in self.parents:
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    find_sub_dirs_cached.cache_clear()

    assert find_sub_dirs_cached((str(denied), str(readable)), ("lib",)) == [readable / "lib"]
