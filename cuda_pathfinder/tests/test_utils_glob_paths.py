# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from cuda.pathfinder._utils.glob_paths import glob_absolute


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_glob_absolute_matches_wildcards_in_the_remainder(tmp_path):
    (tmp_path / "v9.1" / "include").mkdir(parents=True)
    (tmp_path / "v9.10" / "include").mkdir(parents=True)
    (tmp_path / "other" / "include").mkdir(parents=True)

    result = glob_absolute(tmp_path / "v9.*" / "include")

    assert sorted(result) == [tmp_path / "v9.1" / "include", tmp_path / "v9.10" / "include"]


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_glob_absolute_accepts_a_string_pattern(tmp_path):
    (tmp_path / "nvshmem_12").mkdir()

    assert glob_absolute(str(tmp_path / "nvshmem_*")) == [tmp_path / "nvshmem_12"]


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_glob_absolute_without_a_match_is_empty(tmp_path):
    assert glob_absolute(tmp_path / "missing*") == []


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_glob_absolute_of_a_bare_anchor_is_the_anchor(tmp_path):
    assert glob_absolute(tmp_path.anchor) == [type(tmp_path)(tmp_path.anchor)]


@pytest.mark.agent_authored(model="claude-sonnet-5-5")
def test_glob_absolute_rejects_a_relative_pattern():
    with pytest.raises(ValueError, match="must be absolute"):
        glob_absolute("include/*")
