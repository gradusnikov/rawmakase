import json

import pytest

from film_dust import split


def manifest(sessions, dups=()):
    frames = []
    for i, s in enumerate(sessions):
        frames.append({"id": f"f{i:02d}", "session": s, "header": {}, "possible_duplicates": []})
    for a, b in dups:
        frames[a]["possible_duplicates"].append(frames[b]["id"])
    return {"frames": frames}


def test_groups_never_cross_splits_and_rescans_stay_together(tmp_path):
    sessions = [f"s{i // 5}" for i in range(100)]
    m = manifest(sessions, dups=[(0, 99)])  # a rescan across two sessions merges them
    result = split.make(m, tmp_path / "split.json", seed=3)
    assert split.check_isolation(result) == []
    assert result["frames"]["f00"] == result["frames"]["f99"]
    assert sum(result["counts"].values()) == 100
    assert result["counts"]["test"] >= 10 and result["counts"]["validation"] >= 10
    assert not result["exploratory"]


def test_a_split_is_made_once(tmp_path):
    m = manifest([f"s{i}" for i in range(6)])
    split.make(m, tmp_path / "split.json", seed=0)
    with pytest.raises(SystemExit):
        split.make(m, tmp_path / "split.json", seed=0)
    split.make(m, tmp_path / "split.json", seed=0, force=True)
    assert len(list(tmp_path.glob("split.replaced-*.json"))) == 1


def test_too_few_groups_is_exploratory(tmp_path):
    result = split.make(manifest(["one"] * 15), tmp_path / "s.json", seed=0)
    assert result["exploratory"]
    assert set(result["frames"].values()) == {"train"}


def test_overrides_assign_groups(tmp_path):
    m = manifest(["day"] * 9)
    groups = {f"f{i:02d}": f"roll{i % 3}" for i in range(9)}
    result = split.make(m, tmp_path / "s.json", seed=1, overrides=groups)
    assert len(result["groups"]) == 3
    assert split.check_isolation(result) == []
