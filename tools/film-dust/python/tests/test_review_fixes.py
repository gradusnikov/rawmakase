"""Regressions for the first review's findings."""
import json

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from film_dust import LABEL_IGNORE, evaluate, inventory, labels, registration, train


def test_frames_with_the_same_name_in_two_folders_stay_two_frames(tmp_path):
    for roll in ("roll-a", "roll-b"):
        (tmp_path / roll).mkdir()
        tifffile.imwrite(tmp_path / roll / "Image 001.tif", np.zeros((8, 8, 3), np.uint16))
    m = inventory.inventory(tmp_path, use_native=False)
    assert sorted(f["id"] for f in m["frames"]) == ["roll-a/Image 001", "roll-b/Image 001"]


def test_an_offset_beyond_the_search_is_not_measured():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.01, (128, 128))
    a[60:66, 60:66] += 1
    weight = np.ones_like(a)
    near = registration.best_shift(a, np.roll(a, -3, 0), weight)
    assert near is not None and abs(near[0] - 3) < 0.2
    assert registration.best_shift(a, np.roll(a, -registration.SEARCH - 2, 0), weight) is None


def ir_fixture(tmp_path, frames):
    base = tmp_path
    split = {"frames": {f: "train" for f in frames}, "groups": {}}
    (base / "split.json").write_text(json.dumps(split))
    for f in frames:
        (base / "canonical" / f).mkdir(parents=True)
        (base / "labels" / f).mkdir(parents=True)
        np.save(base / "canonical" / f / "intensity.npy", np.full((64, 64), 0.5, np.float32))
        np.save(base / "labels" / f / "labels.npy", np.zeros((64, 64), np.uint8))
        (base / "labels" / f / "meta.json").write_text(json.dumps({"usable": True}))
    return {"split": "split.json", "canonical": "canonical", "labels": "labels"}


def test_excluded_frames_are_not_sampled_and_default_crops_apply(tmp_path):
    cfg = ir_fixture(tmp_path, ["bad", "good"])
    crops = train.IrCrops({**cfg, "exclude": ["bad"], "crops": None}, tmp_path)
    assert [f[0] for f in crops.frames] == ["good"]
    x, y = crops.sample(np.random.default_rng(0), 32)
    assert x.shape == y.shape == (32, 32)
    with pytest.raises(SystemExit):
        train.IrCrops({**cfg, "exclude": ["missing"]}, tmp_path)


def test_a_frame_without_enough_labels_fails_clearly(tmp_path):
    cfg = ir_fixture(tmp_path, ["a"])
    np.save(tmp_path / "labels" / "a" / "labels.npy", np.full((64, 64), LABEL_IGNORE, np.uint8))
    crops = train.IrCrops(cfg, tmp_path)
    with pytest.raises(SystemExit):
        crops.sample(np.random.default_rng(0), 32)


def test_a_prediction_touching_ignored_pixels_is_not_counted():
    a = np.zeros((32, 32), np.uint8)
    a[12:16, 12:16] = 2
    c = np.zeros((32, 32), np.float32)
    c[13:15, 10:14] = 0.9
    r = evaluate.score_region(a, c, 0.5, halo=2, tolerance=3)
    assert r["false"] == 0


def test_labels_with_no_trusted_pixel_are_unusable(tmp_path):
    can, ir = tmp_path / "can", tmp_path / "ir"
    can.mkdir()
    ir.mkdir()
    np.save(can / "intensity.npy", np.full((40, 40), 0.5, np.float32))
    np.save(ir / "score.npy", np.ones((40, 40), np.float32))
    np.save(ir / "film.npy", np.ones((40, 40), np.uint8))
    (ir / "meta.json").write_text(json.dumps({"ir_analysis": {
        "refusal": None, "thresholds": {"strict": 0.6, "candidate": 0.85, "repair": 0.7}}}))
    meta = labels.make(can, ir, tmp_path / "out", labels.Policy(edge_band=30), [0.0, 0.0])
    assert not meta["usable"] and not (tmp_path / "out" / "labels.npy").exists()


def test_an_unsuitable_frame_never_hides_a_viable_one(tmp_path):
    cfg = ir_fixture(tmp_path, ["a", "b"])
    np.save(tmp_path / "labels" / "a" / "labels.npy", np.full((64, 64), LABEL_IGNORE, np.uint8))
    crops = train.IrCrops({**cfg, "crops": {"clean": 1}}, tmp_path)
    for seed in range(200):
        x, y = crops.sample(np.random.default_rng(seed), 32)
        assert (y != LABEL_IGNORE).mean() >= 0.5
