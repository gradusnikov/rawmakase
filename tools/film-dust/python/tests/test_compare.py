"""Before/after views: a frame healed from a model's confidence, rendered at the size asked."""
import io
import json

import numpy as np
import pytest
import tifffile
from PIL import Image

from conftest import needs_native
from film_dust import compare


@needs_native
def test_after_removes_a_detected_speck_and_before_keeps_it(tmp_path):
    f = "roll/a"
    (tmp_path / "split.json").write_text(json.dumps({"frames": {f: "validation"}, "groups": {}}))
    rng = np.random.default_rng(0)
    x = (0.4 + 0.01 * rng.standard_normal((600, 800))).astype(np.float32)
    x[:30], x[-30:], x[:, :30], x[:, -30:] = 0.01, 0.01, 0.01, 0.01
    x[300:306, 400:406] = 0.05                                   # a speck
    (tmp_path / "canonical" / f).mkdir(parents=True)
    np.save(tmp_path / "canonical" / f / "intensity.npy", x)
    conf = np.zeros_like(x)
    conf[300:306, 400:406] = 1
    (tmp_path / "preds" / "m" / f).mkdir(parents=True)
    tifffile.imwrite(tmp_path / "preds" / "m" / f / "confidence.tif", (conf * 65535).astype(np.uint16))
    d = compare.Frames(tmp_path, "validation")
    assert d.frames == [f] and d.models == ["m"]
    after = np.asarray(Image.open(io.BytesIO(d.view(f, "m", "after", 380, 280, 40, 40, 40, False))).convert("L"))
    before = np.asarray(Image.open(io.BytesIO(d.view(f, "m", "before", 380, 280, 40, 40, 40, False))).convert("L"))
    assert after.shape == (40, 40)
    assert before[20:26, 20:26].mean() > after[20:26, 20:26].mean() + 50     # the speck (light in the positive) is gone
    assert d.healed[(f, "m")][2]["regions"] == 1


def test_a_view_wider_than_the_frame_keeps_its_geometry(tmp_path):
    f = "roll/a"
    (tmp_path / "split.json").write_text(json.dumps({"frames": {f: "validation"}, "groups": {}}))
    x = np.full((600, 800), 0.2, np.float32)
    x[480:] = 0.8                                                         # clear film: the white point
    (tmp_path / "canonical" / f).mkdir(parents=True)
    np.save(tmp_path / "canonical" / f / "intensity.npy", x)
    (tmp_path / "preds" / "m" / f).mkdir(parents=True)
    tifffile.imwrite(tmp_path / "preds" / "m" / f / "confidence.tif", np.zeros((600, 800), np.uint16))
    d = compare.Frames(tmp_path, "validation")
    # Fit in a 1000×600 viewport: scale 1, origin (-100, 0); the frame sits at left 100.
    img = np.asarray(Image.open(io.BytesIO(d.view(f, "m", "before", -100, 0, 1000, 600, 1000, False))).convert("L"))
    assert img.shape == (600, 1000)
    assert img[:, :100].max() < 30 and img[:, 900:].max() < 30          # dark outside the frame
    assert img[:450, 100:900].min() > 30                                 # the whole frame, nothing cropped
