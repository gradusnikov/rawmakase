"""The frozen operating point: threshold, component contrast filter, pinned pack, and its use in evaluation."""
import json

import numpy as np
import pytest
from PIL import Image

from film_dust import evaluate, operating


def grain(rng, shape=(200, 200)):
    return (0.4 * np.exp(rng.normal(0, 0.03, shape))).astype(np.float32)


def test_the_filter_keeps_dust_and_drops_grain_clumps():
    rng = np.random.default_rng(0)
    x = grain(rng)
    x[50:56, 50:56] *= 0.4            # a dark speck: well below the grain
    conf = np.zeros_like(x)
    conf[50:56, 50:56] = 1
    conf[140:143, 140:143] = 1        # a detection on plain grain
    op = operating.OperatingPoint(pack="p", pack_sha256="x", threshold=0.5, min_contrast=4.0)
    kept = operating.detections(conf, x, op)
    assert kept[52, 52] and not kept[141, 141]
    assert operating.detections(conf, x, operating.OperatingPoint("p", "x")).sum() == conf.astype(bool).sum()


def test_freezing_pins_the_pack(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "dust-model.json").write_text("{}")
    (pack / "model.onnx").write_bytes(b"weights")
    op = operating.freeze(tmp_path / "op.json", pack, 0.5, 4.0, "test")
    assert operating.load(tmp_path / "op.json") == op
    with pytest.raises(SystemExit):
        operating.freeze(tmp_path / "op.json", pack, 0.5, 4.0, "again")      # frozen once
    (pack / "model.onnx").write_bytes(b"other weights")
    with pytest.raises(SystemExit):
        operating.load(tmp_path / "op.json")


def test_evaluation_scores_the_operating_points_detections(tmp_path):
    rng = np.random.default_rng(1)
    work = tmp_path / "work"
    f = "roll/a"
    x = grain(rng, (300, 300))
    x[100:106, 100:106] *= 0.4
    (work / "canonical" / f).mkdir(parents=True)
    np.save(work / "canonical" / f / "intensity.npy", x)
    (work / "canonical" / f / "prepared.json").write_text('{"sha256": "x"}')
    rd = work / "regions" / "validation"
    (rd / "annotations" / "roll").mkdir(parents=True)
    region = {"id": "roll/a-random", "frame": f, "x": 40, "y": 40, "size": 128, "stratum": "random"}
    (rd / "regions.json").write_text(json.dumps({"regions": [region]}))
    ann = np.zeros((128, 128), np.uint8)
    ann[60:66, 60:66] = 1
    Image.fromarray(ann).save(rd / "annotations" / "roll/a-random.label.png")
    from film_dust import crops
    crops.mark_reviewed(rd, ["roll/a-random"], "t")
    conf = np.zeros_like(x)
    conf[100:106, 100:106] = 1
    conf[150:152, 150:152] = 1        # a grain-level false detection
    (work / "preds" / f).mkdir(parents=True)
    np.save(work / "preds" / f / "confidence.npy", conf)
    (work / "split.json").write_text(json.dumps({"groups": {"g": {"frames": [f]}}, "frames": {f: "validation"}}))
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "model.onnx").write_bytes(b"w")
    operating.freeze(tmp_path / "op.json", pack, 0.5, 4.0, "")
    args = (rd / "regions.json", rd / "annotations", work / "split.json", work / "preds", work / "canonical", 0.5, 8, 3.0)
    raw = evaluate.evaluate(*args)
    with pytest.raises(SystemExit):                                      # no provenance: refused
        evaluate.evaluate(*args, operating_point=tmp_path / "op.json")
    other = tmp_path / "other"
    other.mkdir()
    (other / "model.onnx").write_bytes(b"another model")
    operating.record_prediction(work / "preds" / f / "confidence.npy", other, work / "canonical" / f / "prepared.json")
    with pytest.raises(SystemExit):                                      # another pack's prediction: refused
        evaluate.evaluate(*args, operating_point=tmp_path / "op.json")
    operating.record_prediction(work / "preds" / f / "confidence.npy", pack, work / "canonical" / f / "prepared.json")
    filtered = evaluate.evaluate(*args, operating_point=tmp_path / "op.json")
    assert raw["overall"]["found"] == filtered["overall"]["found"] == 1
    assert raw["overall"]["false"] == 1 and filtered["overall"]["false"] == 0
    assert filtered["operating_point"]["min_contrast"] == 4.0
