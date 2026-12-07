import json

import numpy as np

from film_dust import LABEL_CLEAN, LABEL_DEFECT, LABEL_IGNORE, labels

H, W = 240, 320


def fixture(tmp_path, refusal=None):
    rng = np.random.default_rng(0)
    can, ir = tmp_path / "can", tmp_path / "ir"
    can.mkdir()
    ir.mkdir()
    intensity = (0.4 + rng.normal(0, 0.002, (H, W))).astype(np.float32)
    score = np.ones((H, W), np.float32)
    # A visible speck.
    intensity[100:105, 100:105] *= 0.3
    score[100:105, 100:105] = 0.3
    # A weak candidate.
    score[150:153, 200:203] = 0.8
    # A long thin unreviewed structure (hair or scratch).
    score[60, 80:160] = 0.4
    intensity[60, 80:160] *= 0.5
    # An IR-only speck, invisible in the visible.
    score[180:183, 80:83] = 0.3
    film = np.zeros((H, W), np.uint8)
    film[10:-10, 10:-10] = 1
    np.save(can / "intensity.npy", intensity)
    np.save(ir / "score.npy", score)
    np.save(ir / "film.npy", film)
    (ir / "meta.json").write_text(json.dumps({"ir_analysis": {
        "refusal": refusal, "thresholds": {"strict": 0.6, "candidate": 0.85, "repair": 0.7}}}))
    return can, ir


def policy():
    return labels.Policy(edge_band=8)


def test_three_states(tmp_path):
    can, ir = fixture(tmp_path)
    meta = labels.make(can, ir, tmp_path / "out", policy(), [0.0, 0.0])
    lab = np.load(tmp_path / "out" / "labels.npy")
    assert meta["usable"]
    assert lab[102, 102] == LABEL_DEFECT
    assert lab[151, 201] == LABEL_IGNORE, "a weak candidate is never clean"
    assert lab[60, 120] == LABEL_IGNORE, "an unreviewed elongated structure is ignored"
    assert lab[181, 81] == LABEL_IGNORE, "a defect invisible in the input is ignored"
    assert lab[102, 107] == LABEL_IGNORE, "a band around positives is ignored"
    assert lab[5, 5] == LABEL_IGNORE and lab[12, 12] == LABEL_IGNORE, "outside and at the film's edge"
    assert lab[200, 250] == LABEL_CLEAN


def test_reviewed_hair_becomes_positive(tmp_path):
    can, ir = fixture(tmp_path)
    labels.make(can, ir, tmp_path / "a", policy(), [0.0, 0.0])
    comps = json.loads((tmp_path / "a" / "components.json").read_text())
    hair = next(c for c in comps if c["class"] == "elongated-unreviewed")
    labels.make(can, ir, tmp_path / "b", policy(), [0.0, 0.0], review={hair["id"]: "hair"})
    lab = np.load(tmp_path / "b" / "labels.npy")
    assert lab[60, 120] == LABEL_DEFECT


def test_refused_or_unregistered_frames_have_no_labels(tmp_path):
    can, ir = fixture(tmp_path, refusal="Holder")
    meta = labels.make(can, ir, tmp_path / "out", policy(), [0.0, 0.0])
    assert not meta["usable"] and not (tmp_path / "out" / "labels.npy").exists()
    (tmp_path / "x").mkdir()
    can2, ir2 = fixture(tmp_path / "x")
    assert not labels.make(can2, ir2, tmp_path / "o2", policy(), None)["usable"]
    assert not labels.make(can2, ir2, tmp_path / "o3", policy(), [5.0, 0.0])["usable"]


def test_the_registration_shift_moves_the_infrared(tmp_path):
    can, ir = fixture(tmp_path)
    labels.make(can, ir, tmp_path / "out", policy(), [2.0, 0.0])
    lab = np.load(tmp_path / "out" / "labels.npy")
    assert lab[106, 102] == LABEL_DEFECT
