"""The RGB+IR dust estimator's registration gate, estimate, sham and injection checks."""
import os

import numpy as np
from scipy import ndimage
import pytest

from film_dust import irdust

needs_native = pytest.mark.skipif(not os.environ.get("FILM_DUST_BIN") and not os.path.exists(
    os.path.join(os.path.dirname(__file__), "../../../../target/release/film-dust")), reason="native film-dust")


def test_registration_needs_enough_agreeing_windows():
    win = lambda dy, dx, c=0.9: {"dy": dy, "dx": dx, "correlation": c}
    good = irdust.registration_quality({"shift": [-1.8, 0.0], "windows": [win(-1.7, 0.1), win(-1.9, -0.2), win(-1.8, 0.3)]})
    assert good["reliable"] and good["spread"] < 0.5
    assert not irdust.registration_quality({"shift": [-3.4, -1.5], "windows": [win(-3.4, -1.5)]})["reliable"]
    spread = irdust.registration_quality({"shift": [0, 0], "windows": [win(0, 0), win(0, 0), win(0, 3)]})
    assert not spread["reliable"]
    assert not irdust.registration_quality({"shift": None, "windows": []})["reliable"]


def test_a_mask_moves_onto_the_visible_and_widens_by_its_uncertainty():
    m = np.zeros((20, 20), bool)
    m[10, 10] = True
    out = irdust.registered(m, {"shift": [-1.8, 0.2], "spread": 0.0})
    assert out[8, 10] and not out[10, 10]                      # moved up two rows
    wide = irdust.registered(m, {"shift": [0, 0], "spread": 0.8})
    assert wide.sum() > 1 and wide[10, 10]


def test_the_estimate_is_zero_where_nothing_changed_and_the_attenuation_where_dust_was():
    rng = np.random.default_rng(0)
    clean = 0.4 + 0.02 * rng.random((64, 64, 3))
    a = np.zeros((64, 64))
    a[20:40, 20:40] = 0.5
    est, valid = irdust.estimate(clean * (1 - a[..., None]), clean)
    assert valid.all()
    assert abs(np.nanmean(est[25:35, 25:35]) - 0.5) < 0.01 and abs(np.nanmean(est[:10, :10])) < 1e-9
    clipped = clean.copy()
    clipped[0, 0] = 0.99
    assert not irdust.estimate(clipped, clean)[1][0, 0]        # a clipped sample isn't read


@needs_native
def test_sham_repairs_measure_healer_error_and_injected_dust_is_recovered(monkeypatch):
    if not os.environ.get("FILM_DUST_BIN"):
        monkeypatch.setenv("FILM_DUST_BIN", os.path.join(os.path.dirname(__file__), "../../../../target/release/film-dust"))
    rng = np.random.default_rng(1)
    crop = (0.35 * np.exp(rng.normal(0, 0.04, (irdust.CROP, irdust.CROP))))[..., None] * np.array([1.0, 0.9, 0.8])
    rows = irdust.sham(crop, irdust.shapes(rng, 10, irdust.CROP))
    assert len(rows) >= 8 and all(r["level"] == "mid" and r["texture"] == "flat" for r in rows)
    assert max(r["max"] for r in rows) < 0.35                    # grain-level healer error, no dust
    t = irdust.thresholds(rows, 0.9)
    assert set(t) == {"mid/flat"}
    att = np.zeros((irdust.CROP, irdust.CROP))
    yy, xx = np.mgrid[:irdust.CROP, :irdust.CROP]
    att[np.hypot(yy - 256, xx - 256) < 8] = 0.8
    res = irdust.inject(crop, att, threshold=0.4)
    assert res["iou"] > 0.7 and abs(res["bias"]) < 0.15



def test_weak_windows_dont_count_toward_registration():
    win = lambda dy, dx, c: {"dy": dy, "dx": dx, "correlation": c}
    q = irdust.registration_quality({"shift": [0, 0], "windows": [win(0, 0, 0.9), win(0.1, 0, 0.01), win(0, 0.1, 0.01)]})
    assert q["windows"] == 1 and not q["reliable"]


def test_a_single_small_candidate_keeps_a_crop_out():
    m = np.zeros((600, 600), bool)
    m[302, 302] = True
    cand = irdust.registered(m, {"shift": [0, 0], "spread": 0.0})
    assert irdust.clean_boxes(cand, (0, 0, 600, 600), np.random.default_rng(42), 3) == []


@needs_native
def test_a_diagonal_strand_is_one_sham_observation(monkeypatch):
    if not os.environ.get("FILM_DUST_BIN"):
        monkeypatch.setenv("FILM_DUST_BIN", os.path.join(os.path.dirname(__file__), "../../../../target/release/film-dust"))
    crop = np.full((64, 64, 3), 0.3)
    req = np.zeros((64, 64), bool)
    for k in range(15):
        req[20 + k, 20 + k] = True
    rows = irdust.sham(crop, req)
    assert len(rows) == 1 and rows[0]["shapes"] >= 1 and rows[0]["pixels"] > 15


@needs_native
def test_extraction_keeps_isolated_calibrated_dust_on_flat_film(monkeypatch):
    if not os.environ.get("FILM_DUST_BIN"):
        monkeypatch.setenv("FILM_DUST_BIN", os.path.join(os.path.dirname(__file__), "../../../../target/release/film-dust"))
    rng = np.random.default_rng(3)
    crop = (0.35 * np.exp(rng.normal(0, 0.03, (irdust.CROP, irdust.CROP))))[..., None] * np.array([1.0, 0.9, 0.8])
    att = np.zeros((irdust.CROP, irdust.CROP))
    yy, xx = np.mgrid[:irdust.CROP, :irdust.CROP]
    att[np.hypot(yy - 200, xx - 200) < 6] = 0.7
    att[np.hypot(yy - 200, xx - 223) < 3] = 0.7          # a separate region a few pixels away: neither is isolated
    att[np.hypot(yy - 380, xx - 300) < 5] = 0.6
    damaged = crop * (1 - att[..., None])
    request = ndimage.binary_dilation(att > 0, iterations=2)
    found, outcome = irdust.extract_crop(damaged, request, {"mid/flat": 0.14})
    assert len(found) == 1                              # the isolated one only
    f = found[0]
    assert f["level"] == "mid" and f["trusted_px"] > 40 and abs(f["peak"] - 0.6) < 0.15


def _candidates(tmp_path):
    import hashlib, json
    d = tmp_path / "cand"
    d.mkdir()
    dot = np.zeros((9, 9), np.float32)
    dot[3:6, 3:6] = 0.5
    rod = np.zeros((5, 30), np.float32)
    rod[2, 2:28] = 0.6
    arrays, cands = {}, []
    for i, (att, ans) in enumerate(((dot, "accept"), (rod, "accept"), (dot, "reject"))):
        cid = f"Image 001#{i}"
        k = cid.replace("#", "_")
        arrays[k + "_att"] = att
        arrays[k + "_trusted"] = att > 0.2
        cands.append({"id": cid, "frame": "plustek-color/Image 001", "partition": "train", "box": [0, 0, att.shape[1], att.shape[0]],
                      "peak": float(att.max()), "level": "mid", "att_sha256": hashlib.sha256(att.tobytes()).hexdigest()})
    np.savez_compressed(d / "candidates.npz", **arrays)
    (d / "manifest.json").write_text(json.dumps({"candidates": cands}))
    return d, {"generation": irdust.review_generation(d),
               "decisions": {c["id"]: a for c, a in zip(cands, ("accept", "accept", "reject"))}}


def test_the_library_holds_accepted_measured_dust_only(tmp_path):
    from film_dust import exemplars
    d, answers = _candidates(tmp_path)
    doc = irdust.build_library(d, answers, tmp_path / "lib")
    assert doc["review"] == {"accept": 2, "reject": 1}
    lib = exemplars.load_library(tmp_path / "lib", "train")
    assert len(lib["Dust"]) == 1 and len(lib["Short hair"]) == 1
    assert abs(lib["Dust"][0][1].max() - 0.5) < 1e-6           # measured, not normalised
    with pytest.raises(SystemExit):
        irdust.build_library(d, answers, tmp_path / "lib")      # written once


def test_scanner_exemplars_render_as_measured_and_only_when_asked(tmp_path):
    from dataclasses import replace
    from film_dust import defects, exemplars
    d, answers = _candidates(tmp_path)
    irdust.build_library(d, answers, tmp_path / "lib")
    scanner = exemplars.load_library(tmp_path / "lib", "train")
    m = defects.DefectModel(exemplar_share=1.0)
    blob = {"family": "dust", "class": "Dust", "x": 50.0, "y": 50.0, "opacity": 0.4, "defocus_px": 0.0,
            "soft": False, "scale_jitter": 1.0, "angle": 0.0, "flip": False}
    film = {"Dust": [("f#1", np.ones((6, 6), np.float32))]}
    a0, r0 = defects.render([blob], 100, defects.SCANNER_PX_PER_MM, m, film, lambda k: np.random.default_rng(k))
    a1, r1 = defects.render([blob], 100, defects.SCANNER_PX_PER_MM, m, film, lambda k: np.random.default_rng(k), scanner)
    assert np.array_equal(a0, a1) and r0 == r1                  # share 0: unchanged, scanner library or not
    on = replace(m, scanner_share=1.0)
    a2, r2 = defects.render([blob], 100, defects.SCANNER_PX_PER_MM, on, film, lambda k: np.random.default_rng(k), scanner)
    assert r2[0]["shape"] == "scanner-exemplar" and r2[0]["opacity"] == 1.0
    assert abs(a2.max() - 0.5) < 0.05                           # its measured attenuation, not 0.4 x a shape



def test_a_decision_never_carries_over_to_re_extracted_content(tmp_path):
    import hashlib, json
    d, answers = _candidates(tmp_path)
    manifest = json.loads((d / "manifest.json").read_text())
    arrays = dict(np.load(d / "candidates.npz"))
    bigger = np.full((6, 6), 0.8, np.float32)                    # new content under an old id
    arrays["Image 001_0_att"] = bigger
    manifest["candidates"][0]["att_sha256"] = hashlib.sha256(bigger.tobytes()).hexdigest()
    np.savez_compressed(d / "candidates.npz", **arrays)
    (d / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit):
        irdust.build_library(d, answers, tmp_path / "lib")
    with pytest.raises(SystemExit):
        irdust.build_library(d, answers["decisions"], tmp_path / "lib2")   # bare decisions: refused
