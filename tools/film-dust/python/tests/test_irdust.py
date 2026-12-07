"""The RGB+IR dust estimator's registration gate, estimate, sham and injection checks."""
import os

import numpy as np
import pytest

from film_dust import irdust

needs_native = pytest.mark.skipif(not os.environ.get("FILM_DUST_BIN") and not os.path.exists(
    os.path.join(os.path.dirname(__file__), "../../../../target/release/film-dust")), reason="native film-dust")


def test_registration_needs_enough_agreeing_windows():
    win = lambda dy, dx: {"dy": dy, "dx": dx}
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
