"""FILM-AA exemplar extraction and the generator-3 defect model."""
import json

import numpy as np
from PIL import Image

from film_dust import defects, exemplars


def scene(rng, h=200, w=240):
    yy, xx = np.mgrid[0:h, 0:w]
    img = 0.1 + 0.0004 * xx + rng.normal(0, 0.01, (h, w))  # a gradient and grain-like noise
    return img


def poly(cx, cy, r):
    return np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]], float)


def test_extraction_recovers_a_blob_and_keeps_neighbours_out():
    rng = np.random.default_rng(0)
    img = scene(rng)
    yy, xx = np.mgrid[0:200, 0:240]
    img[(yy - 100) ** 2 + (xx - 100) ** 2 <= 16] += 0.5     # the artifact
    img[(yy - 100) ** 2 + (xx - 118) ** 2 <= 9] += 0.8      # a neighbouring speck
    anns = [{"index": 0, "class": "Dust", "points": poly(100, 100, 8)},
            {"index": 1, "class": "Dust", "points": poly(118, 100, 6)},
            {"index": 2, "class": "Scratch", "points": poly(30, 30, 10)},
            {"index": 3, "class": "Dust", "points": poly(36, 36, 5)},       # beside the scratch
            {"index": 4, "class": "Dirt", "points": poly(2, 150, 6)}]       # at the border
    out = {r["index"]: r for r in exemplars.extract_scan(img, anns, exemplars.ExtractConfig())}
    m = out[0]["mask"]
    assert 30 < (m > 0.5).sum() < 70, "about the blob's 49 pixels"
    assert out[0]["contrast_snr"] > 20
    # The neighbour lies inside the first polygon's background ring but is excluded from it,
    # so the background estimate stays near the gradient, not raised by the bright speck.
    assert abs(out[0]["background_level"] - img[90:110, 80:92].mean()) < 0.05
    assert out[2]["rejected"] == "scratch"
    assert out[3]["rejected"] == "near a scratch"
    assert out[4]["rejected"] == "touches the image border"


def test_annotation_transforms_apply_before_geometry(tmp_path):
    (tmp_path / "Scan (8).json").write_text(json.dumps({"0": {"points": [{"x": 10, "y": 10}, {"x": 20, "y": 10},
                                                                          {"x": 20, "y": 20}], "label": {"name": "Dust"}}}))
    pts = exemplars.polygons(tmp_path / "Scan (8).json", exemplars.DEFAULT_TRANSFORMS["Scan (8)"])[0]["points"]
    assert pts.tolist() == [[15, 15], [30, 15], [30, 30]]


def test_resampling_keeps_attenuation_mass():
    mask = np.zeros((20, 20))
    mask[5:15, 8:12] = 1.0
    for scale, angle in ((1.0, 0.0), (0.36, 0.7), (1.03, 2.0)):
        out = defects.resample(mask, scale, angle, False, (0.3, 0.6))
        assert abs(out.sum() - mask.sum() * scale ** 2) < 0.05 * mask.sum() * scale ** 2 + 0.5


def model(share):
    return defects.DefectModel(exemplar_share=share, densities=[{"dust": 1.0, "hair": 0.1}],
                               class_weights={"dust": {"Dust": 0.7, "Dirt": 0.3}, "hair": {"Short hair": 0.7, "Long hair": 0.3}})


def library():
    blob = np.zeros((9, 9), np.float32)
    blob[2:7, 2:7] = 1
    strand = np.zeros((5, 60), np.float32)
    strand[2, :] = 1
    return {"Dust": [("s#1", blob)], "Dirt": [("s#2", blob)], "Short hair": [("s#3", strand)], "Long hair": [("s#4", strand)]}


def test_arms_differ_only_in_shape():
    out = {}
    for share in (0.0, 0.7):
        rng = np.random.default_rng(5)
        placed = defects.layout(rng, 1200, defects.SCANNER_PX_PER_MM, model(share))
        att, rec = defects.render(placed, 1200, defects.SCANNER_PX_PER_MM, model(share), library(),
                                  lambda k: np.random.default_rng([9, k]))
        out[share] = (att, rec)
    a, b = out[0.0][1], out[0.7][1]
    assert len(a) == len(b) > 5
    keys = ("class", "x", "y", "opacity", "defocus_px", "angle")
    assert [[d[k] for k in keys] for d in a] == [[d[k] for k in keys] for d in b]
    assert {d["shape"] for d in a} == {"procedural"} and "exemplar" in {d["shape"] for d in b}
    assert not np.array_equal(out[0.0][0], out[0.7][0])


def test_counts_scale_with_film_area():
    counts = {}
    for ppmm in (defects.SCANNER_PX_PER_MM, 50.0):
        rng = np.random.default_rng(0)
        m = defects.DefectModel(densities=[{"dust": 1.0, "hair": 0.0}], density_jitter=0.0,
                                class_weights=model(0).class_weights)
        counts[ppmm] = np.mean([len(defects.layout(rng, 512, ppmm, m)) for _ in range(30)])
    ratio = counts[50.0] / counts[defects.SCANNER_PX_PER_MM]
    assert abs(ratio - (defects.SCANNER_PX_PER_MM / 50.0) ** 2) < 1.0


def test_a_defect_outside_the_canvas_still_reaches_in():
    d = [{"family": "hair", "class": "Long hair", "x": -20.0, "y": 50.0, "opacity": 1.0, "defocus_px": 0.0,
          "soft": False, "scale_jitter": 1.0, "angle": 0.0, "flip": False}]
    att, _ = defects.render(d, 100, defects.SCANNER_PX_PER_MM, model(1.0), library(), lambda k: np.random.default_rng(0))
    assert att[:, :10].max() > 0.5
