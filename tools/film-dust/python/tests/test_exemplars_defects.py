"""FILM-AA exemplar extraction and the generator-3 defect model."""
import pytest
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


def test_tight_masks_keep_their_mass_when_resampled():
    for mask in (np.ones((4, 5), np.float32), np.ones((1, 12), np.float32)):
        out = defects.resample(mask, 0.36, 0.7, False, (0.2, 0.3))
        expected = mask.sum() * 0.36 ** 2
        assert abs(out.sum() - expected) < 0.1 * expected


def test_the_reach_covers_the_longest_exemplar():
    m = defects.DefectModel(max_exemplar_px=603.0)
    r = defects.reach(m, defects.SCANNER_PX_PER_MM)
    assert r >= 603.0 * defects.SCANNER_PX_PER_MM / defects.EXEMPLAR_PX_PER_MM * m.scale_jitter[1] / 2


def test_overlapping_and_outside_artifacts_are_refused():
    rng = np.random.default_rng(0)
    img = 0.1 + rng.normal(0, 0.001, (100, 100))
    img[49:52, 57:59] = 0.8                     # bright, but outside the annotation
    out = exemplars.extract_scan(img, [{"index": 0, "class": "Dust", "points": poly(50, 50, 5)}], exemplars.ExtractConfig())
    assert out[0].get("rejected")
    img = 0.1 + rng.normal(0, 0.001, (100, 120))
    img[48:53, 20:100] = 0.8                    # a hair
    img[45:56, 55:66] = 0.9                     # a speck on it
    anns = [{"index": 0, "class": "Long hair", "points": np.array([[18, 46], [102, 46], [102, 55], [18, 55]], float)},
            {"index": 1, "class": "Dust", "points": poly(60, 50, 7)}]
    out = {r["index"]: r for r in exemplars.extract_scan(img, anns, exemplars.ExtractConfig())}
    assert out[1].get("rejected") == "overlaps another annotation"
    assert out[0].get("rejected") == "overlaps another annotation"


def test_a_changed_mask_is_refused_on_load(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    mask = np.ones((3, 3), np.float32)
    np.savez(lib / "S.npz", S_1=mask)
    (lib / "manifest.json").write_text(json.dumps({"scans": {}, "exemplars": [
        {"id": "S#1", "scan": "S", "class": "Dust", "partition": "train", "mask_sha256": exemplars.mask_digest(mask)}]}))
    assert len(exemplars.load_library(lib, "train")["Dust"]) == 1
    np.savez(lib / "S.npz", S_1=mask * 0.5)
    import pytest
    with pytest.raises(SystemExit):
        exemplars.load_library(lib, "train")


def test_support_reaching_the_image_edge_is_refused():
    rng = np.random.default_rng(0)
    parent = 0.1 + rng.normal(0, 0.001, (100, 140))
    parent[45:56, 15:27] = 0.8                       # a whole object, partly cut off below
    img = parent[:, 20:120]
    ann = [{"index": 0, "class": "Dirt", "points": np.array([[1, 45], [8, 45], [8, 56], [1, 56]], float)}]
    out = exemplars.extract_scan(img, ann, exemplars.ExtractConfig())
    assert out[0].get("rejected") == "support touches the image border"


def test_soft_defocus_settings_reach_the_model_and_the_margin():
    from dataclasses import replace
    from film_dust import synth
    base = synth.SynthConfig()
    soft = replace(base, soft_share=0.6, soft_defocus_mm=(0.03, 0.12))
    m = synth.defect_model(soft)
    assert m.soft_share == 0.6 and m.soft_defocus_mm == (0.03, 0.12)
    assert synth.defect_model(base).soft_share == defects.DefectModel().soft_share
    assert synth.context_margin(soft) > synth.context_margin(base)



def test_broad_defects_keep_a_dark_core_and_need_their_own_density():
    m = defects.DefectModel()
    assert defects.broad_layout(np.random.default_rng(0), 512, 50.0, m) == []
    from dataclasses import replace
    b = replace(m, broad_density=0.05)
    placed = defects.broad_layout(np.random.default_rng(1), 2000, 50.0, b)
    assert 50 < len(placed) < 110          # Poisson around 0.05 × 40 mm × 40 mm = 80
    for d in placed:
        sigma_mm = d["defocus_px"] / 50.0
        assert b.broad_defocus_mm[0] - 1e-9 <= sigma_mm <= b.broad_defocus_mm[1] + 1e-9
        assert sigma_mm <= max(b.broad_defocus_mm[0], d["size_mm"] / b.broad_min_size_ratio) + 1e-9
    # A blob 0.8 mm across with sigma 0.15 mm renders with a near-opaque centre (theory 97%)
    # and its halo is kept to the kernel's reach.
    blob = {"family": "broad", "class": "Broad blob", "x": 100.0, "y": 100.0, "opacity": 1.0,
            "defocus_px": 0.15 * 50, "size_mm": 0.8, "angle": 0.0, "flip": False, "scale_jitter": 1.0, "soft": True}
    att, _ = defects.render([blob], 200, 50.0, b, None, lambda k: np.random.default_rng(k))
    assert att.max() > 0.85
    assert att[100, 100 + int(0.4 * 50 + 3 * 7.5)] > 0.0     # tail past three sigmas is kept
    assert defects.reach(replace(m, broad_density=0.0), 50.0) > defects.reach(m, 50.0)


def test_max_defocus_counts_sharp_blur_too():
    m = defects.DefectModel(soft_defocus_mm=(0.0, 0.0))
    assert defects.max_defocus_mm(m) == m.sharp_defocus_mm[1]


@pytest.mark.parametrize("length_mm,width_mm,seed", [(0.5, 0.4, 0), (0.5, 0.4, 1), (3.0, 0.4, 2), (1.0, 0.1, 3)])
def test_broad_fibres_fit_their_patch(length_mm, width_mm, seed):
    px = 50.0
    for s in range(seed, seed + 20):
        patch = defects.broad_fibre(np.random.default_rng(s), length_mm * px, width_mm * px, (0.3, 0.7))
        assert patch[0].max() == 0 and patch[-1].max() == 0 and patch[:, 0].max() == 0 and patch[:, -1].max() == 0
        # and within the reach's bound of the centre
        ys, xs = np.nonzero(patch)
        c = patch.shape[0] / 2
        assert np.hypot(ys + 0.5 - c, xs + 0.5 - c).max() <= (length_mm / 2 + width_mm / 2) * px + 2


def test_broad_blobs_fit_their_patch():
    for s in range(30):
        patch = defects.broad_blob(np.random.default_rng(s), 0.6 * 50, (0.5, 0.5))
        assert patch[0].max() == 0 and patch[-1].max() == 0 and patch[:, 0].max() == 0 and patch[:, -1].max() == 0
