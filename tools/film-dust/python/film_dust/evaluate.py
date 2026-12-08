"""`film-dust-evaluate`: scores saved native predictions (or the classical baseline)
against the fixed annotated regions. Python never runs the model here.

Per region, annotated defects (1) and predicted components are matched one to one
within `tolerance` pixels (Hungarian assignment on the closest-pixel distance).
Ignored pixels (2), and a `halo`-pixel band inside the region's edge, take no part:
a component touching either is neither a miss nor a false detection. Reported, per
stratum (random, difficult) and overall: component recall with matched and total
counts, false detections per annotated megapixel, pixel precision and recall, recall
by defect size, and the frames, groups, defects and clean area behind each number.
With at least three groups, 95% intervals come from resampling whole groups;
otherwise per-group results are listed and the limitation stated."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

SIZES = ((0, 10), (10, 100), (100, 1000), (1000, None))
EIGHT = np.ones((3, 3), bool)


def read_confidence(pred_dir: Path, frame: str) -> np.ndarray:
    d = pred_dir / frame
    if (d / "confidence.npy").exists():
        return np.load(d / "confidence.npy", mmap_mode="r")
    import tifffile
    return tifffile.imread(d / "confidence.tif").astype(np.float32) / 65535.0


def dog_baseline(intensity: np.ndarray, sigma: float = 1.0, k: float = 4.0) -> np.ndarray:
    """The classical local-contrast baseline: difference of Gaussians on log
    transmission, as a confidence by a logistic on its robust z-score."""
    lg = np.log(np.clip(np.asarray(intensity, np.float64), 1e-4, 1))
    dog = ndimage.gaussian_filter(lg, sigma) - ndimage.gaussian_filter(lg, sigma * 4)
    # Dust blocks light: transmission dips, so the negative of the DoG.
    resp = -dog
    mad = 1.4826 * np.median(np.abs(resp - np.median(resp))) + 1e-9
    z = (resp - np.median(resp)) / mad
    return (1 / (1 + np.exp(-(z - k)))).astype(np.float32)


def match(gt: list[np.ndarray], pred: list[np.ndarray], shape, tolerance: float) -> list[tuple[int, int]]:
    if not gt or not pred:
        return []
    cost = np.full((len(gt), len(pred)), 1e6)
    for i, g in enumerate(gt):
        dist = ndimage.distance_transform_edt(~g)
        for j, p in enumerate(pred):
            d = float(dist[p].min())
            if d <= tolerance:
                cost[i, j] = d
    rows, cols = linear_sum_assignment(cost)
    return [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= tolerance]


def score_region(annotation: np.ndarray, confidence: np.ndarray, threshold: float, halo: int,
                 tolerance: float) -> dict:
    s = annotation.shape[0]
    ignore = annotation == 2
    border = np.ones_like(ignore)
    border[halo:s - halo, halo:annotation.shape[1] - halo] = False
    excluded = ignore | border
    gt_mask = annotation == 1
    pr_mask = confidence >= threshold
    lab_g, ng = ndimage.label(gt_mask, EIGHT)
    lab_p, np_ = ndimage.label(pr_mask, EIGHT)
    gt = [lab_g == i for i in range(1, ng + 1)]
    pr = [lab_p == j for j in range(1, np_ + 1)]
    gt_keep = [i for i, g in enumerate(gt) if not (g & excluded).any()]
    # A prediction touching ignored pixels or the halo takes no part, unless it overlaps an
    # annotated defect: labels often ring a defect with ignored pixels (an uncertain edge),
    # and a prediction covering that defect must still be able to match it.
    pr_keep = [j for j, p in enumerate(pr) if not (p & border).any() and ((p & gt_mask).any() or not (p & ignore).any())]
    pairs = match([gt[i] for i in gt_keep], [pr[j] for j in pr_keep], annotation.shape, tolerance)
    matched_gt = {gt_keep[a] for a, _ in pairs}
    matched_pr = {pr_keep[b] for _, b in pairs}
    # A prediction overlapping an annotated defect it wasn't paired with (a split
    # detection) is not a false detection of clean film.
    false = [j for j in pr_keep if j not in matched_pr and not (pr[j] & gt_mask).any()]
    valid = ~excluded
    sizes = {}
    for lo, hi in SIZES:
        idx = [i for i in gt_keep if gt[i].sum() >= lo and (hi is None or gt[i].sum() < hi)]
        sizes[f"{lo}-{hi or 'inf'}"] = {"defects": len(idx), "found": len([i for i in idx if i in matched_gt])}
    return {
        "defects": len(gt_keep), "found": len(matched_gt), "false": len(false),
        "annotated_mp": float(valid.sum()) / 1e6, "clean_mp": float((valid & ~gt_mask).sum()) / 1e6,
        "tp_px": int((pr_mask & gt_mask & valid).sum()), "fp_px": int((pr_mask & ~gt_mask & valid).sum()),
        "fn_px": int((~pr_mask & gt_mask & valid).sum()), "sizes": sizes,
    }


def summarize(rows: list[dict]) -> dict:
    t = lambda k: sum(r[k] for r in rows)
    out = {
        "regions": len(rows), "frames": len({r["frame"] for r in rows}), "groups": len({r["group"] for r in rows}),
        "defects": t("defects"), "found": t("found"), "false": t("false"),
        "annotated_mp": t("annotated_mp"), "clean_mp": t("clean_mp"),
        "component_recall": t("found") / t("defects") if t("defects") else None,
        "false_per_mp": t("false") / t("annotated_mp") if t("annotated_mp") else None,
        "pixel_precision": t("tp_px") / max(t("tp_px") + t("fp_px"), 1),
        "pixel_recall": t("tp_px") / max(t("tp_px") + t("fn_px"), 1),
    }
    sizes = {}
    for r in rows:
        for k, v in r["sizes"].items():
            s = sizes.setdefault(k, {"defects": 0, "found": 0})
            s["defects"] += v["defects"]
            s["found"] += v["found"]
    out["by_size"] = sizes
    return out


def group_intervals(rows: list[dict], seed: int = 0, draws: int = 2000) -> dict | str:
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 3:
        return f"only {len(groups)} group(s): no interval; see per-group results"
    rng = np.random.default_rng(seed)
    by = {g: [r for r in rows if r["group"] == g] for g in groups}
    rec, fpm = [], []
    for _ in range(draws):
        pick = [r for g in rng.choice(groups, len(groups)) for r in by[g]]
        s = summarize(pick)
        if s["component_recall"] is not None:
            rec.append(s["component_recall"])
        if s["false_per_mp"] is not None:
            fpm.append(s["false_per_mp"])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    return {"component_recall_95": q(rec), "false_per_mp_95": q(fpm), "resampled": "whole groups"}


def evaluate(regions_path: Path, annotations: Path, split_path: Path, predictions: Path | None,
             canonical: Path | None, threshold: float, halo: int, tolerance: float, partial: bool = False,
             operating_point: Path | None = None) -> dict:
    """Scores predictions (or the DoG baseline from `canonical`) on the reviewed regions. With an
    `operating_point` (frozen JSON), the predictions are the operating point's detections: its
    threshold and component filter, applied with context around each region (the filter needs
    the frame's `canonical` intensity), and `threshold` is unused."""
    op = None
    if operating_point is not None:
        from . import operating
        op = operating.load(operating_point)
        if predictions is None or canonical is None:
            raise SystemExit("an operating point needs --predictions and --canonical")
    from .crops import review_status
    regions = json.loads(regions_path.read_text())
    if annotations.resolve() != (regions_path.parent / "annotations").resolve():
        raise SystemExit("the annotations must be the regions' own folder, where their review record is kept")
    status = review_status(regions_path.parent, regions["regions"])
    states = {s: sorted(r for r, v in status.items() if v == s) for s in ("reviewed", "unreviewed", "changed", "unbound", "invalid")}
    coverage = {"regions": len(status), **{s: len(v) for s, v in states.items()}}
    if not partial and len(states["reviewed"]) != len(status):
        raise SystemExit(f"not every region is reviewed: {json.dumps(coverage)}; mark finished regions with "
                         f"`film-dust-data review`, or pass --partial to score only reviewed ones")
    split = json.loads(split_path.read_text())
    group_of = {f: g for g, info in split["groups"].items() for f in info["frames"]}
    rows, cache = [], {}
    for r in regions["regions"]:
        if status[r["id"]] != "reviewed":
            continue
        ann = np.asarray(Image.open(annotations / f"{r['id']}.label.png"))
        if r["frame"] not in cache:
            if predictions is not None:
                if op is not None:
                    from . import operating
                    operating.verify_prediction(predictions / r["frame"], op, canonical / r["frame"] / "prepared.json")
                cache = {r["frame"]: read_confidence(predictions, r["frame"])}
            elif op is not None:
                raise SystemExit("an operating point needs --predictions")
            else:
                cache = {r["frame"]: dog_baseline(np.load(canonical / r["frame"] / "intensity.npy"))}
        conf = cache[r["frame"]]
        s = r["size"]
        if op is not None:
            from . import operating
            m = operating.MARGIN
            y0, x0 = max(r["y"] - m, 0), max(r["x"] - m, 0)
            c = np.asarray(conf[y0:r["y"] + s + m, x0:r["x"] + s + m], np.float32)
            image = np.asarray(np.load(canonical / r["frame"] / "intensity.npy", mmap_mode="r")[y0:r["y"] + s + m, x0:r["x"] + s + m], np.float32)
            keep = operating.detections(c, image, op)
            crop = keep[r["y"] - y0:r["y"] - y0 + s, r["x"] - x0:r["x"] - x0 + s].astype(np.float32)
            row = score_region(ann, crop, 0.5, halo, tolerance)
        else:
            crop = np.asarray(conf[r["y"]:r["y"] + s, r["x"]:r["x"] + s], np.float32)
            row = score_region(ann, crop, threshold, halo, tolerance)
        row.update({"region": r["id"], "frame": r["frame"], "group": group_of.get(r["frame"], r["frame"]),
                    "stratum": r["stratum"]})
        rows.append(row)
    report = {"threshold": op.threshold if op else threshold, "halo": halo, "tolerance": tolerance,
              "operating_point": __import__("dataclasses").asdict(op) if op else None,
              "coverage": coverage, "partial": partial,
              "not_scored": {s: v for s, v in states.items() if s != "reviewed" and v},
              "source": str(predictions) if predictions else "dog-baseline",
              "overall": summarize(rows) if rows else None,
              "strata": {s: summarize([r for r in rows if r["stratum"] == s])
                         for s in ("random", "difficult") if any(r["stratum"] == s for r in rows)},
              "intervals": group_intervals(rows) if rows else None,
              "per_group": {g: summarize([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
              "regions": rows}
    if rows and (report["overall"]["defects"] < 20 or report["overall"]["clean_mp"] < 1):
        report["conclusion"] = "inconclusive: too few annotated defects or too little clean area for a useful estimate"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(prog="film-dust-evaluate", description=__doc__.splitlines()[0])
    p.add_argument("--regions", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--predictions", type=Path, help="per-frame folders from `film-dust predict`")
    p.add_argument("--baseline", type=Path, help="canonical root: score the DoG baseline instead")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--halo", type=int, default=8)
    p.add_argument("--tolerance", type=float, default=3.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true", help="score only the reviewed regions (reported as partial)")
    p.add_argument("--operating-point", type=Path,
                   help="a frozen operating point (`operating.freeze`): its threshold and component filter")
    p.add_argument("--canonical", type=Path, help="canonical root, for an operating point's filter")
    a = p.parse_args(argv)
    if (a.predictions is None) == (a.baseline is None):
        p.error("give --predictions or --baseline")
    report = evaluate(a.regions, a.annotations, a.split, a.predictions, a.baseline or a.canonical, a.threshold, a.halo,
                      a.tolerance, a.partial, a.operating_point)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["overall"], indent=2))
