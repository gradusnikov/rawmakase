"""Dust masks from RGB+IR scans: heal a frame where infrared finds candidates, then read
the dust's visible attenuation as 1 - original / healed (both scanner-linear, the
network's input definition: the mean of the three channels). Experimental; nothing here
is trusted until calibrated:

- registration: infrared candidates are moved onto the visible by the frame's measured
  offset and widened by its uncertainty; a frame whose offset rests on too few windows,
  or whose windows disagree, is quarantined;
- sham repairs: dust-shaped requests healed on infrared-clean film give the estimator's
  null distribution (all of it healer error), by transmission and texture, from which
  the thresholds come;
- injected dust: known attenuation (FILM-AA training shapes) added to clean film and
  healed as above, to measure the estimate's bias and how well thresholded masks
  recover the truth.

For an occluder of attenuation a on clean transmission C, with a healed estimate off by a
fraction e: O = (1 - a) C, H = (1 + e) C, so the estimate is (a + e) / (1 + e): healer
error reads as attenuation, which is why the null distribution sets the threshold.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

from .defects import SCANNER_PX_PER_MM

ESTIMATOR_VERSION = 1
CROP = 512
SMOOTH_SIGMA = 1.0
# A registration is trusted with at least this many measured windows agreeing within
# this many pixels of their median.
MIN_WINDOWS = 3
MAX_SPREAD = 1.0


# A window counts as a measurement only as `registration.check` counts it.
MIN_CORRELATION = 0.3


def registration_quality(record: dict) -> dict:
    """The frame's offset (infrared onto visible), the measured windows' largest distance
    from it, and whether it is trusted. Only windows the registration step itself accepts
    as measurements (a shift and a correlation above `MIN_CORRELATION`) count, and the
    offset is their median, recomputed here from that same set."""
    windows = [w for w in record.get("windows", []) if "dy" in w and w.get("correlation", 0) > MIN_CORRELATION]
    if not windows:
        return {"shift": None, "windows": 0, "spread": None, "reliable": False}
    shift = [float(np.median([w["dy"] for w in windows])), float(np.median([w["dx"] for w in windows]))]
    spread = max(float(np.hypot(w["dy"] - shift[0], w["dx"] - shift[1])) for w in windows)
    return {"shift": [float(shift[0]), float(shift[1])], "windows": len(windows), "spread": spread,
            "reliable": len(windows) >= MIN_WINDOWS and spread <= MAX_SPREAD}


def registered(mask: np.ndarray, quality: dict) -> np.ndarray:
    """An infrared mask moved onto the visible (by the offset rounded to whole pixels) and
    widened by the rounding and the offset's uncertainty."""
    dy, dx = quality["shift"]
    iy, ix = int(round(dy)), int(round(dx))
    out = np.zeros_like(mask, bool)
    h, w = mask.shape
    src = mask[max(0, -iy):h - max(0, iy), max(0, -ix):w - max(0, ix)]
    out[max(0, iy):max(0, iy) + src.shape[0], max(0, ix):max(0, ix) + src.shape[1]] = src
    grow = int(np.ceil(quality["spread"] + 0.5))
    return ndimage.binary_dilation(out, iterations=grow) if grow else out


def estimate(original: np.ndarray, healed: np.ndarray, saturation: float = 0.98) -> tuple[np.ndarray, np.ndarray]:
    """The signed attenuation estimate 1 - mean(O) / mean(H) (H×W×3 inputs), lightly
    smoothed over valid pixels only; and the validity mask (a healed level well above
    zero, no clipped channel). Signed: negative values (the original brighter than its
    fill) are healer error too, and are kept as evidence."""
    o = np.asarray(original, np.float64).mean(-1)
    h = np.asarray(healed, np.float64).mean(-1)
    valid = (h > 1e-3) & np.isfinite(o) & np.isfinite(h) & (np.asarray(original).max(-1) < saturation)
    a = np.where(valid, 1 - o / np.where(valid, h, 1), 0.0)
    w = ndimage.gaussian_filter(valid.astype(np.float64), SMOOTH_SIGMA)
    smooth = ndimage.gaussian_filter(a, SMOOTH_SIGMA) / np.maximum(w, 1e-9)
    return np.where(valid, smooth, np.nan), valid


def strata(original: np.ndarray, where: np.ndarray) -> tuple[str, str]:
    """A request's transmission and texture classes, from the original around it: mean
    level (dark < 0.15 ≤ mid < 0.45 ≤ bright) and the relative deviation of the
    surrounding film (flat < 0.06 ≤ textured)."""
    lum = np.asarray(original, np.float64).mean(-1)
    ring = ndimage.binary_dilation(where, iterations=12) & ~ndimage.binary_dilation(where, iterations=4)
    level = float(lum[ring].mean())
    texture = float(lum[ring].std() / max(level, 1e-6))
    return ("dark" if level < 0.15 else "mid" if level < 0.45 else "bright",
            "flat" if texture < 0.06 else "textured")


def shapes(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    """`n` dust-like requests (discs 2–15 px across, strands 1–3 px wide and up to 40 px
    long) at random, apart, on a `size` square."""
    out = np.zeros((size, size), bool)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(n):
        for _ in range(50):
            cy, cx = rng.integers(40, size - 40, 2)
            if not out[cy - 30:cy + 30, cx - 30:cx + 30].any():
                break
        if rng.random() < 0.7:
            r = rng.uniform(1, 7.5)
            out |= np.hypot(yy - cy, xx - cx) <= r
        else:
            ang, length, width = rng.uniform(0, np.pi), rng.uniform(10, 40), rng.uniform(1, 3)
            d = np.abs((yy - cy) * np.cos(ang) - (xx - cx) * np.sin(ang))
            t = np.abs((yy - cy) * np.sin(ang) + (xx - cx) * np.cos(ang))
            out |= (d <= width / 2) & (t <= length / 2)
    return out


def heal_crop(crop: np.ndarray, request: np.ndarray, dilation: int = 3) -> tuple[np.ndarray, np.ndarray, dict]:
    """The native healer on an H×W×3 crop, the whole crop as film, nothing refused."""
    from .repairbench import heal
    with tempfile.TemporaryDirectory() as t:
        return heal(np.asarray(crop, np.float32), request.astype(np.float32), Path(t), threshold=0.5,
                    dilation=dilation, max_coverage=1.0)


def sham(crop: np.ndarray, request: np.ndarray) -> list[dict]:
    """Heals dust-shaped requests on clean film and reports, per request, its strata and
    the estimate inside it (all healer error: there is no dust)."""
    healed, repaired, outcome = heal_crop(crop, request)
    a, valid = estimate(crop, healed)
    # The unit is a region the healer repaired (its own mask, dilated and 4-connected as
    # it works), one observation each, holding however many requested shapes it joined.
    lab, n = ndimage.label(repaired)
    rows = []
    for k in range(1, n + 1):
        unit = lab == k
        where = unit & valid
        if not where.any():
            continue
        level, texture = strata(crop, unit)
        v = a[where]
        rows.append({"level": level, "texture": texture, "pixels": int(where.sum()),
                     "requested_px": int((unit & request).sum()), "shapes": int(ndimage.label(unit & request)[1]),
                     "max": float(v.max()), "mean": float(v.mean()), "p95": float(np.percentile(v, 95))})
    return rows


def inject(crop: np.ndarray, attenuation: np.ndarray, threshold: float) -> dict:
    """Adds known attenuation to clean film, heals it as the extraction would (the
    request: the attenuation's support, widened), and compares the estimate with the
    truth: mean bias inside the support, and the overlap of the thresholded estimate with
    the true mask (attenuation above the same threshold)."""
    damaged = np.asarray(crop, np.float64) * (1 - attenuation[..., None])
    request = ndimage.binary_dilation(attenuation > 0.02, iterations=2)
    healed, _, outcome = heal_crop(damaged, request)
    a, valid = estimate(damaged, healed)
    support = (attenuation > 0.02) & valid
    truth = (attenuation >= threshold) & valid
    found = (np.nan_to_num(a) >= threshold) & request & valid
    inter, union = (truth & found).sum(), (truth | found).sum()
    level, texture = strata(crop, attenuation > 0.02)
    return {"level": level, "texture": texture, "support_px": int(support.sum()),
            "bias": float((a[support] - attenuation[support]).mean()) if support.any() else None,
            "abs_error": float(np.abs(a[support] - attenuation[support]).mean()) if support.any() else None,
            "true_px": int(truth.sum()), "found_px": int(found.sum()),
            "iou": float(inter / union) if union else None,
            "recall": float(inter / truth.sum()) if truth.sum() else None,
            "precision": float(inter / found.sum()) if found.sum() else None,
            "outcome": outcome}


def inject_components(crop: np.ndarray, components: list[np.ndarray], thresholds: dict) -> list[dict]:
    """Adds several known attenuation shapes (each a full-crop map, apart) to clean film,
    heals them together as the extraction would, and scores each shape on its own against
    the threshold of its own stratum (`thresholds`: "level/texture" -> value); a shape whose
    stratum has no threshold is reported unsupported, never scored with another's."""
    total = np.maximum.reduce(components)
    damaged = np.asarray(crop, np.float64) * (1 - total[..., None])
    request = ndimage.binary_dilation(total > 0.02, iterations=2)
    healed, repaired, outcome = heal_crop(damaged, request)
    a, valid = estimate(damaged, healed)
    rows = []
    for att in components:
        support = att > 0.02
        level, texture = strata(crop, support)
        key = f"{level}/{texture}"
        row = {"level": level, "texture": texture, "support_px": int((support & valid).sum()),
               "peak": float(att.max())}
        if key not in thresholds:
            rows.append({**row, "unsupported": True})
            continue
        t = thresholds[key]
        near = ndimage.binary_dilation(support, iterations=6)
        truth = (att >= t) & valid
        found = (np.nan_to_num(a) >= t) & near & request & valid
        inter, union = (truth & found).sum(), (truth | found).sum()
        s = support & valid
        rows.append({**row, "threshold": t, "true_px": int(truth.sum()), "found_px": int(found.sum()),
                     "iou": float(inter / union) if union else None,
                     "recall": float(inter / truth.sum()) if truth.sum() else None,
                     "precision": float(inter / found.sum()) if found.sum() else None,
                     "bias": float((a[s] - att[s]).mean()) if s.any() else None,
                     "abs_error": float(np.abs(a[s] - att[s]).mean()) if s.any() else None})
    return rows, outcome


def thresholds(rows: list[dict], quantile: float = 0.999) -> dict:
    """Per (level, texture) stratum, the `quantile` of sham requests' largest estimates:
    a threshold that clean film exceeds in about 1 - quantile of requests."""
    out = {}
    for key in sorted({(r["level"], r["texture"]) for r in rows}):
        v = np.array([r["max"] for r in rows if (r["level"], r["texture"]) == key])
        out["/".join(key)] = {"requests": int(len(v)), "threshold": float(np.quantile(v, quantile)),
                              "median_max": float(np.median(v))}
    return out


def clean_boxes(candidates: np.ndarray, film: tuple[int, int, int, int], rng: np.random.Generator,
                count: int, margin: int = 40) -> list[tuple[int, int]]:
    """Top-left corners of up to `count` crops inside `film` (x0, y0, x1, y1) holding no
    (registered, widened) infrared candidate within `margin` pixels."""
    x0, y0, x1, y1 = film
    out = []
    for _ in range(count * 40):
        x = int(rng.integers(x0, x1 - CROP))
        y = int(rng.integers(y0, y1 - CROP))
        # Checked on the full-resolution mask, crop and margin: no candidate, however small.
        if candidates[max(0, y - margin):y + CROP + margin, max(0, x - margin):x + CROP + margin].any():
            continue
        if any(abs(x - a) < CROP and abs(y - b) < CROP for a, b in out):
            continue
        out.append((x, y))
        if len(out) == count:
            break
    return out


EXTRACTOR_VERSION = 1


def extract_crop(crop: np.ndarray, request: np.ndarray, thresholds: dict, isolation: int = 10) -> tuple[list[dict], dict]:
    """Candidate dust from one crop: heals the request (registered infrared candidates) as the
    calibration did, reads the attenuation, and keeps each healed region that is a usable,
    calibrated exemplar: a flat background (where the thresholds hold well), an all-donor
    healing of the crop (nothing diffused or left unhealed), apart from other regions and the
    crop's edge, and attenuation above its stratum's threshold. Each keeps its soft attenuation
    (clipped at 0) inside the region, and apart, its trusted support (above the threshold)."""
    healed, repaired, outcome = heal_crop(crop, request)
    a, valid = estimate(crop, healed)
    lab, n = ndimage.label(repaired)
    out = []
    if outcome.get("diffused") or outcome.get("unhealed_pixels") or outcome.get("refused"):
        return out, outcome
    h, w = request.shape
    for k in range(1, n + 1):
        unit = lab == k
        ys, xs = np.nonzero(unit)
        if ys.min() < isolation or xs.min() < isolation or ys.max() >= h - isolation or xs.max() >= w - isolation:
            continue
        ring = ndimage.binary_dilation(unit, iterations=isolation) & ~unit
        if (lab[ring] > 0).any():
            continue
        level, texture = strata(crop, unit)
        key = f"{level}/{texture}"
        if texture != "flat" or key not in thresholds:
            continue
        t = thresholds[key]
        av = np.where(unit & valid, np.nan_to_num(a), 0.0)
        trusted = av >= t
        if trusted.sum() < 4:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        out.append({"level": level, "texture": texture, "threshold": t, "box": [int(x0), int(y0), int(x1), int(y1)],
                    "attenuation": np.clip(av[y0:y1, x0:x1], 0, 1).astype(np.float32),
                    "trusted": trusted[y0:y1, x0:x1], "peak": float(av.max()),
                    "trusted_px": int(trusted.sum()), "unit_px": int(unit.sum()),
                    "healed": healed[y0:y1, x0:x1].astype(np.float32)})
    return out, outcome


def review_generation(candidates: Path) -> str:
    """The identity of a set of candidates as reviewed: their manifest's digest (which holds
    each candidate's region and attenuation digest)."""
    return hashlib.sha256((candidates / "manifest.json").read_bytes()).hexdigest()


def build_library(candidates: Path, answers: dict, out: Path) -> dict:
    """A scanner-dust library in the exemplar format (`exemplars.load_library`) from the
    candidates a person accepted: each mask the measured attenuation (soft, as measured), its
    class from its shape (elongated: "Short hair", else "Dust"), all in the training partition.
    `answers` must name the review generation they were made on ({"generation", "decisions"}),
    which must be these candidates': a decision never carries over to re-extracted content.
    Rejected and unsure candidates are left out and counted. Written once."""
    from .exemplars import mask_digest
    if out.exists():
        raise SystemExit(f"{out} exists: libraries are written once")
    if set(answers) - {"generation", "decisions", "note"} or "decisions" not in answers:
        raise SystemExit("answers must be {\"generation\": ..., \"decisions\": {...}}")
    if answers.get("generation") != review_generation(candidates):
        raise SystemExit("these answers were made on another generation of candidates: review them again")
    answers = answers["decisions"]
    manifest = json.loads((candidates / "manifest.json").read_text())
    arrays = np.load(candidates / "candidates.npz")
    out.mkdir(parents=True)
    by_scan: dict[str, dict] = {}
    entries, scans = [], {}
    for c in manifest["candidates"]:
        if answers.get(c["id"]) != "accept":
            continue
        if c["partition"] != "train":
            raise SystemExit(f"{c['id']} is not a training frame's")
        key = c["id"].replace("#", "_")
        att = arrays[key + "_att"].astype(np.float32)
        if hashlib.sha256(att.tobytes()).hexdigest() != c["att_sha256"]:
            raise SystemExit(f"{c['id']}'s attenuation doesn't match its manifest")
        support = arrays[key + "_trusted"]
        ys, xs = np.nonzero(support)
        cov = np.cov(np.c_[ys, xs].T) if len(ys) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))
        elongation = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
        length = float(max(ys.ptp(), xs.ptp()) + 1) if len(ys) else 0.0
        cls = "Short hair" if elongation > 3.5 and length >= 20 else "Dust"
        scan = c["frame"].split("/")[-1]
        by_scan.setdefault(scan, {})[key] = att
        scans[scan] = {"partition": "train", "frame": c["frame"], "px_per_mm": SCANNER_PX_PER_MM, "density": False}
        x0, y0, x1, y1 = c["box"]
        entries.append({"id": c["id"], "scan": scan, "class": cls, "partition": "train", "bbox": [x0, y0, x1, y1],
                        "mask_sha256": mask_digest(att), "measured": True, "peak": c["peak"], "level": c["level"],
                        "elongation": round(elongation, 2), "review": "accept"})
    for scan, masks in by_scan.items():
        np.savez_compressed(out / f"{scan}.npz", **masks)
    from collections import Counter
    doc = {"source": "accepted irdust candidates", "candidates_manifest_sha256":
           hashlib.sha256((candidates / "manifest.json").read_bytes()).hexdigest(),
           "review": dict(Counter(answers.get(c["id"], "unanswered") for c in manifest["candidates"])),
           "scans": scans, "exemplars": entries,
           "note": "measured attenuation at the scanner's sampling; training partition only; density not representative"}
    write(out / "manifest.json", doc)
    return doc


def write(path: Path, doc: dict) -> None:
    import os
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)
