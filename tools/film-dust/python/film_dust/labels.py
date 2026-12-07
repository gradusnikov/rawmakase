"""Conservative three-state labels from the infrared analysis: confident visible defect
(1), trusted clean background (0) and ignored (255).

The healing mask is not ground truth: it is opened (thin hairs dropped), dilated for
repair and its local median can miss broad defects. Labels start instead from the
native analysis before morphology (`film-dust ir-analysis`): the attenuation score, the
raw support at a strict and a permissive threshold, and the film region. Then:

- the infrared is moved onto the visible by the frame's measured registration shift;
- strict-support components become positives only when they are visible in the
  grayscale model input (contrast against the local noise), not broad, and not
  elongated unless a reviewer verified them as hairs; scratches and ambiguous
  elongated structures are ignored, never negatives;
- weak candidates (between the two thresholds), a band around every positive, film
  and holder edges, and refused or unmeasurable frames are ignored;
- everything else inside the film is trusted clean.

A frame whose plane was refused is unusable for IR supervision: no label file is
written, so it can never become an all-clean target. The policy version and every
parameter go into the label's metadata."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import LABEL_CLEAN, LABEL_DEFECT, LABEL_IGNORE

POLICY_VERSION = 1


@dataclass
class Policy:
    """Label policy parameters, selected on a training-only sample at the actual DPI."""
    edge_band: int = 48            # pixels ignored inside the film's edge
    boundary: int = 3              # pixels ignored around each positive
    candidate_ring: int = 2        # dilation of weak candidates before ignoring them
    max_area: int = 4000           # larger components are unsupported broad regions
    elongation: float = 5.0        # major/minor axis ratio above which a component may be a hair or scratch
    min_length: int = 25           # ...when it is also at least this long
    visibility: float = 3.0        # visible contrast in units of local noise a positive must reach
    max_shift: float = 4.0         # a registration offset beyond this makes the frame unusable
    version: int = POLICY_VERSION
    review_convention: str = ("visible review in the positive grey rendering of scanner intensity "
                              "(1 - (t/p99.5)^(1/2.2)), infrared attenuation overlaid in red")
    extra: dict = field(default_factory=dict)


def shift_map(values: np.ndarray, shift: list[float] | None, order: int, fill: float) -> np.ndarray:
    if not shift or (abs(shift[0]) < 1e-3 and abs(shift[1]) < 1e-3):
        return values
    return ndimage.shift(values, shift, order=order, mode="constant", cval=fill)


def local_attenuation(intensity: np.ndarray, box: tuple[slice, slice], size: int = 31) -> np.ndarray:
    win = np.asarray(intensity[box], np.float64)
    level = ndimage.median_filter(win, size=(1, size), mode="reflect")
    level = ndimage.median_filter(level, size=(size, 1), mode="reflect")
    return 1.0 - win / np.maximum(level, 1e-6)


def elongation(mask: np.ndarray) -> tuple[float, float]:
    """Major/minor axis ratio and major axis length of a component."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return 1.0, float(max(len(ys), 1))
    cov = np.cov(np.stack([ys, xs]).astype(np.float64))
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    major = 4 * np.sqrt(max(ev[0], 1e-9))
    minor = 4 * np.sqrt(max(ev[1], 1e-9))
    return float(major / max(minor, 1.0)), float(major)


def make(canonical_dir: Path, ir_dir: Path, out: Path, policy: Policy, shift: list[float] | None,
         review: dict[str, str] | None = None) -> dict:
    """Writes `labels.npy`, `components.json` and `meta.json` into `out` (or only
    `meta.json` with `usable: false`) and returns the metadata."""
    out.mkdir(parents=True, exist_ok=True)
    review = review or {}
    ir_meta = json.loads((ir_dir / "meta.json").read_text())
    analysis = ir_meta["ir_analysis"]
    meta = {"policy": asdict(policy), "ir": analysis, "shift": shift, "source": str(canonical_dir)}

    def unusable(why: str) -> dict:
        meta.update({"usable": False, "reason": why})
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta

    if analysis.get("refusal"):
        return unusable(f"the infrared plane was refused: {analysis['refusal']}")
    if shift is None:
        return unusable("registration could not be measured on this frame")
    if float(np.hypot(*shift)) > policy.max_shift:
        return unusable(f"registration offset {shift} exceeds {policy.max_shift} px")
    intensity = np.load(canonical_dir / "intensity.npy", mmap_mode="r")
    score = shift_map(np.load(ir_dir / "score.npy"), shift, order=1, fill=1.0)
    film = shift_map(np.load(ir_dir / "film.npy").astype(np.float32), shift, order=0, fill=0) > 0.5
    strict_t = analysis["thresholds"]["strict"]
    candidate_t = analysis["thresholds"]["candidate"]
    strict = film & (score < strict_t)
    candidate = film & (score < candidate_t)
    valid = ndimage.binary_erosion(film, iterations=policy.edge_band, border_value=0)

    labels = np.full(score.shape, LABEL_IGNORE, np.uint8)
    labels[valid] = LABEL_CLEAN
    ignore = ndimage.binary_dilation(candidate & ~strict, iterations=policy.candidate_ring)
    positive = np.zeros_like(strict)
    comp, n = ndimage.label(strict, structure=np.ones((3, 3)))
    boxes = ndimage.find_objects(comp)
    components = []
    for i, box in enumerate(boxes, start=1):
        if box is None:
            continue
        pad = 24
        big = tuple(slice(max(0, s.start - pad), min(dim, s.stop + pad)) for s, dim in zip(box, score.shape))
        mask = comp[big] == i
        area = int(mask.sum())
        ratio, length = elongation(mask)
        att = local_attenuation(intensity, big)
        ring = ndimage.binary_dilation(mask, iterations=6) & ~ndimage.binary_dilation(mask, iterations=2)
        noise = 1.4826 * np.median(np.abs(att[ring] - np.median(att[ring]))) if ring.any() else np.inf
        contrast = float(att[mask].mean() / max(noise, 1e-6)) if np.isfinite(noise) else 0.0
        cid = f"{box[1].start}_{box[0].start}_{area}"
        decision = review.get(cid)
        inside_valid = bool(valid[big][mask].all())
        if decision in ("scratch", "ambiguous", "false"):
            kind = decision
        elif not inside_valid:
            kind = "edge"
        elif area > policy.max_area:
            kind = "broad"
        elif ratio > policy.elongation and length >= policy.min_length and decision != "hair":
            kind = "elongated-unreviewed"
        elif contrast < policy.visibility:
            kind = "invisible"
        else:
            kind = "positive"
        components.append({"id": cid, "bbox": [box[1].start, box[0].start, box[1].stop, box[0].stop],
                           "area": area, "elongation": round(ratio, 2), "length": round(length, 1),
                           "contrast": round(contrast, 2), "min_score": float(score[big][mask].min()),
                           "review": decision, "class": kind})
        target = positive if kind == "positive" else ignore
        target[big] |= mask
    labels[ignore] = LABEL_IGNORE
    boundary = ndimage.binary_dilation(positive, iterations=policy.boundary) & ~positive
    labels[boundary] = LABEL_IGNORE
    labels[positive & valid] = LABEL_DEFECT
    labels[~valid] = LABEL_IGNORE
    if not (labels != LABEL_IGNORE).any():
        return unusable("no pixel of the frame is a trusted label")
    np.save(out / "labels.npy", labels)
    (out / "components.json").write_text(json.dumps(components, indent=1) + "\n")
    counts = {name: int((labels == v).sum()) for name, v in
              (("defect", LABEL_DEFECT), ("clean", LABEL_CLEAN), ("ignore", LABEL_IGNORE))}
    classes: dict[str, int] = {}
    for c in components:
        classes[c["class"]] = classes.get(c["class"], 0) + 1
    meta.update({"usable": True, "counts": counts, "classes": classes})
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def review_sheet(canonical_dir: Path, ir_dir: Path, label_dir: Path, out: Path,
                 classes=("elongated-unreviewed", "broad", "invisible"), size: int = 96) -> Path:
    """Crops of the components a reviewer should classify, side by side (visible
    positive grey | infrared attenuation), and a review.json template to fill with
    dust / hair / scratch / ambiguous / false per component id."""
    out.mkdir(parents=True, exist_ok=True)
    intensity = np.load(canonical_dir / "intensity.npy", mmap_mode="r")
    score = np.load(ir_dir / "score.npy", mmap_mode="r")
    comps = json.loads((label_dir / "components.json").read_text())
    template = {}
    p99 = float(np.percentile(np.asarray(intensity[::7, ::7]), 99.5))
    for c in comps:
        if c["class"] not in classes:
            continue
        x0, y0, x1, y1 = c["bbox"]
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        half = max(size // 2, (max(x1 - x0, y1 - y0) + 16) // 2)
        sl = (slice(max(0, cy - half), cy + half), slice(max(0, cx - half), cx + half))
        vis = np.clip(np.asarray(intensity[sl]) / max(p99, 1e-6), 0, 1)
        grey = ((1 - vis ** (1 / 2.2)) * 255).astype(np.uint8)
        ir = (np.clip((1 - np.asarray(score[sl])) * 4, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(np.concatenate([grey, ir], axis=1)).resize(
            (4 * grey.shape[1], 2 * grey.shape[0]), Image.NEAREST).save(out / f"{c['id']}.png")
        template[c["id"]] = c.get("review") or ""
    path = out / "review.json"
    if not path.exists():
        path.write_text(json.dumps(template, indent=1) + "\n")
    return path
