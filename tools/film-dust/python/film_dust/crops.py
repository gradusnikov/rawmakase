"""Fixed annotation regions on validation and test frames, chosen before any detector
has run on them and never changed after: per frame, one seeded random region of valid
film and one content-selected difficult region (strong detail, grain, highlights and
shadows), each `size` pixels square. The selection reads only the frame's canonical
intensity and the film region, never a prediction or the infrared plane.

Each region gets an annotation template: a positive grey PNG to review and an empty
label PNG of the same size to paint (0 clean, 1 defect, 2 ignored: scratches,
ambiguous boundaries, structures crossing the region's edge)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SIZE = 512
STRATA = ("random", "difficult")
ANNOTATION_CLEAN, ANNOTATION_DEFECT, ANNOTATION_IGNORE = 0, 1, 2


def frame_seed(frame_id: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{frame_id}".encode()).digest()[:8], "little")


def film_box(intensity: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    """The bounding box of exposed film from the visible alone: where the negative
    transmits more than a quarter of its 99th percentile, inset by `margin`."""
    small = np.asarray(intensity[::8, ::8])
    bright = small > 0.25 * np.percentile(small, 99)
    ys, xs = np.nonzero(bright)
    if len(ys) == 0:
        raise ValueError("no film found")
    y0, y1 = ys.min() * 8 + margin, ys.max() * 8 - margin
    x0, x1 = xs.min() * 8 + margin, xs.max() * 8 - margin
    return int(x0), int(y0), int(x1), int(y1)


def difficulty(intensity: np.ndarray, box, size: int) -> tuple[int, int]:
    """The region whose local detail, grain and tonal extremes are greatest: gradient
    energy plus the share of the darkest and brightest tenths, on a coarse grid."""
    x0, y0, x1, y1 = box
    small = np.asarray(intensity[y0:y1:4, x0:x1:4], np.float64)
    grad = np.hypot(ndimage.sobel(small, 0), ndimage.sobel(small, 1))
    lo, hi = np.percentile(small, [10, 90])
    extremes = ((small < lo) | (small > hi)).astype(np.float64)
    score = grad / (grad.mean() + 1e-9) + extremes
    k = size // 4
    pooled = ndimage.uniform_filter(score, size=k, mode="constant")
    # Centres where the whole region fits.
    half = k // 2
    pooled[:half], pooled[-half:], pooled[:, :half], pooled[:, -half:] = -1, -1, -1, -1
    cy, cx = np.unravel_index(np.argmax(pooled), pooled.shape)
    return int(x0 + cx * 4 - size // 2), int(y0 + cy * 4 - size // 2)


def select(frame_id: str, intensity: np.ndarray, seed: int, size: int = SIZE, margin: int = 64) -> list[dict]:
    box = film_box(intensity, margin)
    x0, y0, x1, y1 = box
    if x1 - x0 < 2 * size or y1 - y0 < size:
        raise ValueError(f"{frame_id}: film {box} is too small for two {size}-pixel regions")
    rng = np.random.default_rng(frame_seed(frame_id, seed))
    dx, dy = difficulty(intensity, box, size)
    regions = [{"stratum": "difficult", "x": dx, "y": dy}]
    for _ in range(1000):
        rx = int(rng.integers(x0, x1 - size))
        ry = int(rng.integers(y0, y1 - size))
        if abs(rx - dx) >= size or abs(ry - dy) >= size:  # no overlap with the difficult region
            regions.insert(0, {"stratum": "random", "x": rx, "y": ry})
            break
    else:
        raise ValueError(f"{frame_id}: no random region apart from the difficult one")
    for r in regions:
        r.update({"frame": frame_id, "size": size, "id": f"{frame_id}-{r['stratum']}"})
    return regions


def write_templates(regions: list[dict], intensity: np.ndarray, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p99 = float(np.percentile(np.asarray(intensity[::7, ::7]), 99.5))
    for r in regions:
        s = r["size"]
        # A frame under a roll's folder has an id with a slash.
        (out / r["id"]).parent.mkdir(parents=True, exist_ok=True)
        crop = np.clip(np.asarray(intensity[r["y"]:r["y"] + s, r["x"]:r["x"] + s]) / max(p99, 1e-6), 0, 1)
        Image.fromarray(((1 - crop ** (1 / 2.2)) * 255).astype(np.uint8)).save(out / f"{r['id']}.review.png")
        label = out / f"{r['id']}.label.png"
        if not label.exists():
            Image.fromarray(np.zeros((s, s), np.uint8)).save(label)


def make(split: dict, canonical_root: Path, out: Path, partition: str, seed: int) -> dict:
    """Regions for every frame of `partition`, written once to `out/regions.json`."""
    path = out / "regions.json"
    if path.exists():
        raise SystemExit(f"{path} exists: regions are fixed once chosen")
    regions = []
    for frame_id, part in sorted(split["frames"].items()):
        if part != partition:
            continue
        intensity = np.load(canonical_root / frame_id / "intensity.npy", mmap_mode="r")
        chosen = select(frame_id, intensity, seed)
        write_templates(chosen, intensity, out / "annotations")
        regions += chosen
    result = {"partition": partition, "seed": seed, "size": SIZE, "regions": regions,
              "annotation_values": {"clean": 0, "defect": 1, "ignore": 2},
              "rule": "chosen from canonical intensity and film extent only, before any prediction"}
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result
