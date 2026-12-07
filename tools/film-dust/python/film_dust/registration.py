"""Visible/infrared registration check. Dust blocks both visible and infrared light,
so around confident infrared defects the visible attenuation and the infrared
attenuation should peak at the same place. The offset that best aligns them is
measured in a grid of windows across the frame (centre, edges, corners) and reported
per window; an offset of more than about half a pixel anywhere means IR labels need
shifting before use. An overlay of both is saved for inspection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

WINDOW = 512
# Offsets searched, in pixels: wider than the 4 pixels labels accept, so a larger offset
# is measured as such rather than stopping at the edge of the search.
SEARCH = 6


def attenuation(values: np.ndarray, size: int = 31) -> np.ndarray:
    level = ndimage.median_filter(values, size=(1, size), mode="reflect")
    level = ndimage.median_filter(level, size=(size, 1), mode="reflect")
    return 1.0 - values / np.maximum(level, 1e-6)


def best_shift(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> tuple[float, float, float] | None:
    """The (dy, dx) shift of `b` that best matches `a` within +-SEARCH, sub-pixel by a
    parabola through the peak, and the peak's normalized correlation; `None` when the
    best match lies on the search's edge."""
    scores = np.full((2 * SEARCH + 1, 2 * SEARCH + 1), -np.inf)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            s = np.roll(np.roll(b, dy, 0), dx, 1)
            num = (weight * a * s).sum()
            den = np.sqrt((weight * a * a).sum() * (weight * s * s).sum()) + 1e-12
            scores[dy + SEARCH, dx + SEARCH] = num / den
    iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    if iy in (0, 2 * SEARCH) or ix in (0, 2 * SEARCH):
        # The best match is at the search's edge: the true offset may be larger.
        return None

    def refine(c, m, p):
        d = m - 2 * c + p
        return 0.0 if d >= 0 else 0.5 * (m - p) / d

    fy = refine(scores[iy, ix], scores[iy - 1, ix], scores[iy + 1, ix])
    fx = refine(scores[iy, ix], scores[iy, ix - 1], scores[iy, ix + 1])
    # The shift moves `b` (the infrared) onto `a` (the visible): the infrared's content
    # lies at (-dy, -dx) from the visible's, so dy < 0 means the infrared lies lower.
    return iy - SEARCH + fy, ix - SEARCH + fx, float(scores[iy, ix])


def check(canonical_dir: Path, ir_dir: Path, out: Path, grid: int = 3) -> dict:
    intensity = np.load(canonical_dir / "intensity.npy", mmap_mode="r")
    score = np.load(ir_dir / "score.npy", mmap_mode="r")
    strict = np.load(ir_dir / "support_strict.npy", mmap_mode="r")
    h, w = intensity.shape
    out.mkdir(parents=True, exist_ok=True)
    windows = []
    for gy in range(grid):
        for gx in range(grid):
            # Centred on the cell's largest confident defect, when it has one.
            cy0, cy1 = gy * h // grid, (gy + 1) * h // grid
            cx0, cx1 = gx * w // grid, (gx + 1) * w // grid
            cell = np.asarray(strict[cy0:cy1, cx0:cx1]).astype(bool)
            labels, count = ndimage.label(cell)
            if count:
                sizes = ndimage.sum(cell, labels, range(1, count + 1))
                my, mx = ndimage.center_of_mass(cell, labels, int(np.argmax(sizes)) + 1)
                cy, cx = cy0 + int(my), cx0 + int(mx)
            else:
                cy, cx = (cy0 + cy1) // 2, (cx0 + cx1) // 2
            y0 = int(np.clip(cy - WINDOW // 2, 0, max(0, h - WINDOW)))
            x0 = int(np.clip(cx - WINDOW // 2, 0, max(0, w - WINDOW)))
            sl = (slice(y0, y0 + WINDOW), slice(x0, x0 + WINDOW))
            defects = np.asarray(strict[sl]).astype(bool)
            n = int(ndimage.label(defects)[1])
            entry = {"window": [x0, y0, WINDOW, WINDOW], "defects": n}
            if n:
                vis = attenuation(np.asarray(intensity[sl], np.float64))
                ir = 1.0 - np.asarray(score[sl], np.float64)
                near = ndimage.binary_dilation(defects, iterations=6).astype(np.float64)
                found = best_shift(vis, ir, near)
                if found is None:
                    entry["unmeasured"] = f"best match at the search limit of {SEARCH} px"
                else:
                    dy, dx, corr = found
                    entry.update({"dy": round(dy, 3), "dx": round(dx, 3), "correlation": round(corr, 3)})
                save_overlay(np.asarray(intensity[sl]), np.asarray(score[sl]), out / f"window_{gy}{gx}.png")
            windows.append(entry)
    measured = [e for e in windows if "dx" in e and e["correlation"] > 0.3]
    report = {
        "frame": [w, h],
        "windows": windows,
        "measured_windows": len(measured),
        "max_offset": max((float(np.hypot(e["dx"], e["dy"])) for e in measured), default=None),
        "shift": median_shift(measured),
        "note": "offsets in pixels that move the infrared onto the visible; windows without confident IR defects cannot be measured",
    }
    (out / "registration.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def save_overlay(intensity: np.ndarray, score: np.ndarray, path: Path) -> None:
    """Visible as a positive grey in green and blue, infrared attenuation in red."""
    t = np.clip(intensity / max(float(np.percentile(intensity, 99.5)), 1e-6), 0, 1)
    grey = (1 - t ** (1 / 2.2)) * 255
    red = np.clip((1 - score) * 4, 0, 1) * 255
    rgb = np.stack([np.maximum(grey, red), grey, grey], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def median_shift(measured: list[dict]) -> list[float] | None:
    """The (dy, dx) that moves the infrared onto the visible, the median over measured
    windows; `None` without any."""
    if not measured:
        return None
    return [float(np.median([e["dy"] for e in measured])), float(np.median([e["dx"] for e in measured]))]
