"""Grain statistics of real scans and of the synthetic generator, and a calibration of
the generator's grain ranges against the real ones.

On a scan's canonical intensity, flat 64-pixel blocks (little large-scale structure)
are measured in log transmission: the deviation of the fine residual (the block minus
its Gaussian smooth at 4 px), and the residual's lag-1 autocorrelation, which grows
with the grain's size in pixels. Each block is binned by its mean transmission, since
silver grain's visibility depends on density.

Only training-partition frames may be measured for calibration. The calibration
chooses the generator's grain Amount and Size bounds so its statistics span the
measured 5th to 95th percentiles with a margin; the result is written as JSON that
`synthesize --grain-calibration` reads. It describes the measured film at the scanner's
resolution; it does not make the generator a physical model of that film."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

BLOCK = 64
SMOOTH = 4.0


def measure(intensity: np.ndarray, stride: int = 2, max_blocks: int = 4000, seed: int = 0) -> np.ndarray:
    """Rows of (mean transmission, residual deviation in log transmission, lag-1
    autocorrelation) for flat blocks."""
    img = np.asarray(intensity, np.float64)
    h, w = img.shape
    rng = np.random.default_rng(seed)
    ys = np.arange(BLOCK, h - 2 * BLOCK, BLOCK * stride)
    xs = np.arange(BLOCK, w - 2 * BLOCK, BLOCK * stride)
    coords = [(y, x) for y in ys for x in xs]
    if len(coords) > max_blocks:
        coords = [coords[i] for i in rng.choice(len(coords), max_blocks, replace=False)]
    rows = []
    for y, x in coords:
        block = img[y:y + BLOCK, x:x + BLOCK]
        if block.min() <= 1e-4:
            continue
        lg = np.log(block)
        smooth = ndimage.gaussian_filter(lg, SMOOTH, mode="reflect")
        # Flat: the smooth part varies little across the block.
        if smooth.std() > 0.05:
            continue
        r = (lg - smooth)[4:-4, 4:-4]
        sd = r.std()
        if sd <= 0:
            continue
        corr = float((r[:, 1:] * r[:, :-1]).mean() + (r[1:, :] * r[:-1, :]).mean()) / (2 * sd * sd)
        rows.append((float(block.mean()), float(sd), corr))
    return np.array(rows, np.float64).reshape(-1, 3)


def summarize(rows: np.ndarray, bins=(0.02, 0.05, 0.1, 0.2, 0.4, 0.8)) -> dict:
    out = {"blocks": int(len(rows))}
    if not len(rows):
        return out
    for name, col in (("deviation", 1), ("autocorrelation", 2)):
        out[name] = {"p5": float(np.percentile(rows[:, col], 5)), "p50": float(np.median(rows[:, col])),
                     "p95": float(np.percentile(rows[:, col], 95))}
    by = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
        if len(sel):
            by.append({"transmission": [lo, hi], "blocks": int(len(sel)),
                       "deviation_p50": float(np.median(sel[:, 1])), "autocorrelation_p50": float(np.median(sel[:, 2]))})
    out["by_transmission"] = by
    return out


def synthetic(amount: float, size: float, roughness: float, levels=(0.05, 0.15, 0.35, 0.6), seed: int = 0,
              edge: float = 5184.0, blur: float = 0.7) -> np.ndarray:
    """The same measurement on flat synthetic patches grained by the generator's path
    (sRGB-curve encoding, native grain, scanner blur)."""
    from . import native
    from .synth import srgb_decode, srgb_encode

    rows = []
    for i, level in enumerate(levels):
        flat = np.full((256, 256), level, np.float64)
        grained = native.grain(srgb_encode(flat).astype(np.float32), amount, size, roughness, seed + i, edge=edge)
        t = ndimage.gaussian_filter(srgb_decode(grained.astype(np.float64)), blur)
        rows.append(measure(np.clip(t, 1e-4, 1), stride=1))
    return np.concatenate(rows)


def calibrate(real: dict, amounts=np.linspace(0.05, 1.0, 12), sizes=np.linspace(0.0, 1.0, 11),
              roughness: float = 0.5, margin: float = 0.25, corr_margin: float = 0.08) -> dict:
    """The generator grain settings whose statistics fall inside the real p5..p95 range
    (widened by `margin` relatively for the deviation and `corr_margin` absolutely for
    the autocorrelation): the grid points themselves, which synthesis samples around,
    and their bounds for reference."""
    lo_d, hi_d = real["deviation"]["p5"] * (1 - margin), real["deviation"]["p95"] * (1 + margin)
    lo_c, hi_c = real["autocorrelation"]["p5"] - corr_margin, real["autocorrelation"]["p95"] + corr_margin
    grid = []
    for a in amounts:
        for s in sizes:
            rows = synthetic(float(a), float(s), roughness)
            d, c = float(np.median(rows[:, 1])), float(np.median(rows[:, 2]))
            grid.append({"amount": float(a), "size": float(s), "deviation": d, "autocorrelation": c,
                         "inside": bool(lo_d <= d <= hi_d and lo_c <= c <= hi_c)})
    inside = [g for g in grid if g["inside"]]
    result = {"real": real, "grid": grid, "margin": margin, "corr_margin": corr_margin, "roughness": roughness,
              "steps": [float(amounts[1] - amounts[0]), float(sizes[1] - sizes[0])]}
    if inside:
        result["grain_points"] = [[g["amount"], g["size"]] for g in inside]
        result["grain_amount"] = [min(g["amount"] for g in inside), max(g["amount"] for g in inside)]
        result["grain_size"] = [min(g["size"] for g in inside), max(g["size"] for g in inside)]
        dev = [g["deviation"] for g in inside]
        cor = [g["autocorrelation"] for g in inside]
        result["covered"] = {"deviation": [min(dev), max(dev)], "autocorrelation": [min(cor), max(cor)]}
    else:
        result["note"] = "no generator setting reaches the measured grain; widen the grid or add a backend"
    return result


def measure_frames(canonical_root: Path, frames: list[str], per_frame: int = 300) -> np.ndarray:
    rows = [measure(np.load(canonical_root / f / "intensity.npy", mmap_mode="r"), max_blocks=per_frame, seed=i)
            for i, f in enumerate(frames)]
    return np.concatenate(rows) if rows else np.zeros((0, 3))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")
