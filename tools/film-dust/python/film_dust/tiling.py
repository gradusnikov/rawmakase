"""A mirror of the native tiler (crates/rawmakase-dust/src/tiler.rs) for parity
fixtures and offline validation: the same positions, mirroring and blend weights.
Deployment never uses it."""
from __future__ import annotations

from typing import Callable

import numpy as np


def positions(n: int, tile: int, overlap: int) -> list[int]:
    if n <= tile:
        return [0]
    stride = tile - overlap
    out, x = [], 0
    while x + tile < n:
        out.append(x)
        x += stride
    out.append(n - tile)
    return sorted(set(out))


def mirror(i: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros_like(i)
    period = 2 * (n - 1)
    m = i % period
    return np.where(m >= n, period - m, m)


def weights(tile: int, index: int, count: int, overlap: int) -> np.ndarray:
    t = np.arange(tile)
    w = np.ones(tile, dtype=np.float32)
    ramp = lambda d: np.minimum((d + 1).astype(np.float32) / np.float32(overlap + 1), np.float32(1))
    if index > 0:
        w = np.minimum(w, ramp(t))
    if index + 1 < count:
        w = np.minimum(w, ramp(tile - 1 - t))
    return w


def tile_input(image: np.ndarray, x0: int, y0: int, tile: int) -> np.ndarray:
    h, w = image.shape[:2]
    ys = mirror(np.arange(y0, y0 + tile), h)
    xs = mirror(np.arange(x0, x0 + tile), w)
    return image[np.ix_(ys, xs)] if image.ndim == 2 else image[ys[:, None], xs[None, :]]


def run_frame(model: Callable[[np.ndarray], np.ndarray], image: np.ndarray, tile: int,
              overlap: int) -> np.ndarray:
    """`model` (tile float32 H×W or H×W×C → confidence float32 H×W) run over `image` and blended."""
    h, w = image.shape[:2]
    xs, ys = positions(w, tile, overlap), positions(h, tile, overlap)
    total = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    for yi, y0 in enumerate(ys):
        wy = weights(tile, yi, len(ys), overlap)
        for xi, x0 in enumerate(xs):
            wx = weights(tile, xi, len(xs), overlap)
            out = model(tile_input(image, x0, y0, tile).astype(np.float32))
            rh, rw = min(tile, h - y0), min(tile, w - x0)
            ww = np.outer(wy[:rh], wx[:rw])
            total[y0:y0 + rh, x0:x0 + rw] += ww * out[:rh, :rw]
            weight[y0:y0 + rh, x0:x0 + rw] += ww
    return total / weight
