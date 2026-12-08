"""Synthetic monochrome dust pairs with exact labels.

Each sample is made in this order, every random choice drawn from a seed recorded in
its metadata:

1. **Clean source**: a linear grey scene, from a developed RAW (`--sources`, 16-bit
   TIFF or .npy, linear) through a random channel mixture, or a procedural scene
   (gradients, wires, lettering, foliage-like texture, specular highlights).
2. **Film appearance**: the scene's exposure through a smooth characteristic curve to
   density, then to a negative's transmission normalized as the scanner records it
   (clear base near 0.9). An approximation, not an emulsion simulation.
3. **Grain once, then fork**: RAWmakase's grain (the native `film-dust grain`
   helper, in its sRGB-curve encoding) is added once with its own seed, and the
   grain-bearing negative is copied into a clean and a damaged branch.
4. **Defects** on the damaged branch only: dust blobs, hairs and optional exemplar
   masks attenuate transmission (`T · (1 − opacity · coverage)`) before any scan
   step. Grain and defect seeds are independent; there are no scratches.
5. **Scan**: the same blur on both branches and one shared noise draw scaled by each
   branch's signal-dependent deviation, then 16-bit quantization.
6. **Labels**: coverage goes through the same blur; a pixel is a defect where the
   blurred coverage is substantial and the paired change in the model input stands
   out from local noise and grain, ignored where coverage is present but the change
   is weak, clean elsewhere. Repair dilation is not part of the label.

Grain-only and zero-defect samples are included; their labels never hold a defect."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import LABEL_CLEAN, LABEL_DEFECT, LABEL_IGNORE, native
from .defects import SCANNER_PX_PER_MM, DefectModel, broad_layout, density_prior, layout, render
from .defects import reach as defect_reach
from .provenance import code_digest

GENERATOR_VERSION = 3  # 2: canvas with context, centre-cropped; 3: physical defect model (`defects`), FILM-AA exemplars


@dataclass
class SynthConfig:
    size: int = 512
    grain_amount: tuple[float, float] = (0.0, 0.9)
    grain_size: tuple[float, float] = (0.0, 0.8)
    grain_roughness: tuple[float, float] = (0.0, 1.0)
    # The full-resolution long edge grain is scaled to: a 35 mm frame at 3600 dpi.
    grain_edge: float = 5184.0
    zero_grain_share: float = 0.1
    zero_defect_share: float = 0.15
    dust_count: tuple[int, int] = (0, 12)
    hair_count: tuple[int, int] = (0, 4)
    dust_radius: tuple[float, float] = (0.8, 14.0)
    hair_width: tuple[float, float] = (0.7, 3.0)
    hair_length: tuple[float, float] = (25.0, 300.0)
    opacity: tuple[float, float] = (0.35, 1.0)
    # Defect sizes are given at a film scanner's 3600 dpi (about 142 px/mm); a sample
    # draws one factor from this range for all its defects, to make data at another
    # sampling (a camera-digitized negative at about 50 px/mm is near 0.35).
    defect_scale: tuple[float, float] = (1.0, 1.0)
    blur_sigma: tuple[float, float] = (0.35, 1.2)
    noise_gain: tuple[float, float] = (1e-6, 2e-5)   # variance per unit transmission
    noise_floor: tuple[float, float] = (1e-8, 1e-6)  # variance at zero
    density_range: tuple[float, float] = (1.2, 2.2)  # dmax - dmin
    base_density: tuple[float, float] = (0.15, 0.35)
    visibility: float = 2.5
    coverage_positive: float = 0.25
    coverage_ignore: float = 0.02
    version: int = GENERATOR_VERSION
    # The grain calibration the ranges came from, when they did (`grainstats`): the
    # (Amount, Size) grid points whose grain matched the measured film, sampled with a
    # jitter of half a grid step, in place of the independent ranges above.
    calibration: str | None = None
    # Generator 3's defects (`defects.DefectModel`): the FILM-AA exemplar library they draw
    # shapes and densities from, and the share of defects given an exemplar shape.
    exemplar_library: str | None = None
    exemplar_share: float = 0.0
    # A library of measured scanner dust (`irdust` extraction, in the exemplar format) and the
    # share of exemplar shapes drawn from it (`DefectModel.scanner_share`).
    scanner_library: str | None = None
    scanner_share: float = 0.0
    # The share of strongly out-of-focus defects and their defocus range in mm (dust on the
    # base side or on a holder's glass); None keeps the defect model's defaults.
    soft_share: float | None = None
    soft_defocus_mm: tuple[float, float] | None = None
    broad_density: float | None = None   # `DefectModel.broad_density`, per mm²
    # Clipped highlights in developed sources (catchlights, glints, lamps, sky through
    # leaves): "avoid" takes no crop touching one (generator 3's rule); "small" accepts a
    # crop whose clipped clusters are each at most `max_clipped_cluster` source pixels and
    # at most `max_clipped_share` of it, and centres `highlight_share` of the crops on such a
    # cluster, so dense small highlights are seen as clean film.
    clipped_highlights: str = "avoid"
    max_clipped_cluster: int = 400
    max_clipped_share: float = 0.03
    highlight_share: float = 0.0
    grain_points: tuple = ()
    grain_steps: tuple = (0.0, 0.0)
    color: bool = False
    extra: dict = field(default_factory=dict)

    def calibrated(self, path: Path) -> "SynthConfig":
        """These settings with the grain ranges a calibration chose."""
        data = json.loads(Path(path).read_text())
        if "grain_amount" not in data:
            raise SystemExit(f"{path} chose no grain range: {data.get('note')}")
        from dataclasses import replace
        return replace(self, grain_amount=tuple(data["grain_amount"]), grain_size=tuple(data["grain_size"]),
                       grain_roughness=(data["roughness"], data["roughness"]), calibration=str(path),
                       grain_points=tuple(tuple(p) for p in data.get("grain_points", ())),
                       grain_steps=tuple(data.get("steps", (0.0, 0.0))))


def sample_rng(seed: int, index: int, stream: str, partition: str) -> np.random.Generator:
    """The generator of one stream of one sample. The partition is part of its identity, so
    the same seed and index never give the same sample in two partitions."""
    digest = hashlib.sha256(f"{partition}/{seed}/{index}/{stream}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def uniform(rng, bounds) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


# --- 1. clean sources -------------------------------------------------------------

def procedural_scene(rng: np.random.Generator, size: int) -> np.ndarray:
    """A linear scene built in log exposure, so detail multiplies light and nothing
    clips: about five stops of range around a random mid grey."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / size
    log2 = rng.uniform(-1.5, 1.5) * (xx - 0.5) + rng.uniform(-1.5, 1.5) * (yy - 0.5)
    # Foliage-like texture at a few scales.
    for scale in (4, 16, 48):
        noise = ndimage.gaussian_filter(rng.normal(size=(size, size)), size / scale)
        log2 += rng.uniform(0, 1.0) * noise / (noise.std() + 1e-9)
    # Wires: thin dark and bright lines (real detail a detector must not flag).
    for _ in range(rng.integers(0, 4)):
        a, b = rng.random(2), rng.random(2)
        d = np.abs((b[1] - a[1]) * xx - (b[0] - a[0]) * yy + b[0] * a[1] - b[1] * a[0]) / (np.hypot(*(b - a)) + 1e-9)
        log2 += rng.choice([-1.5, 1.5]) * (d * size < rng.uniform(0.5, 2.0))
    # Lettering-like strokes.
    for _ in range(rng.integers(0, 6)):
        x0, y0 = rng.integers(0, size - 20, 2)
        w, h = rng.integers(2, 6), rng.integers(8, 20)
        log2[y0:y0 + h, x0:x0 + w] += rng.choice([-1.5, 1.5])
    scene = 0.18 * np.exp2(log2)
    # Specular highlights, several stops over the scene.
    for _ in range(rng.integers(0, 5)):
        cy, cx = rng.integers(0, size, 2)
        r = rng.uniform(1, 6)
        scene += 4.0 * np.exp(-(((yy * size - cy) ** 2 + (xx * size - cx) ** 2) / (2 * r * r)))
    return scene


def procedural_scene_rgb(rng: np.random.Generator, size: int) -> np.ndarray:
    """A 3-channel linear colour scene built in log exposure: shared luminance structure
    plus independent chromatic gradients, patches, strokes and tinted/neutral highlights."""
    base = procedural_scene(rng, size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / size
    chroma = np.zeros((size, size, 3), np.float64)
    for c in range(3):
        chroma[..., c] += rng.uniform(-0.8, 0.8) * (xx - 0.5) + rng.uniform(-0.8, 0.8) * (yy - 0.5)
        for scale in (4, 16):
            noise = ndimage.gaussian_filter(rng.normal(size=(size, size)), size / scale)
            chroma[..., c] += rng.uniform(0, 0.6) * noise / (noise.std() + 1e-9)
    # Coloured blocks / strokes (real chromatic edges that are not neutral dust).
    for _ in range(rng.integers(0, 6)):
        x0, y0 = rng.integers(0, size - 20, 2)
        w, h = rng.integers(3, 18), rng.integers(3, 18)
        chroma[y0:y0 + h, x0:x0 + w] += rng.uniform(-1.0, 1.0, 3)
    chroma -= chroma.mean(axis=-1, keepdims=True)
    scene = base[..., None] * np.exp2(chroma)
    # Tinted specular highlights in addition to the neutral ones in `base`.
    for _ in range(rng.integers(0, 4)):
        cy, cx = rng.integers(0, size, 2)
        r = rng.uniform(1, 5)
        tint = rng.uniform(0.3, 1.5, 3)
        bump = np.exp(-(((yy * size - cy) ** 2 + (xx * size - cx) ** 2) / (2 * r * r)))
        scene += 3.0 * bump[..., None] * tint[None, None, :]
    return np.clip(scene, 1e-4, None)


_HIGHLIGHTS: dict = {}


def small_highlights(path: Path, limit: int) -> np.ndarray:
    """One member pixel (y, x) of each of a developed source's clipped clusters of at most
    `limit` pixels (8-connected): the one nearest the cluster's centre, so it is always part
    of the highlight however the cluster is shaped. Cached per process."""
    key = (str(path), limit)
    if key not in _HIGHLIGHTS:
        clipped = np.asarray(np.load(path / "clipped.npy", mmap_mode="r"), bool)
        lab, n = ndimage.label(clipped, np.ones((3, 3), bool))
        sizes = np.bincount(lab.ravel())[1:]
        keep = np.nonzero(sizes <= limit)[0] + 1
        anchors = []
        objects = ndimage.find_objects(lab)
        for k in keep:
            sl = objects[k - 1]
            ys, xs = np.nonzero(lab[sl] == k)
            cy, cx = ys.mean(), xs.mean()
            i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
            anchors.append((ys[i] + sl[0].start, xs[i] + sl[1].start))
        _HIGHLIGHTS[key] = np.array(anchors, int).reshape(-1, 2)
    return _HIGHLIGHTS[key]


def acceptable(clipped_crop: np.ndarray, cfg: "SynthConfig | None") -> bool:
    """Whether a crop's clipping is allowed: none at all under "avoid"; under "small", each
    clipped cluster within `max_clipped_cluster` pixels and all of them within
    `max_clipped_share` of the crop."""
    if not clipped_crop.any():
        return True
    if cfg is None or cfg.clipped_highlights == "avoid":
        return False
    if clipped_crop.mean() > cfg.max_clipped_share:
        return False
    lab, n = ndimage.label(clipped_crop, np.ones((3, 3), bool))
    return int(np.bincount(lab.ravel())[1:].max()) <= cfg.max_clipped_cluster


def _develop(img, clipped, y0: int, x0: int, size: int, rng: np.random.Generator, color: bool = False) -> np.ndarray:
    """A developed source's crop (mixed to grey when `color` is False, kept as 3-channel
    RGB when `color` is True), isolated hot pixels replaced by their neighbourhood's
    median (never pixels of a clipped highlight: those are real glints), scaled so its
    99th percentile is 0.8."""
    rgb = np.asarray(img[y0:y0 + size, x0:x0 + size], np.float64)[..., :3]
    clip_mask = ndimage.binary_dilation(np.asarray(clipped[y0:y0 + size, x0:x0 + size], bool)) if clipped is not None else None
    if not color:
        grey = rgb @ rng.dirichlet([2.0, 2.0, 2.0])
        med = ndimage.median_filter(grey, 3)
        hot = grey > 4 * med + 1e-4
        if clip_mask is not None:
            hot &= ~clip_mask
        grey[hot] = med[hot]
        return np.clip(grey / max(np.percentile(grey, 99), 1e-6) * 0.8, 1e-4, None)
    out = rgb.copy()
    for c in range(3):
        ch = out[..., c]
        med = ndimage.median_filter(ch, 3)
        hot = ch > 4 * med + 1e-4
        if clip_mask is not None:
            hot &= ~clip_mask
        ch[hot] = med[hot]
    out *= np.exp(rng.uniform(-0.25, 0.25, 3))[None, None, :]
    luma = out.mean(axis=-1)
    return np.clip(out / max(np.percentile(luma, 99), 1e-6) * 0.8, 1e-4, None)


def load_highlight(path: Path, rng: np.random.Generator, size: int, cfg: "SynthConfig", margin: int):
    """A `size` crop of a developed source placed so that one of its small clipped
    highlights lies at least `margin` pixels inside the crop (inside the part a sample
    keeps), with the crop's clipping acceptable under `cfg`: (scene, (y, x) of the
    highlight in the crop); None when the source has no such highlight or no such crop."""
    if not (path.is_dir() and (path / "clipped.npy").exists()):
        return None
    centres = small_highlights(path, cfg.max_clipped_cluster)
    if not len(centres) or size <= 2 * margin:
        return None
    img = np.load(path / "linear.npy", mmap_mode="r")
    clipped = np.load(path / "clipped.npy", mmap_mode="r")
    h, wd = img.shape[:2]
    for _ in range(20):
        cy, cx = (int(v) for v in centres[int(rng.integers(len(centres)))])
        y0 = int(np.clip(cy - rng.integers(margin, size - margin), 0, h - size))
        x0 = int(np.clip(cx - rng.integers(margin, size - margin), 0, wd - size))
        if not (margin <= cy - y0 < size - margin and margin <= cx - x0 < size - margin):
            continue                       # moved off by the source's edge
        if acceptable(np.asarray(clipped[y0:y0 + size, x0:x0 + size]), cfg):
            return _develop(img, clipped, y0, x0, size, rng, color=cfg.color), (cy - y0, cx - x0)
    return None


def load_source(path: Path, rng: np.random.Generator, size: int, cfg: "SynthConfig | None" = None) -> np.ndarray | None:
    """A random `size` crop of a linear source (grey by default, or RGB when `cfg.color`).
    A folder is a RAW developed by `film-dust develop-source`: its `linear.npy`, with crops
    whose clipping `cfg` doesn't allow avoided (by default any) and isolated hot pixels
    replaced by their neighbourhood's median (never pixels of a clipped highlight: those
    are real glints)."""
    color = bool(cfg.color) if cfg is not None else False
    if path.is_dir():
        img = np.load(path / "linear.npy", mmap_mode="r")
        clipped = np.load(path / "clipped.npy", mmap_mode="r") if (path / "clipped.npy").exists() else None
        h, wd = img.shape[:2]
        if h < size or wd < size:
            raise ValueError(f"{path} is smaller than {size}")
        for _ in range(20):
            y0, x0 = rng.integers(0, h - size + 1), rng.integers(0, wd - size + 1)
            if clipped is None or acceptable(np.asarray(clipped[y0:y0 + size, x0:x0 + size]), cfg):
                break
        else:
            return None  # no acceptable crop was found: the caller takes another source
        return _develop(img, clipped, y0, x0, size, rng, color=color)
    if path.suffix == ".npy":
        img = np.load(path, mmap_mode="r")
    else:
        import tifffile
        img = tifffile.imread(path)
    img = np.asarray(img, np.float64)
    if not color and img.ndim == 3:
        w = rng.dirichlet([2.0, 2.0, 2.0])
        img = img[..., :3] @ w
    elif color and img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    elif color and img.ndim == 3:
        img = img[..., :3]
    if img.max() > 1.5:
        img = img / 65535.0
    h, wd = img.shape[:2]
    if h < size or wd < size:
        raise ValueError(f"{path} is smaller than {size}")
    y0, x0 = rng.integers(0, h - size + 1), rng.integers(0, wd - size + 1)
    crop = img[y0:y0 + size, x0:x0 + size]
    scale = max(np.percentile(crop.mean(axis=-1) if crop.ndim == 3 else crop, 99), 1e-6)
    return np.clip(crop / scale * 0.8, 1e-4, None)


# --- 2. film appearance -----------------------------------------------------------

def negative(scene: np.ndarray, rng: np.random.Generator, cfg: SynthConfig) -> tuple[np.ndarray, dict]:
    """Transmission of a negative exposed to `scene`, as the scanner's linear samples."""
    if scene.ndim == 3:
        return negative_rgb(scene, rng, cfg)
    dmin = uniform(rng, cfg.base_density)
    drange = uniform(rng, cfg.density_range)
    mid = np.log10(np.median(scene)) + rng.uniform(-0.5, 0.5)
    slope = rng.uniform(0.55, 0.8)  # contrast in density per log exposure, before the curve's toe and shoulder
    logE = np.log10(scene)
    # A logistic curve whose slope at `mid` is `slope` (gamma).
    density = dmin + drange / (1 + np.exp(-(4 * slope / drange) * (logE - mid)))
    transmission = 10 ** (-(density - dmin)) * 0.9  # the clear base reads near 0.9
    return transmission, {"dmin": dmin, "drange": drange, "mid_log_exposure": float(mid), "slope": slope}


def negative_rgb(scene: np.ndarray, rng: np.random.Generator, cfg: SynthConfig) -> tuple[np.ndarray, dict]:
    """Transmission of a 3-channel colour negative exposed to `scene`: per-channel
    characteristic curves plus a randomized C-41 orange mask (or near-neutral base)."""
    dmin = uniform(rng, cfg.base_density)
    drange0 = uniform(rng, cfg.density_range)
    mid0 = np.log10(np.median(scene.mean(axis=-1))) + rng.uniform(-0.5, 0.5)
    slope0 = rng.uniform(0.55, 0.8)
    drange = np.clip(drange0 + rng.uniform(-0.2, 0.2, 3), 0.6, None)
    mid = mid0 + rng.uniform(-0.18, 0.18, 3)
    slope = np.clip(slope0 + rng.uniform(-0.1, 0.1, 3), 0.35, 1.2)
    if rng.random() < 0.85:
        # C-41 orange mask: red transmits most, green mid, blue least.
        br = float(rng.uniform(0.65, 0.95))
        bg = br * float(rng.uniform(0.30, 0.72))
        bb = bg * float(rng.uniform(0.25, 0.72))
        base = np.array([br, bg, bb], np.float64)
    else:
        # Near-neutral base (e.g. camera backlight balanced or low-mask film).
        br = float(rng.uniform(0.75, 0.95))
        base = br * np.array([1.0, float(rng.uniform(0.85, 1.0)), float(rng.uniform(0.80, 1.0))], np.float64)
    logE = np.log10(np.clip(scene, 1e-6, None))
    density = dmin + drange[None, None, :] / (1 + np.exp(-(4 * slope / drange)[None, None, :] * (logE - mid[None, None, :])))
    transmission = 10 ** (-(density - dmin)) * base[None, None, :]
    return transmission, {
        "dmin": dmin, "drange": drange.tolist(), "mid_log_exposure": mid.tolist(),
        "slope": slope.tolist(), "base_transmission": base.tolist(),
    }


# --- 3. grain ---------------------------------------------------------------------

def srgb_encode(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, np.power((np.clip(v, 0, None) + 0.055) / 1.055, 2.4))


def add_grain(transmission: np.ndarray, rng: np.random.Generator, cfg: SynthConfig) -> tuple[np.ndarray, dict]:
    if rng.random() < cfg.zero_grain_share:
        return transmission, {"amount": 0.0}
    if cfg.grain_points:
        a, s = cfg.grain_points[int(rng.integers(len(cfg.grain_points)))]
        da, ds = cfg.grain_steps
        params = {"amount": float(np.clip(a + rng.uniform(-da / 2, da / 2), 0, 1)),
                  "size": float(np.clip(s + rng.uniform(-ds / 2, ds / 2), 0, 1)),
                  "roughness": uniform(rng, cfg.grain_roughness), "seed": int(rng.integers(0, 2**31))}
    else:
        params = {"amount": uniform(rng, cfg.grain_amount), "size": uniform(rng, cfg.grain_size),
                  "roughness": uniform(rng, cfg.grain_roughness), "seed": int(rng.integers(0, 2**31))}
    encoded = srgb_encode(np.clip(transmission, 0, 1)).astype(np.float32)
    grained = native.grain(encoded, params["amount"], params["size"], params["roughness"], params["seed"],
                           edge=cfg.grain_edge)
    return srgb_decode(grained.astype(np.float64)), params


# --- 4. defects -------------------------------------------------------------------

SUPER = 4  # supersampling for coverage


def dust_shape(rng, size, radius) -> np.ndarray:
    n = size * SUPER
    cy, cx = rng.uniform(0, n, 2)
    yy, xx = np.ogrid[0:n, 0:n]
    ang = np.arctan2(yy - cy, xx - cx)
    wobble = 1 + sum(rng.uniform(-0.25, 0.25) * np.cos(k * ang + rng.uniform(0, 6.3)) for k in (2, 3, 5))
    r = np.hypot(yy - cy, xx - cx) / (radius * SUPER)
    return (r < wobble).astype(np.float64)


def hair_shape(rng, size, width, length) -> np.ndarray:
    n = size * SUPER
    p0 = rng.uniform(0, n, 2)
    direction = rng.normal(size=2)
    direction /= np.linalg.norm(direction) + 1e-9
    p2 = p0 + direction * length * SUPER
    p1 = (p0 + p2) / 2 + rng.normal(scale=length * SUPER * 0.3, size=2)
    t = np.linspace(0, 1, int(length * SUPER * 2) + 2)[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    canvas = np.zeros((n, n), bool)
    ij = np.round(pts).astype(int)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    canvas[ij[ok, 1], ij[ok, 0]] = True
    dist = ndimage.distance_transform_edt(~canvas)
    return (dist <= width * SUPER / 2).astype(np.float64)


# --- 5. scan and 6. labels --------------------------------------------------------

def scan(transmission: np.ndarray, sigma: float, z: np.ndarray, gain: float, floor: float) -> np.ndarray:
    s = (sigma, sigma, 0.0) if transmission.ndim == 3 else sigma
    blurred = ndimage.gaussian_filter(transmission, s, mode="reflect")
    noisy = blurred + np.sqrt(gain * np.clip(blurred, 0, None) + floor) * z
    return (np.round(np.clip(noisy, 0, 1) * 65535) / 65535).astype(np.float32)


# How far the label rule's local windows reach: a 9-pixel high-pass then a 15-pixel mean,
# and the window a defect's peak coverage is taken over.
PEAK_WINDOW = 21
LABEL_REACH = max(9 // 2 + 15 // 2, PEAK_WINDOW // 2) + 1


def _visibility_snr(clean: np.ndarray, damaged: np.ndarray) -> np.ndarray:
    change = clean - damaged
    hp = clean - ndimage.uniform_filter(clean, 9)
    local = np.sqrt(ndimage.uniform_filter(hp ** 2, 15)) + 1e-6
    return change / local


def labels_from(clean: np.ndarray, damaged: np.ndarray, coverage: np.ndarray, cfg: SynthConfig) -> np.ndarray:
    c64 = clean.astype(np.float64)
    d64 = damaged.astype(np.float64)
    if c64.ndim == 3:
        snr = _visibility_snr(c64.mean(axis=-1), d64.mean(axis=-1))
        for ch in range(c64.shape[2]):
            snr = np.maximum(snr, _visibility_snr(c64[..., ch], d64[..., ch]))
        visible = snr > cfg.visibility
    else:
        visible = _visibility_snr(c64, d64) > cfg.visibility
    # A pixel is a defect where its change stands out and its coverage is a substantial
    # share of the defect's own peak: relative, so a strongly defocused speck, whose
    # coverage is spread thin but which is plainly visible, is a defect, not ignored.
    peak = ndimage.maximum_filter(coverage, PEAK_WINDOW, mode="nearest")
    label = np.full(clean.shape[:2], LABEL_CLEAN, np.uint8)
    label[coverage > cfg.coverage_ignore] = LABEL_IGNORE
    label[(coverage >= np.maximum(cfg.coverage_ignore, cfg.coverage_positive * peak)) & visible] = LABEL_DEFECT
    return label


def context_margin(cfg: SynthConfig) -> int:
    """Pixels of context each side of a sample: enough that a defect's defocus, the scan
    blur and the label windows never reach past the canvas, so the centre crop equals a
    crop of a larger frame. Defects are placed beyond the canvas too (`defect_reach`), so
    one lying just outside still contributes."""
    px_per_mm = SCANNER_PX_PER_MM * cfg.defect_scale[1]
    model = defect_model(cfg)
    ordinary = 3 * max(model.sharp_defocus_mm[1], model.soft_defocus_mm[1])
    broad = 4 * model.broad_defocus_mm[1] if model.broad_density is not None else 0.0
    defocus = max(ordinary, broad) * px_per_mm
    return int(np.ceil(4 * cfg.blur_sigma[1] + defocus)) + LABEL_REACH


_CACHE: dict = {}


def cached_library(path: str, partition: str) -> dict:
    """This process's copy of a library partition (`exemplars.load_library`), loaded once."""
    # Keyed by the manifest's content too, so a rebuilt library is never served stale.
    key = ("library", path, partition, hashlib.sha256((Path(path) / "manifest.json").read_bytes()).hexdigest())
    if key not in _CACHE:
        from .exemplars import load_library
        _CACHE[key] = load_library(Path(path), partition)
    return _CACHE[key]


def defect_model(cfg: SynthConfig) -> DefectModel:
    # Keyed by the library manifest's content, as the masks are (`cached_library`), so the
    # priors and placement reach always come from the library actually sampled.
    manifest = Path(cfg.exemplar_library) / "manifest.json" if cfg.exemplar_library else None
    identity = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest else None
    key = ("model", cfg.exemplar_library, identity, cfg.exemplar_share, cfg.scanner_library, cfg.scanner_share,
           hashlib.sha256((Path(cfg.scanner_library) / "manifest.json").read_bytes()).hexdigest() if cfg.scanner_library else None,
           cfg.soft_share,
           tuple(cfg.soft_defocus_mm) if cfg.soft_defocus_mm else None, cfg.broad_density)
    if key not in _CACHE:
        _CACHE[key] = _defect_model(cfg)
    return _CACHE[key]


def validate(cfg: SynthConfig) -> None:
    """Refuses settings that would quietly make a different set from the one asked for."""
    def finite(v):
        return isinstance(v, (int, float)) and np.isfinite(v)
    if cfg.clipped_highlights not in ("avoid", "small"):
        raise SystemExit(f"clipped_highlights must be avoid or small, not {cfg.clipped_highlights}")
    if cfg.clipped_highlights == "avoid" and cfg.highlight_share:
        raise SystemExit("highlight_share needs clipped_highlights small")
    if not (isinstance(cfg.max_clipped_cluster, int) and cfg.max_clipped_cluster > 0):
        raise SystemExit(f"max_clipped_cluster must be a positive whole number, not {cfg.max_clipped_cluster}")
    if cfg.scanner_share and not cfg.scanner_library:
        raise SystemExit("scanner_share needs scanner_library")
    for name in ("zero_grain_share", "zero_defect_share", "exemplar_share", "soft_share", "max_clipped_share",
                 "highlight_share", "scanner_share"):
        v = getattr(cfg, name)
        if v is not None and not (finite(v) and 0 <= v <= 1):
            raise SystemExit(f"{name} must be a share between 0 and 1, not {v}")
    for name in ("soft_defocus_mm", "defect_scale"):
        v = getattr(cfg, name)
        if v is not None and not (len(v) == 2 and all(finite(x) for x in v) and 0 <= v[0] <= v[1]):
            raise SystemExit(f"{name} must be an ordered pair of non-negative numbers, not {v}")
    if cfg.defect_scale[0] <= 0:
        raise SystemExit(f"defect_scale must be positive, not {cfg.defect_scale}")
    if cfg.broad_density is not None and not (finite(cfg.broad_density) and cfg.broad_density >= 0):
        raise SystemExit(f"broad_density must be a non-negative number of defects per mm², not {cfg.broad_density}")


def _defect_model(cfg: SynthConfig) -> DefectModel:
    """The defect model of `cfg`: densities and class mix from the exemplar library's
    training scans when there is a library, else a fixed prior of the same form."""
    max_px = 0.0
    if cfg.exemplar_library:
        densities, weights = density_prior(Path(cfg.exemplar_library), "train")
        # The reach covers every exemplar any partition may draw, so arms and partitions
        # share one placement region.
        manifest = json.loads((Path(cfg.exemplar_library) / "manifest.json").read_text())
        max_px = max((float(np.hypot(e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]))
                      for e in manifest["exemplars"] if e.get("id")), default=0.0)
    else:
        densities = [{"dust": 0.4, "hair": 0.06}]
        weights = {"dust": {"Dust": 0.8, "Dirt": 0.2}, "hair": {"Short hair": 0.75, "Long hair": 0.25}}
    if cfg.scanner_library:
        # Its masks are at the scanner's sampling: their extent in FILM-AA source pixels.
        from .defects import EXEMPLAR_PX_PER_MM
        manifest = json.loads((Path(cfg.scanner_library) / "manifest.json").read_text())
        max_px = max([max_px] + [float(np.hypot(e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]))
                                 * EXEMPLAR_PX_PER_MM / SCANNER_PX_PER_MM for e in manifest["exemplars"] if e.get("id")])
    validate(cfg)
    soft = {"broad_density": cfg.broad_density, "scanner_share": cfg.scanner_share}
    if cfg.soft_share is not None:
        soft["soft_share"] = cfg.soft_share
    if cfg.soft_defocus_mm is not None:
        soft["soft_defocus_mm"] = tuple(cfg.soft_defocus_mm)
    return DefectModel(exemplar_share=cfg.exemplar_share, densities=densities, class_weights=weights,
                       max_exemplar_px=max_px, **soft)


def generate(index: int, seed: int, cfg: SynthConfig, sources: list[Path], exemplars: dict | None,
             partition: str) -> dict:
    """Sample `index`. `exemplars` is this partition's exemplar library by class
    (`exemplars.load_library`), or None for procedural shapes only."""
    validate(cfg)  # here, before any cache: a cached model must not skip the check
    halo = context_margin(cfg)
    canvas = cfg.size + 2 * halo
    scene_rng = sample_rng(seed, index, "scene", partition)
    scene, source, highlight = None, "procedural", None
    # A highlight sample (`highlight_share`, drawn only when it is set, so other sets keep
    # their streams): a developed source's crop holding a small clipped highlight inside the
    # part the sample keeps, never a procedural scene; with share 1 none may fall short.
    if cfg.highlight_share and scene_rng.random() < cfg.highlight_share:
        for _ in range(60 if sources else 0):
            src = sources[int(scene_rng.integers(len(sources)))]
            got = load_highlight(src, scene_rng, canvas, cfg, halo)
            if got is not None:
                scene, (hy, hx) = got
                highlight = [hy - halo, hx - halo]   # in the kept crop
                source = src.name
                break
        if scene is None and cfg.highlight_share >= 1:
            raise RuntimeError(f"sample {index}: no source offered a small clipped highlight")
    if scene is None and sources and scene_rng.random() < 0.8:
        for _ in range(5):
            src = sources[int(scene_rng.integers(len(sources)))]
            scene = load_source(src, scene_rng, canvas, cfg)
            if scene is not None:
                source = src.name
                break
    if scene is None:
        scene = procedural_scene_rgb(scene_rng, canvas) if cfg.color else procedural_scene(scene_rng, canvas)
        source = "procedural"
    film_rng = sample_rng(seed, index, "film", partition)
    transmission, film = negative(scene, film_rng, cfg)
    grain_rng = sample_rng(seed, index, "grain", partition)
    grained, grain = add_grain(transmission, grain_rng, cfg)
    # Layout (counts, positions, opacity, defocus) and shapes come from separate streams, so
    # datasets differing only in the exemplar share pair defect for defect.
    layout_rng = sample_rng(seed, index, "layout", partition)
    scale = float(np.exp(layout_rng.uniform(*np.log(cfg.defect_scale))))
    px_per_mm = SCANNER_PX_PER_MM * scale
    model = defect_model(cfg)
    if exemplars is None and cfg.exemplar_library:
        exemplars = cached_library(cfg.exemplar_library, partition)
    shapes = []
    if layout_rng.random() >= cfg.zero_defect_share:
        reach = defect_reach(model, px_per_mm)
        placed = layout(layout_rng, canvas + 2 * reach, px_per_mm, model)
        for d in placed:
            d["x"] -= reach
            d["y"] -= reach
        scanner = cached_library(cfg.scanner_library, partition) if cfg.scanner_library and cfg.scanner_share else None
        attenuation, shapes = render(placed, canvas, px_per_mm, model, exemplars,
                                     lambda k: sample_rng(seed, index, f"shape/{k}", partition), scanner)
        if model.broad_density is not None:
            # Broad defects from their own streams, so a set differing only in their
            # density pairs with this one in everything else.
            broad = broad_layout(sample_rng(seed, index, "broad", partition), canvas + 2 * reach, px_per_mm, model)
            for d in broad:
                d["x"] -= reach
                d["y"] -= reach
            extra, records = render(broad, canvas, px_per_mm, model, None,
                                    lambda k: sample_rng(seed, index, f"broad-shape/{k}", partition))
            attenuation = np.maximum(attenuation, extra)
            shapes += records
    else:
        attenuation = np.zeros((canvas, canvas))
    clean_t = grained
    damaged_t = grained * (1 - attenuation[..., None]) if grained.ndim == 3 else grained * (1 - attenuation)
    scan_rng = sample_rng(seed, index, "scan", partition)
    sigma = uniform(scan_rng, cfg.blur_sigma)
    gain = float(np.exp(scan_rng.uniform(*np.log(cfg.noise_gain))))
    floor = float(np.exp(scan_rng.uniform(*np.log(cfg.noise_floor))))
    z = scan_rng.normal(size=clean_t.shape)
    clean = scan(clean_t, sigma, z, gain, floor)
    damaged = scan(damaged_t, sigma, z, gain, floor)
    coverage = ndimage.gaussian_filter(attenuation, sigma, mode="reflect").astype(np.float32)
    label = labels_from(clean, damaged, coverage, cfg)
    inner = (slice(halo, halo + cfg.size), slice(halo, halo + cfg.size))
    clean, damaged, coverage, label = clean[inner], damaged[inner], coverage[inner], label[inner]
    meta = {
            "context": halo, "index": index, "seed": seed, "source": source, "color": cfg.color,
            "highlight": highlight, "film": film, "grain": grain, "defects": shapes,
            "defect_scale": scale, "px_per_mm": px_per_mm,
            "scan": {"blur_sigma": sigma, "noise_gain": gain, "noise_floor": floor},
            "generator_version": GENERATOR_VERSION, "grain_backend": "rawmakase", "partition": partition}
    return {"clean": clean, "damaged": damaged, "coverage": coverage, "label": label, "meta": meta}


def partition_of(name: str, salt: str = "film-dust") -> str:
    """A stable train/validation/test assignment for a source or exemplar, made before
    any augmentation (70/15/15 by hash)."""
    v = int.from_bytes(hashlib.sha256(f"{salt}:{name}".encode()).digest()[:4], "little") % 100
    return "train" if v < 70 else ("validation" if v < 85 else "test")


def is_source(path: Path) -> bool:
    """Whether `path` is a clean source: a developed RAW's folder or a linear image."""
    if path.is_dir():
        meta = path / "meta.json"
        return (path / "linear.npy").exists() and meta.exists() and meta.stat().st_size > 0
    return path.suffix.lower() in (".npy", ".tif", ".tiff")


RECORD = "sources.json"


def read_sources_record(folder: Path) -> dict[str, dict]:
    """Developed sources by folder name: partition, frame and shoot. An older record's
    bare partition strings are read with the frame taken from the name."""
    path = folder / RECORD
    if not path.exists():
        return {}
    out = {}
    for name, entry in json.loads(path.read_text()).items():
        if isinstance(entry, str):
            entry = {"partition": entry, "frame": name.rsplit("__", 1)[-1], "shoot": name.rsplit("__", 1)[0]}
        out[name] = entry
    return out


def write_sources_record(folder: Path, record: dict[str, dict]) -> None:
    tmp = folder / (RECORD + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.replace(folder / RECORD)


def source_partition(path: Path) -> str | None:
    """A source's partition: the one `develop-sources` recorded for it in its folder's
    record. A source in a folder with a record but missing from it has none and is never
    used; only a folder without any record falls back to a stable hash of the name."""
    record = read_sources_record(path.parent)
    if record or (path.parent / RECORD).exists():
        entry = record.get(path.name)
        return entry["partition"] if entry else None
    return partition_of(path.stem)


def _one(args) -> dict:
    """Generates and writes sample `i`; returns its metadata and label counts."""
    i, out, seed, cfg, sources, exemplars, partition = args
    s = generate(i, seed, cfg, sources, exemplars, partition)
    np.savez_compressed(out / f"{i:06d}.npz", clean=s["clean"], damaged=s["damaged"],
                        coverage=s["coverage"], label=s["label"])
    # The written bytes' digest goes into samples.jsonl, which a run pins: a sample replaced
    # later no longer matches its set's identity.
    s["meta"]["npz_sha256"] = hashlib.sha256((out / f"{i:06d}.npz").read_bytes()).hexdigest()
    n = int((s["label"] == LABEL_DEFECT).sum())
    return {"meta": s["meta"], "defect_pixels": n, "grain_only_with_defects": int(not s["meta"]["defects"] and n > 0)}


def run(out: Path, count: int, seed: int, cfg: SynthConfig, partition: str,
        sources: list[Path], exemplars=None, jobs: int = 1) -> dict:
    """`count` samples for `partition`, using only that partition's sources and
    exemplars, into `out/NNNNNN.npz` with `out/samples.jsonl` and `out/config.json`.
    Each sample depends only on its index and the seed, so `jobs` processes give the
    same files as one."""
    validate(cfg)
    sources = [s for s in sources if is_source(s) and source_partition(s) == partition]
    library_info = None
    if cfg.exemplar_library:
        lib_path = Path(cfg.exemplar_library)
        library_info = {"path": str(lib_path), "manifest_sha256": hashlib.sha256((lib_path / "manifest.json").read_bytes()).hexdigest(),
                        "partition": partition,
                        "counts": {c: len(v) for c, v in cached_library(str(lib_path), partition).items()}}
    exemplars = None  # each worker loads its partition of the library once (`cached_library`)
    out.mkdir(parents=True, exist_ok=True)
    records = sorted({str(s.parent / RECORD) for s in sources if (s.parent / RECORD).exists()})
    record_digests = {r: hashlib.sha256(Path(r).read_bytes()).hexdigest() for r in records}
    (out / "config.json").write_text(json.dumps({"config": asdict(cfg), "seed": seed, "partition": partition,
                                                 "sources_record": record_digests or None,
                                                 "exemplar_manifest": library_info, "code": code_digest(),
                                                 "scanner_library": {"path": cfg.scanner_library,
                                                                     "manifest_sha256": hashlib.sha256((Path(cfg.scanner_library) / "manifest.json").read_bytes()).hexdigest()}
                                                 if cfg.scanner_library else None,
                                                 # The resolved defect model: every range the
                                                 # defects were drawn from, source defaults included.
                                                 "defect_model": asdict(defect_model(cfg)),
                                                 "sources": [s.name for s in sources],
                                                 }, indent=2) + "\n")
    tasks = [(i, out, seed, cfg, sources, exemplars, partition) for i in range(count)]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one, tasks, chunksize=8))
    else:
        results = [_one(t) for t in tasks]
    with open(out / "samples.jsonl", "w") as log:
        for r in results:
            log.write(json.dumps(r["meta"]) + "\n")
    stats = {"defect_pixels": sum(r["defect_pixels"] for r in results),
             "samples_with_defects": sum(r["defect_pixels"] > 0 for r in results),
             "grain_only_with_defects": sum(r["grain_only_with_defects"] for r in results),
             "sources": len(sources)}
    if stats["grain_only_with_defects"]:
        raise SystemExit(f"{stats['grain_only_with_defects']} grain-only samples have defect labels")
    return stats
