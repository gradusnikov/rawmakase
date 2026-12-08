"""The defect model of generator version 3: how many dust specks and hairs land on a piece
of film, where, how dense and how sharp, and what shape each one has.

Everything is in physical units and converted to pixels at the sample's sampling
(`px_per_mm`), so a camera-digitized negative (about 50 px/mm) gets the same film area's
defects as a 3600 dpi scan (141.7 px/mm), smaller in pixels:

- **Counts** scale with the canvas's film area: a density per mm² is drawn for each
  sample from the training scans' annotation densities (dust family: Dust + Dirt; hair
  family: Short + Long hair), jittered, and the count is Poisson. This is a sampling prior
  from FILM-AA's damaged frames, not a measurement of contamination on any other film.
- **Layout** (positions over the whole canvas, opacity, defocus, scale jitter, angle,
  flip) comes from one random stream and **shape** from per-defect streams, so two
  datasets that differ only in the exemplar share (procedural-only against mixed) have
  the same defects in the same places with only their shapes changed.
- **Shape**: with probability `exemplar_share` a FILM-AA exemplar of the defect's class
  (from this partition's scans only), else a procedural blob or strand. An exemplar is
  rotated by any angle, flipped, scaled from its source sampling (about 139 px/mm) to the
  target, and placed with subpixel accuracy by resampling on a 4× grid and averaging, so
  thin hairs keep their attenuation as they shrink below a pixel.
- **Defocus**: a defect on the side of the film away from the focus plane is blurred: most
  defects get little extra blur, a share get a strong one (soft blobs). Exemplars already
  carry their source scan's blur, so their extra blur is drawn from the same range without
  any sharpening; the shared scan blur is applied later to the whole image.

Attenuation is the maximum over overlapping defects (one occluder in front of another),
times each defect's opacity. No scratches are ever drawn."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

SCANNER_PX_PER_MM = 3600 / 25.4
EXEMPLAR_PX_PER_MM = 139.0
SUPER = 4
FAMILIES = {"dust": ("Dust", "Dirt"), "hair": ("Short hair", "Long hair")}


@dataclass
class DefectModel:
    exemplar_share: float = 0.0
    # Per-scan annotation densities (per mm²) of each family, from the library's training
    # scans; filled by `density_prior`.
    densities: list = field(default_factory=list)
    class_weights: dict = field(default_factory=dict)
    density_jitter: float = 0.5          # sigma of a log-normal factor on the drawn density
    opacity: tuple = (0.35, 1.0)
    scale_jitter: tuple = (0.8, 1.2)
    soft_share: float = 0.25             # share of defects strongly out of focus
    sharp_defocus_mm: tuple = (0.0, 0.004)
    soft_defocus_mm: tuple = (0.008, 0.03)
    # Procedural sizes, in mm (at 141.7 px/mm: dust radius 0.8–14 px, hair width 0.7–3 px).
    dust_radius_mm: tuple = (0.0056, 0.1)
    hair_width_mm: tuple = (0.005, 0.021)
    short_hair_mm: tuple = (0.1, 0.5)
    long_hair_mm: tuple = (0.5, 2.5)
    # The largest exemplar's extent (its diagonal) in source pixels, for the placement reach.
    max_exemplar_px: float = 0.0
    # A second library of measured exemplars from the scanner itself (`--scanner-library`):
    # the share of exemplar shapes taken from it when it holds the class. Its masks are
    # measured attenuation at SCANNER_PX_PER_MM, used as measured (opacity 1).
    scanner_share: float = 0.0
    # Broad soft defects: a separate population of large, strongly defocused blobs and
    # fibres (what camera-digitized negatives show, cause unestablished: holder glass,
    # base-side dust...). Sizes are effective projected sizes on the film. Its own density
    # per mm² and its own random streams; None leaves it out entirely (and every earlier
    # set reproducible), 0 configures its geometry (canvas, reach) with no defects, so a
    # control set pairs pixel for pixel with a set that has them.
    broad_density: float | None = None
    broad_fibre_share: float = 0.35
    broad_diameter_mm: tuple = (0.3, 1.2)       # blobs, log-uniform
    broad_fibre_width_mm: tuple = (0.1, 0.4)    # fibres, log-uniform
    broad_fibre_length_mm: tuple = (0.5, 3.0)
    broad_defocus_mm: tuple = (0.06, 0.25)
    # The blur sigma drawn is at most size / this ratio: a blob keeps a dark core only
    # while its diameter is several sigmas (central attenuation 1 - exp(-d²/8σ²)).
    broad_min_size_ratio: float = 2.5
    broad_opacity: tuple = (0.8, 1.0)


def max_defocus_mm(model: DefectModel) -> float:
    """The strongest defocus `model` can draw, sharp, soft or broad."""
    broad = model.broad_defocus_mm[1] if model.broad_density is not None else 0.0
    return max(model.sharp_defocus_mm[1], model.soft_defocus_mm[1], broad)


# A broad blob's outline wobbles up to this factor of its radius (`broad_blob`).
BROAD_WOBBLE = 1.75


def broad_extent_mm(model: DefectModel) -> float:
    """How far a broad defect reaches from its centre: half the largest shape (a blob's
    wobbled outline, or a fibre's half length, its bend bounded by `broad_fibre`, plus
    half its width), plus its blur's reach (4 sigma: it is padded so)."""
    if model.broad_density is None:
        return 0.0
    blob = model.broad_diameter_mm[1] / 2 * BROAD_WOBBLE
    fibre = model.broad_fibre_length_mm[1] / 2 + model.broad_fibre_width_mm[1] / 2
    return max(blob, fibre) + 4 * model.broad_defocus_mm[1]


def _patch_size(half: float) -> int:
    """An even patch side holding everything within `half` pixels of its centre, plus
    room for the subpixel offset and the area averaging."""
    n = int(np.ceil(2 * half)) + 8
    return n + n % 2


def broad_blob(rng: np.random.Generator, radius: float, frac: tuple[float, float]) -> np.ndarray:
    """A broad blob of `radius` pixels: the dust blob's wobbled outline, in a patch
    sized for the whole outline (centre at the patch's centre plus `frac`)."""
    n = _patch_size(radius * BROAD_WOBBLE)
    yy, xx = np.mgrid[0:n * SUPER, 0:n * SUPER] / SUPER - (n / 2 + np.array(frac)[:, None, None])
    ang = np.arctan2(yy, xx)
    wobble = 1 + sum(rng.uniform(-0.25, 0.25) * np.cos(k * ang + rng.uniform(0, 6.3)) for k in (2, 3, 5))
    big = (np.hypot(yy, xx) / max(radius, 1e-6) < wobble).astype(np.float64)
    return big.reshape(n, SUPER, n, SUPER).mean((1, 3))


def broad_fibre(rng: np.random.Generator, length: float, width: float, frac: tuple[float, float]) -> np.ndarray:
    """A broad fibre: a bezier strand `length` pixels between its ends, `width` wide. Its
    control point lies within half the length of the centre, so the whole curve (inside
    the hull of its ends and control point) is within half the length of it; the patch
    holds that and half the width."""
    n = _patch_size(length / 2 + width / 2)
    p0 = np.array([n / 2, n / 2]) + np.array(frac)
    d = rng.normal(size=2)
    d /= np.linalg.norm(d) + 1e-9
    a, b = p0 - d * length / 2, p0 + d * length / 2
    bend = rng.normal(scale=length * 0.25, size=2)
    bend *= min(1.0, length / 2 / max(np.linalg.norm(bend), 1e-9))
    mid = p0 + bend
    t = np.linspace(0, 1, max(int(length * SUPER * 2), 8))[:, None]
    pts = ((1 - t) ** 2 * a + 2 * (1 - t) * t * mid + t ** 2 * b) * SUPER
    grid = np.zeros((n * SUPER, n * SUPER), bool)
    ij = np.round(pts).astype(int)
    grid[ij[:, 0], ij[:, 1]] = True
    big = (ndimage.distance_transform_edt(~grid) <= width * SUPER / 2).astype(np.float64)
    return big.reshape(n, SUPER, n, SUPER).mean((1, 3))


def density_prior(library: Path, partition: str = "train") -> tuple[list, dict]:
    """Per-scan densities per mm² of the dust and hair families, and the class mix within
    each family, from all annotations (accepted or not) of `partition`'s scans."""
    manifest = json.loads((library / "manifest.json").read_text())
    densities, counts = [], {c: 0 for fam in FAMILIES.values() for c in fam}
    for scan, info in sorted(manifest["scans"].items()):
        if info["partition"] != partition:
            continue
        w, h = info["size"]
        area = (w / EXEMPLAR_PX_PER_MM) * (h / EXEMPLAR_PX_PER_MM)
        per = {fam: 0 for fam in FAMILIES}
        for e in manifest["exemplars"]:
            if e["scan"] != scan:
                continue
            for fam, classes in FAMILIES.items():
                if e["class"] in classes:
                    per[fam] += 1
                    counts[e["class"]] += 1
        densities.append({fam: n / area for fam, n in per.items()})
    weights = {fam: {c: counts[c] / max(sum(counts[x] for x in classes), 1) for c in classes}
               for fam, classes in FAMILIES.items()}
    return densities, weights


def layout(rng: np.random.Generator, canvas: int, px_per_mm: float, model: DefectModel) -> list[dict]:
    """The defects of one sample: class, position (anywhere on the canvas), opacity,
    defocus, scale jitter, angle and flip."""
    if not model.densities:
        return []
    area_mm2 = (canvas / px_per_mm) ** 2
    base = model.densities[int(rng.integers(len(model.densities)))]
    out = []
    for fam in FAMILIES:
        density = base[fam] * float(np.exp(rng.normal(0, model.density_jitter)))
        n = int(rng.poisson(density * area_mm2))
        classes = list(model.class_weights[fam])
        p = np.array([model.class_weights[fam][c] for c in classes])
        for _ in range(n):
            cls = classes[int(rng.choice(len(classes), p=p / p.sum()))]
            soft = rng.random() < model.soft_share
            defocus = rng.uniform(*(model.soft_defocus_mm if soft else model.sharp_defocus_mm)) * px_per_mm
            out.append({"family": fam, "class": cls, "x": float(rng.uniform(0, canvas)), "y": float(rng.uniform(0, canvas)),
                        "opacity": float(rng.uniform(*model.opacity)), "defocus_px": float(defocus), "soft": bool(soft),
                        "scale_jitter": float(rng.uniform(*model.scale_jitter)),
                        "angle": float(rng.uniform(0, 2 * np.pi)), "flip": bool(rng.random() < 0.5)})
    return out


def broad_layout(rng: np.random.Generator, canvas: int, px_per_mm: float, model: DefectModel) -> list[dict]:
    """The broad soft defects of one sample (`DefectModel.broad_density`), from their own
    stream: size and blur drawn together so most keep a dark core."""
    if not model.broad_density:
        return []
    out = []
    for _ in range(int(rng.poisson(model.broad_density * (canvas / px_per_mm) ** 2))):
        fibre = rng.random() < model.broad_fibre_share
        size = float(np.exp(rng.uniform(*np.log(model.broad_fibre_width_mm if fibre else model.broad_diameter_mm))))
        lo, hi = model.broad_defocus_mm
        sigma = float(rng.uniform(lo, max(lo, min(hi, size / model.broad_min_size_ratio))))
        d = {"family": "broad", "class": "Broad fibre" if fibre else "Broad blob",
             "x": float(rng.uniform(0, canvas)), "y": float(rng.uniform(0, canvas)),
             "opacity": float(rng.uniform(*model.broad_opacity)), "defocus_px": sigma * px_per_mm, "soft": True,
             "size_mm": size, "angle": float(rng.uniform(0, 2 * np.pi)), "flip": False, "scale_jitter": 1.0}
        if fibre:
            d["length_mm"] = float(rng.uniform(*model.broad_fibre_length_mm))
        out.append(d)
    return out


def resample(mask: np.ndarray, scale: float, angle: float, flip: bool, frac: tuple[float, float]) -> np.ndarray:
    """`mask` rotated by `angle`, flipped, scaled by `scale` and shifted by the subpixel
    offset `frac` (y, x), on a 4× grid averaged back to pixels (area-integrated)."""
    if flip:
        mask = mask[:, ::-1]
    # Zero-padded first: a mask cropped tight to its support has foreground on its edge,
    # which the interpolation must blend toward empty film, not cut off.
    mask = np.pad(mask, 2)
    h, w = mask.shape
    extent = int(np.ceil(np.hypot(h, w) * scale)) + 4
    n = extent * SUPER
    c, s = np.cos(angle), np.sin(angle)
    # Output (supersampled) coordinates → source coordinates.
    m = np.array([[c, s], [-s, c]]) / (scale * SUPER)
    centre_out = np.array([n / 2 + frac[0] * SUPER, n / 2 + frac[1] * SUPER])
    centre_in = np.array([(h - 1) / 2, (w - 1) / 2])
    offset = centre_in - m @ centre_out
    big = ndimage.affine_transform(mask.astype(np.float64), m, offset=offset, output_shape=(n, n), order=1, cval=0.0)
    return big.reshape(extent, SUPER, extent, SUPER).mean((1, 3))


def procedural(rng: np.random.Generator, cls: str, px_per_mm: float, model: DefectModel,
               scale: float, frac: tuple[float, float]) -> np.ndarray:
    """A procedural blob (dust family) or bezier strand (hairs), as a local patch."""
    if cls in FAMILIES["dust"]:
        radius = float(np.exp(rng.uniform(*np.log(model.dust_radius_mm)))) * px_per_mm * scale
        n = int(np.ceil(radius * 2.6)) + 4
        yy, xx = np.mgrid[0:n * SUPER, 0:n * SUPER] / SUPER - (n / 2 + np.array(frac)[:, None, None])
        ang = np.arctan2(yy, xx)
        wobble = 1 + sum(rng.uniform(-0.25, 0.25) * np.cos(k * ang + rng.uniform(0, 6.3)) for k in (2, 3, 5))
        big = (np.hypot(yy, xx) / max(radius, 1e-6) < wobble).astype(np.float64)
        return big.reshape(n, SUPER, n, SUPER).mean((1, 3))
    width = float(np.exp(rng.uniform(*np.log(model.hair_width_mm)))) * px_per_mm * max(scale, 0.5)
    lo, hi = model.long_hair_mm if cls == "Long hair" else model.short_hair_mm
    length = float(rng.uniform(lo, hi)) * px_per_mm * scale
    n = int(np.ceil(length)) + 8
    p0 = np.array([n / 2, n / 2]) + np.array(frac)
    d = rng.normal(size=2)
    d /= np.linalg.norm(d) + 1e-9
    a, b = p0 - d * length / 2, p0 + d * length / 2
    mid = (a + b) / 2 + rng.normal(scale=length * 0.25, size=2)
    t = np.linspace(0, 1, max(int(length * SUPER * 2), 8))[:, None]
    pts = ((1 - t) ** 2 * a + 2 * (1 - t) * t * mid + t ** 2 * b) * SUPER
    grid = np.zeros((n * SUPER, n * SUPER), bool)
    ij = np.round(pts).astype(int)
    ok = (ij >= 0).all(1) & (ij < n * SUPER).all(1)
    grid[ij[ok, 0], ij[ok, 1]] = True
    big = (ndimage.distance_transform_edt(~grid) <= width * SUPER / 2).astype(np.float64)
    return big.reshape(n, SUPER, n, SUPER).mean((1, 3))


def render(defects: list[dict], canvas: int, px_per_mm: float, model: DefectModel, library: dict | None,
           shape_rng_for, scanner_library: dict | None = None) -> tuple[np.ndarray, list[dict]]:
    """Attenuation on a `canvas` square from `defects` (from `layout`), each shape drawn
    from `shape_rng_for(k)`; and what each defect became, for provenance. An exemplar shape
    comes from `scanner_library` instead (measured attenuation, as measured) for
    `model.scanner_share` of them; that draw is made only when the share is set."""
    att = np.zeros((canvas, canvas))
    record = []
    for k, d in enumerate(defects):
        rng = shape_rng_for(k)
        use_exemplar = rng.random() < model.exemplar_share and library and library.get(d["class"])
        frac = (d["y"] % 1.0, d["x"] % 1.0)
        if d["family"] == "broad":
            if "length_mm" in d:
                patch = broad_fibre(rng, d["length_mm"] * px_per_mm, d["size_mm"] * px_per_mm, frac)
            else:
                patch = broad_blob(rng, d["size_mm"] / 2 * px_per_mm, frac)
            shape = {"shape": "procedural"}
        elif use_exemplar and model.scanner_share and scanner_library and scanner_library.get(d["class"]) \
                and rng.random() < model.scanner_share:
            pool = scanner_library[d["class"]]
            eid, mask = pool[int(rng.integers(len(pool)))]
            scale = px_per_mm / SCANNER_PX_PER_MM * d["scale_jitter"]
            patch = resample(mask, scale, d["angle"], d["flip"], frac)
            shape = {"shape": "scanner-exemplar", "exemplar": eid, "scale": scale}
            d = {**d, "opacity": 1.0}            # measured attenuation is kept as measured
        elif use_exemplar:
            pool = library[d["class"]]
            eid, mask = pool[int(rng.integers(len(pool)))]
            scale = px_per_mm / EXEMPLAR_PX_PER_MM * d["scale_jitter"]
            patch = resample(mask, scale, d["angle"], d["flip"], frac)
            shape = {"shape": "exemplar", "exemplar": eid, "scale": scale}
        else:
            patch = procedural(rng, d["class"], px_per_mm, model, d["scale_jitter"], frac)
            shape = {"shape": "procedural"}
        if d["family"] == "broad":
            # Padded to the kernel's full 4-sigma reach, empty beyond: a broad halo's tail
            # is kept whole. (Earlier families keep their 3-sigma padding, so their sets
            # stay reproducible.)
            pad = int(np.ceil(4 * d["defocus_px"]))
            patch = ndimage.gaussian_filter(np.pad(patch, pad), d["defocus_px"], mode="constant", truncate=4.0)
        elif d["defocus_px"] > 0.05:
            pad = int(np.ceil(3 * d["defocus_px"]))
            patch = ndimage.gaussian_filter(np.pad(patch, pad), d["defocus_px"])
        ph, pw = patch.shape
        y0, x0 = int(np.floor(d["y"])) - ph // 2, int(np.floor(d["x"])) - pw // 2
        ys, xs = slice(max(0, y0), min(canvas, y0 + ph)), slice(max(0, x0), min(canvas, x0 + pw))
        if ys.start < ys.stop and xs.start < xs.stop:
            piece = patch[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
            att[ys, xs] = np.maximum(att[ys, xs], d["opacity"] * piece)
        record.append({**{k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in d.items()}, **shape})
    return np.clip(att, 0, 1), record


def reach(model: DefectModel, px_per_mm: float) -> int:
    """How far outside the canvas a defect's centre may lie and still reach into it: half
    the longest shape either family can draw (procedural hair, or the largest exemplar at
    the largest scale jitter, rotated), plus its strongest defocus. Shared by paired arms."""
    procedural = model.long_hair_mm[1] * px_per_mm * model.scale_jitter[1]
    exemplar = model.max_exemplar_px * px_per_mm / EXEMPLAR_PX_PER_MM * model.scale_jitter[1]
    blur = max(model.sharp_defocus_mm[1], model.soft_defocus_mm[1])
    ordinary = max(procedural, exemplar) / 2 + 3 * blur * px_per_mm
    return int(np.ceil(max(ordinary, broad_extent_mm(model) * px_per_mm))) + 4
