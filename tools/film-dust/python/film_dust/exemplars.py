"""Defect exemplars from FILM-AA (Ivanova, Williamson & Henderson, Eurographics 2023): soft
dust, dirt and hair shapes cut out of real damaged-film scans, for synthesis.

FILM-AA gives JPEG scans with loose polygons per artifact (Dust, Dirt, Short hair, Long
hair, Scratch). A polygon is a search region, not a mask. For each artifact this module:

1. applies the scan's annotation transform first (the published polygons of scans 8–10
   are at 1/1.5 of the image's scale, as the upstream code corrects them), recorded per
   scan in the manifest;
2. estimates the local background as a robust plane on an annulus around the polygon that
   excludes every other annotation (and its margin), widening the annulus when too little
   of it is usable, and the noise as the residuals' robust deviation;
3. grows the artifact's support from confident seed pixels inside the polygon to connected
   pixels clearly above the background, and turns the contrast into a soft mask scaled by
   a robust foreground level (not the single brightest pixel);
4. rejects, with a reason, artifacts with no credible background, too little contrast, a
   support that fills its search region, contact with the image border, or a scratch
   nearby. Scratches are never exemplars.

The masks are appearance-derived soft shapes: the JPEGs went through Lightroom's tone
mapping, sharpening and compression, so they are not physical coverage or opacity, and
they already carry the source scan's blur. Synthesis applies its own opacity and limited
extra blur on top.

Scans are partitioned as whole groups (train/validation/test), decided once and recorded
with the source files' md5s and the provenance and licence evidence. Nothing here is used
at inference."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

EXTRACTOR_VERSION = 3  # 2: seeds inside the polygon, overlaps refused, mask digests; 3: support at the image edge refused
CLASSES = ("Dust", "Dirt", "Short hair", "Long hair")
SCRATCH = "Scratch"
# Upstream (damage_generator/scans.py at bffc465) scales the polygons of these scans by 1.5.
DEFAULT_TRANSFORMS = {"Scan (8)": 1.5, "Scan (9)": 1.5, "Scan (10)": 1.5}


@dataclass
class ExtractConfig:
    convention: str = "linear"          # "linear" (sRGB-decoded) or "encoded" (JPEG values)
    search_margin: int = 2              # pixels the polygon is grown by to search for support
    exclusion_margin: int = 4           # pixels around other annotations kept out of the background
    annulus: tuple[int, int] = (4, 12)  # inner and outer radius of the background ring
    annulus_max: int = 32               # the ring may widen to this when too little of it is usable
    min_background: int = 60            # usable ring pixels needed
    seed_snr: float = 6.0               # seed pixels stand this many noise deviations above background
    support_snr: float = 2.5            # support pixels this many
    min_peak_snr: float = 8.0           # an artifact's robust foreground must reach this
    max_fill: float = 0.92              # support filling more of the search region than this is refused
    scratch_margin: int = 12            # artifacts this close to a scratch are refused
    max_overlap: float = 0.05           # share of support inside another annotation tolerated
    version: int = EXTRACTOR_VERSION
    extra: dict = field(default_factory=dict)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_scan(path: Path, convention: str) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), np.float64) / 255.0
    if convention == "linear":
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    elif convention != "encoded":
        raise ValueError(f"unknown convention {convention}")
    return rgb.mean(axis=2)


def polygons(json_path: Path, scale: float) -> list[dict]:
    data = json.loads(json_path.read_text())
    out = []
    for key, a in sorted(data.items(), key=lambda kv: int(kv[0])):
        pts = np.array([[p["x"], p["y"]] for p in a["points"]], np.float64) * scale
        out.append({"index": int(key), "class": a["label"]["name"], "points": pts})
    return out


def rasterize(points: np.ndarray, shape: tuple[int, int], origin=(0, 0)) -> np.ndarray:
    """A polygon's pixels (by pixel centre) in a window of `shape` at `origin` (x, y)."""
    img = Image.new("L", (shape[1], shape[0]), 0)
    if len(points) >= 3:
        ImageDraw.Draw(img).polygon([(x - origin[0], y - origin[1]) for x, y in points], fill=1, outline=1)
    else:
        ImageDraw.Draw(img).line([(x - origin[0], y - origin[1]) for x, y in points], fill=1, width=1)
    return np.asarray(img, bool)


def robust_plane(ys, xs, values):
    """A plane a + b·x + c·y fitted to `values`, refitted twice without outliers; the plane
    and the residuals' robust deviation."""
    keep = np.ones(len(values), bool)
    coef = np.zeros(3)
    for _ in range(3):
        a = np.stack([np.ones(keep.sum()), xs[keep], ys[keep]], 1)
        coef, *_ = np.linalg.lstsq(a, values[keep], rcond=None)
        res = values - (coef[0] + coef[1] * xs + coef[2] * ys)
        sigma = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-9
        keep = np.abs(res) < 3 * sigma
        if keep.sum() < 10:
            break
    return coef, float(sigma)


def extract_scan(image: np.ndarray, annotations: list[dict], cfg: ExtractConfig) -> list[dict]:
    """Every annotation of one scan, accepted with its mask or refused with a reason."""
    h, w = image.shape
    pad = cfg.annulus_max + cfg.exclusion_margin + 4
    boxes = []
    for a in annotations:
        x0, y0 = np.floor(a["points"].min(0)).astype(int)
        x1, y1 = np.ceil(a["points"].max(0)).astype(int) + 1
        boxes.append((x0, y0, x1, y1))
    results = []
    for i, a in enumerate(annotations):
        r = {"index": a["index"], "class": a["class"], "points": a["points"].round(2).tolist()}
        results.append(r)
        if a["class"] == SCRATCH:
            r["rejected"] = "scratch"
            continue
        x0, y0, x1, y1 = boxes[i]
        if x0 < 1 or y0 < 1 or x1 > w - 1 or y1 > h - 1:
            r["rejected"] = "touches the image border"
            continue
        wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
        wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
        win = image[wy0:wy1, wx0:wx1]
        shape = win.shape
        poly = rasterize(a["points"], shape, (wx0, wy0))
        if not poly.any():
            r["rejected"] = "empty polygon"
            continue
        # Other annotations in the window, kept out of the background (and scratches out of
        # the artifact's neighbourhood).
        others = np.zeros(shape, bool)
        scratch_near = np.zeros(shape, bool)
        for j, b in enumerate(annotations):
            if j == i:
                continue
            bx0, by0, bx1, by1 = boxes[j]
            if bx1 < wx0 or by1 < wy0 or bx0 > wx1 or by0 > wy1:
                continue
            m = rasterize(b["points"], shape, (wx0, wy0))
            others |= m
            if b["class"] == SCRATCH:
                scratch_near |= m
        if scratch_near.any():
            near = ndimage.binary_dilation(scratch_near, iterations=cfg.scratch_margin)
            if (near & ndimage.binary_dilation(poly, iterations=cfg.search_margin)).any():
                r["rejected"] = "near a scratch"
                continue
        excluded = ndimage.binary_dilation(others, iterations=cfg.exclusion_margin)
        inner, outer = cfg.annulus
        ring = None
        while outer <= cfg.annulus_max:
            ring = (ndimage.binary_dilation(poly, iterations=outer) & ~ndimage.binary_dilation(poly, iterations=inner)
                    & ~excluded)
            if ring.sum() >= cfg.min_background:
                break
            outer += 6
        if ring is None or ring.sum() < cfg.min_background:
            r["rejected"] = "no credible background"
            continue
        ys, xs = np.nonzero(ring)
        coef, sigma = robust_plane(ys.astype(float), xs.astype(float), win[ring])
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        contrast = win - (coef[0] + coef[1] * xx + coef[2] * yy)
        search = ndimage.binary_dilation(poly, iterations=cfg.search_margin) & ~(others & ~poly)
        # Seeds lie inside the annotation itself; support may grow from them into the margin.
        seed = poly & (contrast > cfg.seed_snr * sigma)
        if not seed.any():
            r["rejected"] = "no pixel clearly above the background"
            continue
        candidate = search & (contrast > cfg.support_snr * sigma)
        lab, _ = ndimage.label(candidate, np.ones((3, 3)))
        keep = np.unique(lab[seed & candidate])
        support = np.isin(lab, keep[keep > 0])
        fg = float(np.percentile(contrast[support], 90))
        if fg < cfg.min_peak_snr * sigma:
            r["rejected"] = "too little contrast"
            continue
        if support.sum() > cfg.max_fill * search.sum():
            r["rejected"] = "support fills its search region"
            continue
        # An artifact overlapping another annotation (a speck on a hair, two specks fused)
        # is not an isolated shape of its class: refused rather than kept under one label.
        if (support & others).sum() > cfg.max_overlap * support.sum():
            r["rejected"] = "overlaps another annotation"
            continue
        mask = np.clip(contrast / fg, 0, 1) * support
        ys, xs = np.nonzero(support)
        cy0, cy1, cx0, cx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        # Support reaching the source image's edge is cut there: not an isolated shape.
        if wx0 + cx0 == 0 or wy0 + cy0 == 0 or wx0 + cx1 == w or wy0 + cy1 == h:
            r["rejected"] = "support touches the image border"
            continue
        r.update({
            "mask": mask[cy0:cy1, cx0:cx1].astype(np.float32),
            "bbox": [int(wx0 + cx0), int(wy0 + cy0), int(wx0 + cx1), int(wy0 + cy1)],
            "area": int(support.sum()), "contrast_snr": float(fg / sigma), "background_sigma": sigma,
            "background_level": float(coef[0] + coef[1] * xs.mean() + coef[2] * ys.mean()),
            "saturated_fraction": float((win[support] >= image.max() * 0.995).mean()),
            "ring_pixels": int(ring.sum()),
        })
    return results


def scan_groups(paths: list[Path], threshold: float = 0.9) -> list[list[str]]:
    """Scans grouped when their downsampled images correlate above `threshold` (a repeat or
    near-repeat scan of one piece of film); one group per scan otherwise."""
    thumbs = {}
    for p in paths:
        t = np.asarray(Image.open(p).convert("L").resize((256, 176)), np.float64)
        t = (t - t.mean()) / (t.std() + 1e-9)
        thumbs[p.stem] = t
    names = sorted(thumbs)
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            n = parent[n]
        return n
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if float((thumbs[a] * thumbs[b]).mean()) > threshold:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return sorted(groups.values())


def build(source: Path, out: Path, partition: dict[str, str], cfg: ExtractConfig, provenance: dict,
          transforms: dict[str, float] | None = None) -> dict:
    """Extracts every scan in `source` into `out` (one .npz of masks per scan and
    `manifest.json`), with each scan's group partition from `partition` (scan stem → train,
    validation or test). Refuses to overwrite an existing library."""
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds an exemplar library")
    transforms = DEFAULT_TRANSFORMS if transforms is None else transforms
    scans = sorted(source.glob("*.jpg"))
    missing = [p.stem for p in scans if p.stem not in partition]
    if missing:
        raise SystemExit(f"no partition for {missing}")
    out.mkdir(parents=True)
    from .provenance import code_digest
    manifest = {"extractor": asdict(cfg), "extractor_code": code_digest(), "provenance": provenance, "scans": {},
                "exemplars": []}
    for p in scans:
        anns = polygons(p.with_suffix(".json"), transforms.get(p.stem, 1.0))
        image = load_scan(p, cfg.convention)
        results = extract_scan(image, anns, cfg)
        masks = {}
        for r in results:
            if "mask" in r:
                eid = f"{p.stem}#{r['index']}"
                masks[eid] = r.pop("mask")
                r["id"] = eid
                r["mask_sha256"] = mask_digest(masks[eid])
            r["scan"] = p.stem
            r["partition"] = partition[p.stem]
            manifest["exemplars"].append(r)
        np.savez_compressed(out / f"{p.stem}.npz", **{k.replace("#", "_"): v for k, v in masks.items()})
        manifest["scans"][p.stem] = {
            "jpg_md5": md5(p), "json_md5": md5(p.with_suffix(".json")), "size": list(image.shape[::-1]),
            "annotation_scale": transforms.get(p.stem, 1.0), "partition": partition[p.stem],
            "accepted": len(masks), "annotations": len(results)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def mask_digest(mask: np.ndarray) -> str:
    m = np.ascontiguousarray(mask, np.float32)
    return hashlib.sha256(str(m.shape).encode() + m.tobytes()).hexdigest()


def load_library(folder: Path, partition: str) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Accepted exemplars of `partition` by class: (id, float mask) pairs, each checked
    against the digest its manifest recorded when it was extracted."""
    manifest = json.loads((folder / "manifest.json").read_text())
    by_scan: dict[str, list[dict]] = {}
    for e in manifest["exemplars"]:
        if e.get("id") and e["partition"] == partition:
            by_scan.setdefault(e["scan"], []).append(e)
    out: dict[str, list[tuple[str, np.ndarray]]] = {c: [] for c in CLASSES}
    for scan, entries in sorted(by_scan.items()):
        masks = np.load(folder / f"{scan}.npz")
        for e in entries:
            mask = masks[e["id"].replace("#", "_")].astype(np.float32)
            if mask_digest(mask) != e.get("mask_sha256"):
                raise SystemExit(f"exemplar {e['id']} in {folder} doesn't match its recorded digest")
            out[e["class"]].append((e["id"], mask))
    return out
