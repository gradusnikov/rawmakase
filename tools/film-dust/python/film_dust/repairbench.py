"""Repair benchmark on synthetic pairs: how close healing brings a damaged sample to its
clean twin, through the native repair path (`film-dust heal-tensor`, the same threshold →
dilation → film clipping → refusal → healer as for scans).

For each sample, three conditions:

- **none**: the damaged sample as it is (the floor every repair must beat);
- **oracle**: the mask is the true damage support, all synthetic coverage above the ignore
  level (2%), weak damage included: it measures the healer alone on the support;
- **extent**: the mask is the visible damage extent (the twins differing by more than
  `EXTENT_RELATIVE`): the healer given a broad defect's whole halo;
- **predicted**: a model pack's confidence (`film-dust run-tensor --tiled`): detector and
  healer together.

Measured against the clean twin, in the samples' own scanner-linear values:

- inside the true support (every defect, missed, refused or unhealed ones included);
- in the requested repair band (the requested mask outside the support);
- outside the requested mask, where nothing may change (a check, expected 0);
- false repairs: requested pixels and components on clean film (no support within 3 px
  and outside the visible damage extent);
- damage extent left: visible damage outside the requested mask, and its residual error;
- core (coverage >= 0.25) and faint-tail errors apart, and a low-frequency (grain-averaged)
  error: pixel error against the clean twin's own grain charges a faithful refill as much as
  an unrepaired faint tail, so the pixel error alone favours masks that leave tails;
- the healer's share of regions filled by diffusion rather than from a donor;
- grain: the detrended residual's deviation in repaired clean-reference pixels, healed
  against clean (1 means the healed texture is as grainy as the film around it).

Denominators are kept: samples, requested, refused, unhealed and film-edge counts. The film
region is the whole crop: a crop edge is not a physical film boundary, and refusal shares are
crop shares, not frame shares."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import native

IGNORE_LEVEL = 0.02


def residual(x: np.ndarray) -> np.ndarray:
    arr = x.astype(np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    lg = np.log(np.clip(arr, 1e-4, None))
    return lg - ndimage.gaussian_filter(lg, 4)


def heal(damaged: np.ndarray, confidence: np.ndarray, tmp: Path, **repair) -> tuple[np.ndarray, np.ndarray, dict]:
    np.save(tmp / "x.npy", damaged.astype(np.float32))
    np.save(tmp / "m.npy", confidence.astype(np.float32))
    h, w = damaged.shape[:2]
    (tmp / "film.json").write_text(json.dumps({"rect": [0, 0, w, h]}))
    args = ["heal-tensor", "--input", tmp / "x.npy", "--mask", tmp / "m.npy", "--film-region", tmp / "film.json",
            "--out", tmp / "out"]
    for k, v in repair.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    native.run(*args)
    return (np.load(tmp / "out" / "healed.npy"), np.load(tmp / "out" / "repair_mask.npy").astype(bool),
            json.loads((tmp / "out" / "heal.json").read_text())["outcome"])


# The visible damage extent: where the damaged twin differs from the clean one by more than
# this share of the clean value (both share their noise, so the difference is the damage).
EXTENT_RELATIVE = 0.01
# The core of a defect: coverage at least this (its faint tail is the rest of the support).
CORE_COVERAGE = 0.25
# The low-frequency residual's blur: wide enough to average the grain away, so a repair
# that fills a defect with different but faithful grain isn't charged for it.
LOWFREQ_SIGMA = 3.0


def measure(clean, damaged, healed, support, requested, refused: bool = False, coverage=None) -> dict:
    diff = healed.astype(np.float64) - clean
    err = np.abs(diff).mean(axis=-1) if diff.ndim == 3 else np.abs(diff)
    # Pixel error against the clean twin's own grain charges a faithful refill (different
    # grain) as much as an unrepaired faint tail, which favours masks that leave tails alone.
    # So the error is also given split into core and tail, and low-pass filtered.
    if diff.ndim == 3:
        lowfreq = np.abs(ndimage.gaussian_filter(diff, (LOWFREQ_SIGMA, LOWFREQ_SIGMA, 0.0))).mean(axis=-1)
    else:
        lowfreq = np.abs(ndimage.gaussian_filter(diff, LOWFREQ_SIGMA))
    band = requested & ~support
    # Visible damage: where the twins differ by more than EXTENT_RELATIVE of the clean
    # value (they share their noise, so the difference is the damage alone). A repair
    # there is not a false repair, however far it lies from the support.
    ext = np.abs(damaged.astype(np.float64) - clean) > EXTENT_RELATIVE * np.abs(clean)
    extent = ext.any(axis=-1) if ext.ndim == 3 else ext
    changed = np.abs(healed - damaged) > 1e-7
    changed_2d = changed.any(axis=-1) if changed.ndim == 3 else changed
    near = ndimage.binary_dilation(support, iterations=3) | extent
    false = requested & ~near
    out = {
        "support_px": int(support.sum()), "support_abs_error": float(err[support].sum()),
        "band_px": int(band.sum()), "band_abs_error": float(err[band].sum()),
        "outside_changed_px": int(changed_2d[~requested].sum()),
        "requested_px": int(requested.sum()), "false_px": int(false.sum()),
        "false_components": int(ndimage.label(false)[1]),
        "support_lowfreq_abs_error": float(lowfreq[support].sum()),
    }
    if coverage is not None:
        core = support & (coverage >= CORE_COVERAGE)
        tail = support & ~core
        out.update(core_px=int(core.sum()), core_abs_error=float(err[core].sum()),
                   core_lowfreq_abs_error=float(lowfreq[core].sum()),
                   tail_px=int(tail.sum()), tail_abs_error=float(err[tail].sum()),
                   tail_lowfreq_abs_error=float(lowfreq[tail].sum()))
    # Damage left outside the request: the halo of a broad soft defect a tight mask misses
    # leaves a ring there after healing.
    left = extent & ~requested
    out.update(extent_px=int(extent.sum()), extent_left_px=int(left.sum()), extent_left_abs_error=float(err[left].sum()))
    # Grain preservation is measured where the repair actually wrote (true defects
    # included), against the clean twin's detrended texture there; a refused request
    # repaired nothing and takes no part. False repairs on clean film are reported apart.
    if not refused:
        repaired = requested & changed_2d
        rc, rh = residual(clean), residual(healed)
        for name, where in (("grain_ratio", repaired), ("false_grain_ratio", repaired & ~near)):
            if where.sum() > 20:
                out[name] = float(rh[where].std() / max(rc[where].std(), 1e-9))
    return out


def bench(samples: list[Path], pack: Path | None, runtime: Path | None, threshold: float = 0.5,
          dilation: int = 2, max_coverage: float = 0.02) -> dict:
    rows = []
    conditions = ["none", "oracle", "extent"] + (["predicted"] if pack else [])
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for path in samples:
            d = np.load(path)
            clean, damaged, coverage = d["clean"].astype(np.float64), d["damaged"], d["coverage"]
            support = coverage > IGNORE_LEVEL
            row = {"sample": path.name}
            row["none"] = measure(clean, damaged, damaged, support, np.zeros_like(support), coverage=coverage)
            healed, req, outcome = heal(damaged, support.astype(np.float32), tmp, threshold=0.5, dilation=dilation,
                                        max_coverage=max_coverage)
            row["oracle"] = {**measure(clean, damaged, healed, support, req, outcome.get("refused", False), coverage=coverage),
                             "outcome": outcome}
            ext = np.abs(damaged.astype(np.float64) - clean) > EXTENT_RELATIVE * np.abs(clean)
            extent = ext.any(axis=-1) if ext.ndim == 3 else ext
            healed, req, outcome = heal(damaged, extent.astype(np.float32), tmp, threshold=0.5, dilation=dilation,
                                        max_coverage=max_coverage)
            row["extent"] = {**measure(clean, damaged, healed, support, req, outcome.get("refused", False), coverage=coverage),
                             "outcome": outcome}
            if pack:
                pack_channels = int(json.loads((pack / "dust-model.json").read_text())["input"]["channels"])
                if pack_channels == 3 and damaged.ndim == 2:
                    model_in = np.repeat(damaged[..., None], 3, axis=-1)
                elif pack_channels == 1 and damaged.ndim == 3:
                    model_in = damaged.mean(axis=-1)
                else:
                    model_in = damaged
                conf = native.run_tensor(pack, model_in, tiled=True, runtime=runtime)
                healed, req, outcome = heal(damaged, conf, tmp, threshold=threshold, dilation=dilation,
                                            max_coverage=max_coverage)
                row["predicted"] = {**measure(clean, damaged, healed, support, req, outcome.get("refused", False), coverage=coverage),
                                    "outcome": outcome}
            rows.append(row)
    summary = {}
    for c in conditions:
        t = lambda k: sum(r[c].get(k, 0) for r in rows)
        outs = [r[c].get("outcome", {}) for r in rows]
        grains = [r[c]["grain_ratio"] for r in rows if "grain_ratio" in r[c]]
        fgrains = [r[c]["false_grain_ratio"] for r in rows if "false_grain_ratio" in r[c]]
        donor = sum(o.get("from_donor", 0) for o in outs)
        diffused = sum(o.get("diffused", 0) for o in outs)
        regions = donor + diffused
        summary[c] = {
            "samples": len(rows), "support_px": t("support_px"),
            "support_mean_abs_error": t("support_abs_error") / max(t("support_px"), 1),
            "band_mean_abs_error": t("band_abs_error") / max(t("band_px"), 1), "band_px": t("band_px"),
            "outside_changed_px": t("outside_changed_px"), "requested_px": t("requested_px"),
            "false_px": t("false_px"), "false_components": t("false_components"),
            "extent_px": t("extent_px"), "extent_left_share": t("extent_left_px") / max(t("extent_px"), 1),
            "extent_left_mean_abs_error": t("extent_left_abs_error") / max(t("extent_left_px"), 1),
            "refused_samples": sum(bool(o.get("refused")) for o in outs),
            "unhealed_px": sum(o.get("unhealed_pixels", 0) for o in outs),
            "film_edge_px": sum(o.get("at_film_edge_pixels", 0) for o in outs),
            "grain_ratio_median": float(np.median(grains)) if grains else None, "grain_ratio_samples": len(grains),
            "false_grain_ratio_median": float(np.median(fgrains)) if fgrains else None,
            "false_grain_ratio_samples": len(fgrains),
            "support_lowfreq_mean_abs_error": t("support_lowfreq_abs_error") / max(t("support_px"), 1),
            "core_px": t("core_px"), "core_mean_abs_error": t("core_abs_error") / max(t("core_px"), 1),
            "core_lowfreq_mean_abs_error": t("core_lowfreq_abs_error") / max(t("core_px"), 1),
            "tail_px": t("tail_px"), "tail_mean_abs_error": t("tail_abs_error") / max(t("tail_px"), 1),
            "tail_lowfreq_mean_abs_error": t("tail_lowfreq_abs_error") / max(t("tail_px"), 1),
            "healed_regions": regions, "donor_regions": donor, "diffused_regions": diffused,
            "diffused_share": diffused / max(regions, 1),
        }
    return {"conditions": summary, "threshold": threshold, "dilation": dilation, "max_coverage": max_coverage,
            "pack": str(pack) if pack else None, "film_region": "whole crop (not a physical film edge)", "rows": rows}
