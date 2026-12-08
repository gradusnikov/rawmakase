"""`film-dust-train --config FILE`: trains the compact U-Net with masked BCE + Dice
on synthetic monochrome pairs and, for fine-tuning, IR-labelled crops of training
frames mixed with synthetic replay.

Everything that decides a comparison is in the config and recorded with every
checkpoint before training starts: seeds, data and replay mix, crop sampling, budget,
early-stopping rule and the selection criterion. Only the training partition's frames
are read for IR crops; a frame of another partition in the config is an error.

Config (JSON):
    {"seed": 0, "out": "runs/syn", "model": {"base": 16, "depth": 4},
     "crop": 256, "batch": 16, "steps": 4000, "lr": 1e-3, "init": null,
     "data": {"synthetic": ["synth/train"],
              "ir": {"split": "split.json", "canonical": "canonical", "labels": "labels"},
              "mix": {"synthetic": 1, "ir": 0},
              "ir_crops": {"positive": 0.5, "clean": 0.25, "hard": 0.25}},
     "augment": {"exposure": [0.8, 1.25]},
     "validation": {"synthetic": ["synth/validation"], "every": 250, "patience": 6,
                    "primary": ["synth/validation"], "select": "macro",
                    "guard": {"recall_drop": 0.05, "grain_fp_per_mp": null, "grain_fp_factor": 1.25,
                              "per_set": {"recall_drop": 0.05, "precision_drop": 0.05,
                                          "grain_fp_factor": 1.25}}}}

`select` "macro" chooses by the mean dice of the `primary` sets holding defects (each set
once); a metric name ("dice") pools it over the primary sets. Sets outside `primary` are
reported, never selected on. With `init`, `guard` is required (null opts out explicitly).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from . import LABEL_DEFECT, LABEL_IGNORE
from .provenance import code_digest


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_channels(x: np.ndarray, in_channels: int) -> np.ndarray:
    """Normalizes a crop to `in_channels` (1 -> H×W, 3 -> H×W×3); monochrome crops
    are replicated to `[I, I, I]` for 3-channel models."""
    x = np.asarray(x, np.float32)
    if in_channels == 1:
        return x.mean(axis=-1) if x.ndim == 3 else x
    if x.ndim == 2:
        return np.repeat(x[..., None], 3, axis=-1)
    if x.ndim == 3 and x.shape[2] == 1:
        return np.repeat(x, 3, axis=-1)
    return x


def adapt_init_state_dict(state_dict: dict, model) -> tuple[dict, int | None]:
    """Adapts a 1-channel checkpoint to warm-start a 3-channel model when `down.0.conv.0.weight`
    has 1 input channel: copies channel 0 (log-luma) and zeros chroma channels 1..2 so step 0
    matches the 1-channel model on monochrome inputs."""
    key = "down.0.conv.0.weight"
    if getattr(model, "in_channels", 1) == 3 and key in state_dict and state_dict[key].shape[1] == 1:
        import torch

        adapted = dict(state_dict)
        w1 = state_dict[key]
        w3 = torch.zeros((w1.shape[0], 3, w1.shape[2], w1.shape[3]), dtype=w1.dtype, device=w1.device)
        w3[:, 0:1] = w1
        adapted[key] = w3
        return adapted, 1
    return state_dict, None


class Synthetic:
    def __init__(self, dirs: list[Path]):
        self.files = sorted(f for d in dirs for f in Path(d).glob("*.npz"))
        if not self.files:
            raise SystemExit(f"no synthetic samples in {dirs}")

    def sample(self, rng: np.random.Generator, crop: int):
        d = np.load(self.files[int(rng.integers(len(self.files)))])
        x, y = d["damaged"], d["label"]
        h, w = x.shape[:2]
        y0, x0 = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
        return x[y0:y0 + crop, x0:x0 + crop], y[y0:y0 + crop, x0:x0 + crop]


class IrCrops:
    """Crops of training frames' IR labels: around positives, from trusted clean film,
    and hard negatives (strong visible detail with no defect). When `in_channels == 3`,
    reads `visible.npy` (16-bit H×W×C linear scanner samples) whenever present, falling
    back to `intensity.npy`."""

    def __init__(self, cfg: dict, base: Path, in_channels: int = 1):
        split = json.loads((base / cfg["split"]).read_text())
        self.frames = []
        self.in_channels = in_channels
        excluded = set(cfg.get("exclude", []))
        for fid in excluded:
            if split["frames"].get(fid) != "train":
                raise SystemExit(f"{fid} is not a training frame")
        for fid, part in sorted(split["frames"].items()):
            if part != "train" or fid in excluded:
                continue
            lab = base / cfg["labels"] / fid
            meta = json.loads((lab / "meta.json").read_text()) if (lab / "meta.json").exists() else {}
            if not meta.get("usable"):
                continue
            can = base / cfg["canonical"] / fid
            vis = can / "visible.npy"
            use_vis = in_channels == 3 and vis.exists()
            self.frames.append((fid, vis if use_vis else can / "intensity.npy", lab / "labels.npy", use_vis))
        if not self.frames:
            raise SystemExit("no usable IR-labelled training frames")
        self.mix = cfg.get("crops") or {"positive": 0.5, "clean": 0.25, "hard": 0.25}
        self.cache = {}

    @property
    def rgb_frame_count(self) -> int:
        return sum(1 for *_, use_vis in self.frames if use_vis)

    def load(self, i):
        if i not in self.cache:
            fid, xi, yi, use_vis = self.frames[i]
            self.cache[i] = (np.load(xi, mmap_mode="r"), np.load(yi, mmap_mode="r"), use_vis)
        return self.cache[i]

    def sample(self, rng: np.random.Generator, crop: int):
        """A crop and its labels, at least half of them not ignored: frames are tried in a
        random order, each once, until one gives such a crop, so a viable frame is never
        passed over."""
        for index in rng.permutation(len(self.frames)):
            found = self.sample_frame(int(index), rng, crop)
            if found is not None:
                return found
        raise SystemExit(f"no {crop}-pixel crop with enough labelled pixels in any IR training frame")

    def sample_frame(self, index: int, rng: np.random.Generator, crop: int):
        x, y, use_vis = self.load(index)
        h, w = x.shape[:2]
        if min(h, w) < crop:
            return None
        fallback = None
        kind = rng.choice(list(self.mix), p=np.array(list(self.mix.values())) / sum(self.mix.values()))
        for _ in range(50):
            if kind == "positive":
                ys, xs = np.nonzero(np.asarray(y[::4, ::4]) == LABEL_DEFECT)
                if len(ys) == 0:
                    kind = "clean"
                    continue
                k = int(rng.integers(len(ys)))
                cy, cx = ys[k] * 4 + int(rng.integers(-crop // 3, crop // 3)), xs[k] * 4 + int(rng.integers(-crop // 3, crop // 3))
                y0, x0 = int(np.clip(cy - crop // 2, 0, h - crop)), int(np.clip(cx - crop // 2, 0, w - crop))
            else:
                y0, x0 = int(rng.integers(0, h - crop + 1)), int(rng.integers(0, w - crop + 1))
            yc = np.asarray(y[y0:y0 + crop, x0:x0 + crop])
            if (yc != LABEL_IGNORE).mean() < 0.5:
                continue
            xc = np.asarray(x[y0:y0 + crop, x0:x0 + crop], np.float32)
            if use_vis:
                xc = xc / np.float32(65535.0)
            xc = to_channels(xc, self.in_channels)
            if kind == "hard":
                grey = xc.mean(axis=-1) if xc.ndim == 3 else xc
                g = np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean()
                if g < np.float32(0.01) and rng.random() < 0.8:
                    fallback = (xc, yc)  # a valid pair, just not hard: kept together
                    continue
            return xc, yc
        return fallback


def augment(x, y, rng, exposure, *, in_channels: int = 1, channel_exposure=None,
            chroma_dropout: float = 0.0, channel_permute: bool = False):
    x = to_channels(x, in_channels)
    k = int(rng.integers(4))
    x, y = np.rot90(x, k), np.rot90(y, k)
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    if exposure:
        x = np.clip(x * rng.uniform(*exposure), 0, 1)
    if in_channels == 3:
        if channel_permute and rng.random() < 0.5:
            x = x[..., rng.permutation(3)]
        if channel_exposure:
            gains = rng.uniform(channel_exposure[0], channel_exposure[1], size=(1, 1, 3)).astype(np.float32)
            x = np.clip(x * gains, 0, 1)
        if chroma_dropout and rng.random() < chroma_dropout:
            grey = x.mean(axis=-1, keepdims=True)
            x = np.repeat(grey, 3, axis=-1)
    return np.ascontiguousarray(x, np.float32), np.ascontiguousarray(y)


try:  # torch is the `train` extra; the data tools import this module without it
    from torch.utils.data import IterableDataset as _Stream
except ImportError:  # pragma: no cover
    _Stream = object


class Samples(_Stream):
    """An endless stream of augmented (crop, labels) pairs drawn from `sources` with
    probabilities `weights`, for a DataLoader: each worker draws from its own generator,
    seeded by the run's seed and its index, so a run is reproducible for a given number
    of workers."""

    def __init__(self, sources, names, weights, seed, crop, exposure, *,
                 in_channels: int = 1, channel_exposure=None, chroma_dropout: float = 0.0,
                 channel_permute: bool = False):
        self.sources, self.names, self.weights = sources, names, weights
        self.seed, self.crop, self.exposure = seed, crop, exposure
        self.in_channels = in_channels
        self.channel_exposure = channel_exposure
        self.chroma_dropout = chroma_dropout
        self.channel_permute = channel_permute

    def __iter__(self):
        import torch

        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            src = self.sources[self.names[int(rng.choice(len(self.names), p=self.weights))]]
            x, y = augment(
                *src.sample(rng, self.crop), rng, self.exposure,
                in_channels=self.in_channels,
                channel_exposure=self.channel_exposure,
                chroma_dropout=self.chroma_dropout,
                channel_permute=self.channel_permute,
            )
            if self.in_channels == 3:
                x = np.ascontiguousarray(np.transpose(x, (2, 0, 1)))
            yield torch.from_numpy(x), torch.from_numpy(y)


def sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def data_identity(cfg: dict, base: Path) -> dict:
    """Digests of everything a run trains and validates on, so a run names its data, not
    just paths: each synthetic set's config and per-sample log, the source record they
    were made from, the exemplar manifest, and the IR split and labels' metadata."""
    data, val = cfg.get("data", {}), cfg.get("validation", {})
    sets = {}
    for d in list(data.get("synthetic", [])) + list(val.get("synthetic", [])):
        folder = base / d
        config = json.loads((folder / "config.json").read_text()) if (folder / "config.json").exists() else {}
        sets[d] = {"config": sha256_file(folder / "config.json"), "samples": sha256_file(folder / "samples.jsonl"),
                   "count": len(list(folder.glob("*.npz"))), "sources_record": config.get("sources_record"),
                   "exemplar_manifest": config.get("exemplar_manifest"), "verified": verify_samples(folder)}
    ir = data.get("ir") or {}
    return {"synthetic": sets, "ir_split": sha256_file(base / ir["split"]) if ir.get("split") else None}


def verify_samples(folder: Path) -> bool:
    """Checks every sample file of a synthetic set against the digest its samples.jsonl
    recorded when it was written; refuses a set whose files changed. Sets from before
    digests were recorded can't be verified (False)."""
    log = folder / "samples.jsonl"
    if not log.exists():
        return False
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    if not rows or any("npz_sha256" not in r for r in rows):
        return False
    files = sorted(folder.glob("*.npz"))
    if len(files) != len(rows):
        raise SystemExit(f"{folder} holds {len(files)} samples, its log {len(rows)}")
    for r in rows:
        f = folder / f"{r['index']:06d}.npz"
        if sha256_file(f) != r["npz_sha256"]:
            raise SystemExit(f"{f} doesn't match the digest recorded when it was made")
    return True


def code_revision() -> str | None:
    import subprocess
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=Path(__file__).parent.parent.parent,
                               capture_output=True, text=True)
        return rev.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "") if rev.returncode == 0 else None
    except OSError:
        return None


def masked_loss(logits, label):
    import torch
    import torch.nn.functional as F

    valid = (label != LABEL_IGNORE).float()
    target = (label == LABEL_DEFECT).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    inter = (p * target).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + (target * valid).sum() + 1)
    return bce + dice


def evaluate_synthetic(model, dirs: list[Path], device, threshold: float = 0.5) -> dict:
    """Pixel recall/precision/dice on defects, and false positive pixels per megapixel
    on samples without any defect (grain-only and zero-defect)."""
    import torch

    tp = fp = fn = 0
    fp_clean = clean_px = 0
    in_channels = int(getattr(model, "in_channels", 1))
    model.eval()
    with torch.no_grad():
        for f in sorted(fl for d in dirs for fl in Path(d).glob("*.npz")):
            d = np.load(f)
            img = to_channels(d["damaged"], in_channels)
            x_np = img[None, None] if in_channels == 1 else np.ascontiguousarray(np.transpose(img, (2, 0, 1)))[None]
            x = torch.from_numpy(x_np).to(device)
            p = model(x)[0, 0].cpu().numpy() >= threshold
            y = d["label"]
            valid = y != LABEL_IGNORE
            pos = y == LABEL_DEFECT
            tp += int((p & pos).sum())
            fn += int((~p & pos).sum())
            fp += int((p & ~pos & valid).sum())
            if not pos.any():
                fp_clean += int((p & valid).sum())
                clean_px += int(valid.sum())
    model.train()
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {"recall": recall, "precision": precision, "dice": 2 * tp / max(2 * tp + fp + fn, 1),
            "grain_fp_per_mp": fp_clean / max(clean_px, 1) * 1e6, "clean_megapixels": clean_px / 1e6,
            "positive_px": tp + fn, "counts": {"tp": tp, "fp": fp, "fn": fn, "fp_clean": fp_clean, "clean_px": clean_px}}


def evaluate_sets(model, names: list[str], dirs: list[Path], device) -> dict:
    """Pooled metrics over every set, and each set's own under "strata"."""
    pooled = evaluate_synthetic(model, dirs, device)
    pooled["strata"] = {n: evaluate_synthetic(model, [d], device) for n, d in zip(names, dirs)}
    return pooled


def selection_score(metrics: dict, primary: list[str], select: str) -> float:
    """The score a checkpoint is chosen by, from the primary sets only: "macro", the mean
    dice of the primary sets that hold defects (each set counts once, however many defect
    pixels it has, so a crowded stress set can't dominate); or "dice", "recall" or
    "precision" pooled from the primary sets' pixel counts."""
    sets = [metrics["strata"][n] for n in primary]
    if select == "macro":
        with_defects = [m["dice"] for m in sets if m["positive_px"] > 0]
        return float(np.mean(with_defects)) if with_defects else -np.inf
    tp, fp, fn = (sum(m["counts"][k] for m in sets) for k in ("tp", "fp", "fn"))
    return {"dice": 2 * tp / max(2 * tp + fp + fn, 1), "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1)}[select]


def guard_failures(metrics: dict, baseline: dict | None, guard: dict | None) -> list[str]:
    """What keeps a checkpoint from being eligible, against the initial model: the pooled
    bounds (`recall_drop`, `grain_fp_per_mp`, `grain_fp_factor`) and, under "per_set", the
    same per validation set (`recall_drop`, `precision_drop`, `grain_fp_factor`), so a gain
    on one set can't hide a regression on another. Empty when eligible."""
    if baseline is None or not guard:
        return []
    out = []
    if guard.get("recall_drop") is not None and metrics["recall"] < baseline["recall"] - guard["recall_drop"]:
        out.append("pooled recall")
    if guard.get("grain_fp_per_mp") is not None and metrics["grain_fp_per_mp"] > guard["grain_fp_per_mp"]:
        out.append("pooled grain false positives (absolute)")
    if guard.get("grain_fp_factor") is not None and \
            metrics["grain_fp_per_mp"] > baseline["grain_fp_per_mp"] * guard["grain_fp_factor"] + 1.0:
        out.append("pooled grain false positives")
    per = guard.get("per_set") or {}
    for name, m in metrics.get("strata", {}).items():
        b = baseline.get("strata", {}).get(name)
        if b is None:
            continue
        if b["positive_px"] > 0:
            if per.get("recall_drop") is not None and m["recall"] < b["recall"] - per["recall_drop"]:
                out.append(f"{name} recall")
            if per.get("precision_drop") is not None and m["precision"] < b["precision"] - per["precision_drop"]:
                out.append(f"{name} precision")
        if per.get("grain_fp_factor") is not None and b["clean_megapixels"] > 0 and \
                m["grain_fp_per_mp"] > b["grain_fp_per_mp"] * per["grain_fp_factor"] + 1.0:
            out.append(f"{name} grain false positives")
    return out


def train(config_path: Path) -> dict:
    import torch

    from .model import build

    cfg = json.loads(config_path.read_text())
    base = config_path.parent
    out = base / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(cfg.get("model", {})).to(device)
    in_channels = model.in_channels
    init_meta = None
    if cfg.get("init"):
        state = torch.load(base / cfg["init"], map_location=device, weights_only=False)
        sd, adapted_from = adapt_init_state_dict(state["model"], model)
        model.load_state_dict(sd)
        init_meta = {"checkpoint": cfg["init"], "sha256": file_sha(base / cfg["init"]), "metrics": state["meta"].get("best")}
        if adapted_from is not None:
            init_meta["adapted_from_channels"] = adapted_from
    data = cfg["data"]
    mix = data.get("mix", {"synthetic": 1, "ir": 0})
    sources = {}
    if mix.get("synthetic", 0):
        sources["synthetic"] = Synthetic([base / d for d in data["synthetic"]])
    if mix.get("ir", 0):
        ir_cfg = dict(data["ir"])
        if data.get("ir_crops"):
            ir_cfg["crops"] = data["ir_crops"]
        sources["ir"] = IrCrops(ir_cfg, base, in_channels=in_channels)
    names = list(sources)
    weights = np.array([mix[n] for n in names], float)
    weights /= weights.sum()
    val = cfg.get("validation", {})
    val_dirs = [base / d for d in val.get("synthetic", [])]
    val_names = list(val.get("synthetic", []))
    # The sets that choose the checkpoint; the rest (stress sets, say) are only reported.
    primary = list(val.get("primary", val_names))
    if set(primary) - set(val_names):
        raise SystemExit(f"validation.primary names sets not in validation.synthetic: {sorted(set(primary) - set(val_names))}")
    if val.get("select", "dice") not in ("macro", "dice", "recall", "precision"):
        raise SystemExit(f"validation.select must be macro, dice, recall or precision, not {val.get('select')}")
    # A fine-tune is judged against its initial model, so it must say how: a guard, or
    # `"guard": null` to opt out deliberately (recorded in run.json). Never silently none.
    if cfg.get("init") and val_dirs and "guard" not in val:
        raise SystemExit("a run with `init` needs validation.guard (or \"guard\": null to opt out)")
    guard = val.get("guard")
    meta = {
        "data": data_identity(cfg, base),
        "code_revision": code_revision(), "code": code_digest(),
        "schedule": cfg.get("schedule", "cosine"),
        "config": cfg, "config_sha256": file_sha(config_path), "seed": seed, "device": str(device),
        "replay": dict(zip(names, weights.tolist())),
        "in_channels": in_channels,
        "ir_frames": [f[0] for f in sources["ir"].frames] if "ir" in sources else [],
        "ir_rgb_frames": sources["ir"].rgb_frame_count if "ir" in sources else 0,
        "split_sha256": file_sha(base / data["ir"]["split"]) if data.get("ir", {}).get("split") and (base / data["ir"]["split"]).exists() else None,
        "init": init_meta, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selection": val.get("select", "dice"), "patience": val.get("patience", 6),
        "primary": primary, "guard": guard,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    baseline = evaluate_sets(model, val_names, val_dirs, device) if (init_meta and val_dirs) else None
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=1e-4)
    # Cosine decay to `lr_min_ratio` of the rate over the step budget; "constant" keeps it.
    schedule = cfg.get("schedule", "cosine")
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=int(cfg.get("steps", 4000)), eta_min=float(cfg.get("lr", 1e-3)) * float(cfg.get("lr_min_ratio", 0.02)))
        if schedule == "cosine" else None)
    crop, batch = int(cfg.get("crop", 256)), int(cfg.get("batch", 16))
    steps, every = int(cfg.get("steps", 4000)), int(val.get("every", 250))
    aug = cfg.get("augment", {})
    exposure = aug.get("exposure")
    channel_exposure = aug.get("channel_exposure")
    chroma_dropout = float(aug.get("chroma_dropout", 0.0))
    channel_permute = bool(aug.get("channel_permute", False))
    best, best_score, bad, history = None, -np.inf, 0, []
    workers = int(cfg.get("workers", 8))
    meta["workers"] = workers
    stream = torch.utils.data.DataLoader(
        Samples(
            sources, names, weights, seed, crop, exposure,
            in_channels=in_channels,
            channel_exposure=channel_exposure,
            chroma_dropout=chroma_dropout,
            channel_permute=channel_permute,
        ),
        batch_size=batch, num_workers=workers,
        persistent_workers=workers > 0, prefetch_factor=4 if workers else None,
    )
    batches = iter(stream)
    for step in range(1, steps + 1):
        xb, yb = next(batches)
        x = (xb[:, None] if xb.ndim == 3 else xb).to(device)
        y = yb[:, None].to(device)
        loss = masked_loss(model.logits(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if step % every == 0 or step == steps:
            # Each validation set (a stratum: procedural, exemplar, grain-only, per domain) is
            # also reported on its own, so a pooled score can't hide a stratum's regression.
            metrics = evaluate_sets(model, val_names, val_dirs, device) if val_dirs else {"dice": -float(loss)}
            metrics.update({"step": step, "loss": loss.item()})
            failures = guard_failures(metrics, baseline, guard)
            passed = not failures
            metrics["guard_passed"], metrics["guard_failures"] = passed, failures
            if val_dirs:
                metrics["selection_score"] = selection_score(metrics, primary, meta["selection"])
            history.append(metrics)
            # Every validated checkpoint is kept, with its synthetic metrics and guard result, so
            # the final choice can be made on real validation regions among eligible ones
            # (`film-dust-select`), not only by the synthetic score.
            (out / "checkpoints").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "config": cfg, "meta": {**meta, "metrics": metrics, "baseline": baseline}},
                       out / "checkpoints" / f"step_{step:06d}.pt")
            score = metrics.get("selection_score", metrics.get("dice")) if passed else -np.inf
            if score > best_score:
                best_score, bad, best = score, 0, metrics
                torch.save({"model": model.state_dict(), "config": cfg,
                            "meta": {**meta, "best": metrics, "baseline": baseline}}, out / "best.pt")
            else:
                bad += 1
            print(json.dumps(metrics), flush=True)
            # `"patience": null` disables early stopping: every run takes its full step
            # budget, as a controlled comparison between training arms requires.
            if meta["patience"] is not None and bad >= meta["patience"]:
                break
    torch.save({"model": model.state_dict(), "config": cfg, "meta": {**meta, "last": history[-1] if history else None}},
               out / "last.pt")
    summary = {"best": best, "baseline": baseline, "history": history,
               "kept_initial": best is None and baseline is not None}
    if summary["kept_initial"]:
        # No checkpoint met the guard: the synthetic-only model is retained.
        summary["note"] = "fine-tuning never met the synthetic-monochrome guard; keep the initial model"
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(prog="film-dust-train", description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args(argv)
    print(json.dumps(train(a.config)["best"], indent=2))
