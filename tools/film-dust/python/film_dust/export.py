"""`film-dust-export`: a checkpoint (or, for the feasibility proof, an untrained
network) to a model pack the native program runs: FP32 ONNX with explicit tensor
names, `dust-model.json` pinning its size and SHA-256, and parity fixtures checked
against the native runtime before the pack is accepted.

Parity compares PyTorch with the native program on identical canonical tensors: one
tile, and whole frames (an odd size and one smaller than a tile) through the native
tiler against this package's mirror of it. Tolerances are declared here, before any
run: an export that misses them, or uses an operator outside the allowed set, is
refused; there is no Python fallback."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import native, tiling

OPSET = 17
INPUT = "intensity"
INPUT_RGB = "rgb"
OUTPUT = "confidence"
FORMAT = "rawmakase-film-dust-pack"
PREPROCESSING = "scanner-intensity-transmission"
PREPROCESSING_VERSION = 1
PREPROCESSING_RGB = "scanner-rgb-transmission"
PREPROCESSING_RGB_VERSION = 1
# Standard operators the exported graph may use.
ALLOWED_OPS = {
    "Conv", "Relu", "MaxPool", "Resize", "Concat", "Log", "Sigmoid", "Clip", "Max", "Mul",
    "Constant", "BatchNormalization", "Identity", "Shape", "Gather", "Cast", "Slice", "Div",
    "Unsqueeze", "Floor", "Add", "Sub",
}
# Predeclared parity tolerances: largest absolute difference in confidence, and the
# share of pixels whose thresholded answer may differ, counted only outside a band
# of +-BAND around the threshold.
MAX_ABS = 1e-4
THRESHOLD = 0.5
BAND = 1e-3
MAX_FLIPS = 0.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(checkpoint: Path | None, config: dict, seed: int):
    import torch

    from .model import build

    torch.manual_seed(seed)
    if checkpoint is None:
        model = build(config)
        training = {"untrained": True, "seed": seed, "note": "feasibility proof only: no detection quality"}
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = state.get("config", {}).get("model", config)
        model = build(config)
        model.load_state_dict(state["model"])
        training = state.get("meta", {})
        training["checkpoint_sha256"] = sha256(checkpoint)
    model.eval()
    return model, config, training


def export_onnx(model, path: Path, tile: int) -> None:
    import torch

    channels = int(getattr(model, "in_channels", 1))
    input_name = INPUT_RGB if channels == 3 else INPUT
    example = torch.rand(1, channels, tile, tile)
    kwargs = dict(
        input_names=[input_name], output_names=[OUTPUT], opset_version=OPSET,
        dynamic_axes={input_name: {0: "n", 2: "h", 3: "w"}, OUTPUT: {0: "n", 2: "h", 3: "w"}},
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (example,), str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, (example,), str(path), **kwargs)
    import onnx

    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    used = {node.op_type for node in graph.graph.node}
    if not used <= ALLOWED_OPS:
        raise SystemExit(f"the export uses operators outside the allowed set: {sorted(used - ALLOWED_OPS)}")
    opsets = {o.domain or "ai.onnx": o.version for o in graph.opset_import}
    if opsets.get("ai.onnx") != OPSET or len(opsets) != 1:
        raise SystemExit(f"the export's opsets are {opsets}, expected ai.onnx {OPSET} alone")


def torch_tile(model):
    import torch

    def run(tile: np.ndarray) -> np.ndarray:
        x = tile[None, None] if tile.ndim == 2 else np.transpose(tile, (2, 0, 1))[None]
        with torch.no_grad():
            return model(torch.from_numpy(x.astype(np.float32))).numpy()[0, 0]
    return run


def fixtures(rng: np.random.Generator, tile: int, real: np.ndarray | None, channels: int = 1) -> dict[str, np.ndarray]:
    """Canonical tensors in the contract's range: film-like transmission with grain and
    dark specks, and, when given, a crop of a real canonical scan."""
    def film_mono(h, w):
        base = 0.05 + 0.6 * rng.random() * np.ones((h, w), np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        base += 0.2 * np.sin(xx / 37.0) * np.cos(yy / 23.0)
        base += rng.normal(0, 0.01, (h, w))
        for _ in range(max(1, h * w // 20000)):
            cy, cx, r = rng.integers(0, h), rng.integers(0, w), rng.integers(1, 6)
            base[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] *= 0.2
        return np.clip(base, 0, 1).astype(np.float32)

    def film_rgb(h, w):
        # Simulated orange-masked colour negative transmission with achromatic specks.
        yy, xx = np.mgrid[0:h, 0:w]
        mask = np.array([0.82, 0.48, 0.26], np.float32)
        out = np.empty((h, w, 3), np.float32)
        for c in range(3):
            plane = (0.08 + 0.55 * rng.random()) * mask[c] * np.ones((h, w), np.float32)
            plane += 0.15 * mask[c] * np.sin(xx / (31.0 + 7 * c)) * np.cos(yy / (19.0 + 5 * c))
            plane += rng.normal(0, 0.008 * mask[c], (h, w))
            out[..., c] = plane
        for _ in range(max(1, h * w // 20000)):
            cy, cx, r = rng.integers(0, h), rng.integers(0, w), rng.integers(1, 6)
            out[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] *= 0.2
        return np.clip(out, 0, 1).astype(np.float32)

    film = film_rgb if channels == 3 else film_mono
    out = {"tile": film(tile, tile), "odd_frame": film(533, 777), "small_frame": film(37, 100)}
    if channels == 3:
        mono = film_mono(100, 137)
        out["mono_frame"] = np.repeat(mono[..., None], 3, axis=-1)
    if real is not None:
        arr = real.astype(np.float32) / 65535.0 if real.dtype == np.uint16 else real.astype(np.float32)
        if channels == 3 and arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif channels == 3 and arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif channels == 1 and arr.ndim == 3:
            arr = arr.mean(axis=-1)
        h, w = arr.shape[:2]
        ch, cw = min(h, 901), min(w, 1203)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        out["real_crop"] = np.ascontiguousarray(arr[y0:y0 + ch, x0:x0 + cw], dtype=np.float32)
    return out


def compare(reference: np.ndarray, native_out: np.ndarray) -> dict:
    diff = np.abs(reference.astype(np.float64) - native_out.astype(np.float64))
    near = np.abs(reference - THRESHOLD) <= BAND
    flips = ((reference >= THRESHOLD) != (native_out >= THRESHOLD)) & ~near
    result = {
        "shape": list(reference.shape),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "threshold_flips": int(flips.sum()),
        "flip_share": float(flips.mean()),
    }
    result["passed"] = bool(result["max_abs"] <= MAX_ABS and result["flip_share"] <= MAX_FLIPS)
    return result


def export(checkpoint: Path | None, out: Path, config: dict, *, tile: int, overlap: int, seed: int,
           model_id: str, version: str, runtime: Path | None, real: Path | None, force: bool) -> dict:
    model, model_config, training = load_model(checkpoint, config, seed)
    depth = int(model_config.get("depth", 4))
    if tile % (2 ** depth) or tile % 16:
        raise SystemExit(f"tile {tile} must be a multiple of 16 and of 2^depth")
    if out.exists():
        if not force:
            raise SystemExit(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    onnx_path = out / "model.onnx"
    export_onnx(model, onnx_path, tile)
    channels = int(model_config.get("in_channels", 1))
    input_name = INPUT_RGB if channels == 3 else INPUT
    prep_name = PREPROCESSING_RGB if channels == 3 else PREPROCESSING
    prep_ver = PREPROCESSING_RGB_VERSION if channels == 3 else PREPROCESSING_VERSION
    manifest = {
        "format": FORMAT,
        "format_version": 1,
        "id": model_id,
        "version": version,
        "model": {"file": onnx_path.name, "size_bytes": onnx_path.stat().st_size, "sha256": sha256(onnx_path)},
        "input": {"name": input_name, "channels": channels},
        "output": {"name": OUTPUT, "channels": 1},
        "preprocessing": {"name": prep_name, "version": prep_ver},
        "tiling": {"tile": tile, "overlap": overlap},
        "opset": OPSET,
        "training": {**training, "model_config": model_config},
    }
    (out / "dust-model.json").write_text(json.dumps(manifest, indent=2) + "\n")

    rng = np.random.default_rng(seed)
    real_tensor = np.load(real) if real is not None else None
    tensors = fixtures(rng, tile, real_tensor, channels=channels)
    run = torch_tile(model)
    parity_dir = out / "parity"
    parity_dir.mkdir()
    report = {"tolerances": {"max_abs": MAX_ABS, "threshold": THRESHOLD, "band": BAND, "max_flips": MAX_FLIPS},
              "cases": {}}
    for name, tensor in tensors.items():
        np.save(parity_dir / f"{name}.input.npy", tensor)
        if name == "tile":
            reference = run(tensor)
            native_out = native.run_tensor(out, tensor, tiled=False, runtime=runtime)
        else:
            reference = tiling.run_frame(run, tensor, tile, overlap)
            native_out = native.run_tensor(out, tensor, tiled=True, runtime=runtime)
        np.save(parity_dir / f"{name}.torch.npy", reference)
        np.save(parity_dir / f"{name}.native.npy", native_out)
        report["cases"][name] = compare(reference, native_out)
    report["passed"] = all(c["passed"] for c in report["cases"].values())
    (out / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(f"native parity failed; see {out / 'parity.json'}")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="film-dust-export", description=__doc__.splitlines()[0])
    p.add_argument("checkpoint", nargs="?", type=Path, help="a training checkpoint (.pt)")
    p.add_argument("--untrained", action="store_true", help="export a randomly initialised network (feasibility proof)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--channels", type=int, choices=(1, 3), default=1, help="input channels (1 intensity, 3 RGB)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--id", default="film-dust-unet")
    p.add_argument("--version", default="0.0.0")
    p.add_argument("--runtime", type=Path, help="ONNX Runtime library for the native parity run")
    p.add_argument("--real", type=Path, help="a canonical intensity.npy or visible.npy to take a parity crop from")
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if (a.checkpoint is None) != a.untrained:
        p.error("give a checkpoint or --untrained, not both")
    report = export(a.checkpoint, a.out, {"base": a.base, "depth": a.depth, "in_channels": a.channels},
                    tile=a.tile, overlap=a.overlap, seed=a.seed, model_id=a.id, version=a.version,
                    runtime=a.runtime, real=a.real, force=a.force)
    print(json.dumps(report, indent=2))
