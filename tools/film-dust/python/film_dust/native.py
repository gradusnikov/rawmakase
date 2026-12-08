"""The native `film-dust` program, which the offline tools call for everything that
touches a scan's samples or the deployed tiling: canonical inputs, infrared analysis,
grain and model runs. Python never reimplements these for training tensors."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
BIN_ENV = "FILM_DUST_BIN"


def binary() -> Path:
    """The `film-dust` program: $FILM_DUST_BIN, else the workspace's release or debug
    build, else one on PATH."""
    if os.environ.get(BIN_ENV):
        return Path(os.environ[BIN_ENV])
    for profile in ("release", "debug"):
        candidate = REPO / "target" / profile / "film-dust"
        if candidate.is_file():
            return candidate
    found = shutil.which("film-dust")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "the native film-dust program was not found: build it with "
        "`cargo build --release -p film-dust` or set FILM_DUST_BIN"
    )


def run(*args: str | os.PathLike) -> str:
    """Runs the program with `args`, returning its standard output; raises with its
    error output when it fails."""
    command = [str(binary()), *map(str, args)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed: {done.stderr.strip()}")
    return done.stdout


def inspect(paths: list[Path]) -> list[dict]:
    out = run("inspect", *paths)
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def canonical(scan: Path, out: Path, visible: bool = False, camera: bool = False) -> dict:
    """Writes the scan's canonical tensors into `out` and returns its meta.json. With
    `camera`, the input is a camera RAW of a negative, read through the native
    program's experimental `--camera` path (outside the scanner contract)."""
    args = ["canonical", scan, "--out", out]
    if camera:
        args.append("--camera")
    if visible:
        args.append("--visible")
    run(*args)
    return json.loads((out / "meta.json").read_text())


def ir_analysis(scan: Path, out: Path, strict: float, candidate: float, repair: float = 0.7) -> dict:
    run("ir-analysis", scan, "--out", out, "--strict", str(strict), "--candidate", str(candidate),
        "--repair", str(repair))
    return json.loads((out / "meta.json").read_text())


def grain(encoded: np.ndarray, amount: float, size: float, roughness: float, seed: int,
          edge: float | None = None) -> np.ndarray:
    """The renderer's grain added to `encoded` (float32 H×W or H×W×3 in the sRGB-curve encoding)."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.npy", Path(tmp) / "out.npy"
        np.save(src, np.ascontiguousarray(encoded, dtype=np.float32))
        args = ["grain", "--input", src, "--out", dst, "--amount", str(amount), "--size", str(size),
                "--roughness", str(roughness), "--seed", str(int(seed))]
        if edge is not None:
            args += ["--edge", str(edge)]
        run(*args)
        return np.load(dst)


def run_tensor(pack: Path, tensor: np.ndarray, tiled: bool = False, runtime: Path | None = None) -> np.ndarray:
    """The pack's network run natively on `tensor` (float32 H×W or H×W×3), as one tensor or
    through the deployed tiler."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.npy", Path(tmp) / "out.npy"
        np.save(src, np.ascontiguousarray(tensor, dtype=np.float32))
        args = ["run-tensor", "--model", pack, "--input", src, "--out", dst]
        if tiled:
            args.append("--tiled")
        if runtime is not None:
            args += ["--runtime", runtime]
        run(*args)
        return np.load(dst)
