"""The frozen operating point of a model: its pack (pinned by digest), the confidence threshold, and
a component filter applied before repair. A detection (an 8-connected component of confidence >=
threshold) is kept only when its darkest pixel lies at least `min_contrast` local grain deviations
below its surroundings (dust is dark in transmission): faint grain clumps the model fires on are
dropped, real specks kept. Chosen on the validation regions (component recall against false
detections per megapixel), then frozen in a JSON file before the locked test is scored.

The filter lives here, in the offline tools; the app's repair path doesn't apply it yet (step 6)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), bool)
BACKGROUND = 15        # median window for the local background
GRAIN_SMOOTH = 3       # the residual's high-pass: image minus its Gaussian of this sigma
GRAIN_WINDOW = 8       # sigma of the window the grain deviation is averaged over
MARGIN = 24            # context to read around a crop, so the filter sees what it sees on a frame


@dataclass(frozen=True)
class OperatingPoint:
    pack: str
    pack_sha256: str
    threshold: float = 0.5
    min_contrast: float | None = None
    note: str = ""


def pack_digest(pack: Path) -> str:
    """The digest of a model pack: its manifest and model files, in name order."""
    h = hashlib.sha256()
    for p in sorted(Path(pack).iterdir()):
        if p.is_file():
            h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def contrast(intensity: np.ndarray) -> np.ndarray:
    """How far each pixel lies below its local background, in units of the local grain's
    deviation."""
    x = np.asarray(intensity, np.float64)
    background = ndimage.median_filter(x, size=BACKGROUND)
    residual = x - ndimage.gaussian_filter(x, GRAIN_SMOOTH)
    grain = np.sqrt(ndimage.gaussian_filter(residual ** 2, GRAIN_WINDOW)) + 1e-9
    return (background - x) / grain


def detections(confidence: np.ndarray, intensity: np.ndarray, op: OperatingPoint) -> np.ndarray:
    """The detections an operating point keeps, as a boolean mask."""
    det = np.asarray(confidence) >= op.threshold
    if op.min_contrast is None:
        return det
    lab, n = ndimage.label(det, EIGHT)
    if n == 0:
        return det
    idx = np.arange(1, n + 1)
    keep = ndimage.maximum(contrast(intensity), lab, idx) >= op.min_contrast
    return np.isin(lab, idx[keep])


PROVENANCE = "provenance.json"


def record_prediction(confidence_path: Path, pack: Path, prepared: Path) -> dict:
    """Binds a saved confidence map to what made it: the pack's digest, the frame's prepared
    source stamp, and the confidence file's own digest."""
    doc = {"pack": str(Path(pack).resolve()), "pack_sha256": pack_digest(pack),
           "prepared_sha256": hashlib.sha256(Path(prepared).read_bytes()).hexdigest() if Path(prepared).exists() else None,
           "confidence_sha256": hashlib.sha256(Path(confidence_path).read_bytes()).hexdigest()}
    (Path(confidence_path).parent / PROVENANCE).write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def verify_prediction(pred_dir: Path, op: "OperatingPoint", prepared: Path) -> None:
    """Refuses a confidence map not recorded as made by the operating point's pack from the
    frame's current prepared source, or changed since."""
    d = Path(pred_dir)
    rec = d / PROVENANCE
    conf = next((p for p in (d / "confidence.tif", d / "confidence.npy") if p.exists()), None)
    if conf is None or not rec.exists():
        raise SystemExit(f"{d}: no confidence with its provenance")
    doc = json.loads(rec.read_text())
    if doc.get("pack_sha256") != op.pack_sha256:
        raise SystemExit(f"{d}: made by another pack than the operating point's")
    if doc.get("confidence_sha256") != hashlib.sha256(conf.read_bytes()).hexdigest():
        raise SystemExit(f"{d}: the confidence changed since it was recorded")
    stamp = hashlib.sha256(Path(prepared).read_bytes()).hexdigest() if Path(prepared).exists() else None
    if doc.get("prepared_sha256") != stamp:
        raise SystemExit(f"{d}: made from another preparation of the frame")


def load(path: Path, verify: bool = True) -> OperatingPoint:
    """A frozen operating point, its pack checked against the recorded digest."""
    op = OperatingPoint(**json.loads(Path(path).read_text()))
    if verify and pack_digest(Path(op.pack)) != op.pack_sha256:
        raise SystemExit(f"{op.pack} isn't the pack {path} was frozen with")
    return op


def freeze(path: Path, pack: Path, threshold: float, min_contrast: float | None, note: str) -> OperatingPoint:
    if path.exists():
        raise SystemExit(f"{path} exists: an operating point is frozen once")
    op = OperatingPoint(str(Path(pack).resolve()), pack_digest(pack), threshold, min_contrast, note)
    path.write_text(json.dumps(asdict(op), indent=1) + "\n")
    return op
