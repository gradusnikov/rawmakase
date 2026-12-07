"""Inventory of a scan collection: every TIFF's header facts, read without touching its
samples (originals stay read-only), the native reader's verdict, and grouping hints.

Grouping is conservative: frames are grouped by acquisition session (scan date and
film) unless a `groups.json` beside the manifest assigns them, and near-identical
frames (rescans) are flagged by a perceptual hash of the reduced preview page so they
can never land in different splits. The manifest records what is known and leaves
unknowns explicit; it does not assume independent scenes or several film stocks."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np
import tifffile

from . import native

SUBFILE_REDUCED = 1
SUBFILE_MASK = 4
LSI_ATTRS = ("HDRScan", "Gamma", "GammaMakernotes", "Negative", "ScanRes", "FilmVendor", "FilmBrand",
             "FilmType", "FilmSource")


def lsi(xmp: bytes) -> dict:
    text = xmp.decode("utf-8", "replace")
    # Only the packet's top-level attributes, before the settings snapshot SilverFast embeds.
    head = text.split("Silverfast:OriginalScanFrame", 1)[0]
    out = {}
    for name in LSI_ATTRS:
        m = re.search(rf'Silverfast:{name}="([^"]*)"', head)
        if m:
            out[name] = m.group(1)
    return out


def header(path: Path) -> dict:
    with tifffile.TiffFile(path) as tif:
        pages = []
        for i, page in enumerate(tif.pages):
            pages.append({
                "index": i,
                "shape": list(page.shape),
                "dtype": str(page.dtype),
                "photometric": int(page.photometric),
                "subfiletype": int(page.subfiletype),
                "compression": int(page.compression),
            })
        first = tif.pages[0]
        tags = first.tags
        software = str(tags["Software"].value) if "Software" in tags else None
        when = str(tags["DateTime"].value) if "DateTime" in tags else None
        xmp = tags["XMP"].value if "XMP" in tags else b""
        orientation = int(tags["Orientation"].value) if "Orientation" in tags else 1
        has_icc = "InterColorProfile" in tags
        facts = lsi(xmp if isinstance(xmp, bytes) else bytes(xmp))
        model = " ".join(str(tags[k].value) for k in ("Make", "Model") if k in tags) or None
        preview = None
        for i, page in enumerate(tif.pages):
            if page.subfiletype & SUBFILE_REDUCED:
                preview = phash(page.asarray())
                break
    ir_pages = [p for p in pages if p["subfiletype"] & SUBFILE_MASK and not p["subfiletype"] & SUBFILE_REDUCED
                and len(p["shape"]) == 2 and p["dtype"] == "uint16"
                and p["shape"] == pages[0]["shape"][:2]]
    return {
        "pages": pages,
        "software": software,
        "scanner": model,
        "datetime": when,
        "orientation": orientation,
        "icc_profile": has_icc,
        "lsi": facts,
        "dpi": int(facts["ScanRes"]) if facts.get("ScanRes", "").isdigit() else None,
        "infrared_pages": [p["index"] for p in ir_pages],
        "preview_hash": preview,
    }


def phash(image: np.ndarray, size: int = 16) -> str:
    """A 256-bit average hash of the reduced page's mean channel, for spotting rescans."""
    grey = image.astype(np.float64)
    if grey.ndim == 3:
        grey = grey.mean(axis=2)
    h, w = grey.shape
    ys = (np.arange(size + 1) * h / size).astype(int)
    xs = (np.arange(size + 1) * w / size).astype(int)
    cells = np.array([[grey[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(size)] for i in range(size)])
    bits = (cells > np.median(cells)).flatten()
    return "".join("1" if b else "0" for b in bits)


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def session_key(entry: dict) -> str:
    """The acquisition group a frame belongs to by default: the scan's day and film."""
    h = entry["header"]
    day = "unknown-date"
    if h.get("datetime"):
        for fmt in ("%d.%m.%Y %H:%M:%S", "%Y:%m:%d %H:%M:%S"):
            try:
                day = dt.datetime.strptime(h["datetime"], fmt).date().isoformat()
                break
            except ValueError:
                continue
    f = h.get("lsi", {})
    film = "-".join(x for x in (f.get("FilmVendor"), f.get("FilmBrand"), f.get("FilmType")) if x) or "unknown-film"
    return f"{day}/{film}"


def quick_digest(path: Path) -> str:
    """SHA-256 of the file's size and first and last MiB: an identity that changes when
    the file does, without reading 150 MB of every scan."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), 2)
            h.update(f.read(1 << 20))
    return h.hexdigest()


def frame_id(root: Path, path: Path) -> str:
    """A frame's identity: its path under the collection's root without the extension,
    so `roll-a/Image 001.tif` and `roll-b/Image 001.tif` stay two frames."""
    return path.relative_to(root).with_suffix("").as_posix()


SCAN_SUFFIXES = (".tif", ".tiff", ".dng")
# Film stocks by kind. Traditional silver B&W is the target domain; chromogenic
# B&W (dye clouds, infrared-transparent) is not evidence for it.
SILVER_BW = ("hp5", "fp4", "delta", "pan f", "kentmere", "tri-x", "t-max", "tmax", "plus-x", "acros", "fomapan",
             "rollei rpx", "ortho", "double-x", "neopan", "apx")
CHROMOGENIC_BW = ("xp2", "bw400cn", "chromogenic")


def film_kind(lsi_facts: dict) -> str:
    name = " ".join(lsi_facts.get(k, "") for k in ("FilmVendor", "FilmBrand", "FilmType")).lower()
    if any(s in name for s in CHROMOGENIC_BW):
        return "chromogenic-bw"
    if any(s in name for s in SILVER_BW):
        return "silver-bw"
    if name.strip():
        return "color"
    return "unknown"


def roll_of(frame_id: str) -> str | None:
    """The folder a frame sits in under the collection's root, taken as its roll: one
    roll (or scanning session) per folder."""
    parts = frame_id.split("/")
    return parts[0] if len(parts) > 1 else None


def inventory(root: Path, duplicate_bits: int = 12, use_native: bool = True,
              include: list[str] | None = None) -> dict:
    """Every scan (TIFF or DNG) under `root`, or under its top-level folders `include`."""
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SCAN_SUFFIXES and p.is_file()
                   and (not include or p.relative_to(root).parts[0] in include))
    ids: dict[str, Path] = {}
    for path in files:
        fid = frame_id(root, path)
        if fid in ids:
            raise SystemExit(f"{ids[fid]} and {path} would both be frame {fid!r}; rename one")
        ids[fid] = path
    entries = []
    verdicts = {}
    if use_native and files:
        verdicts = {Path(v["path"]): v for v in native.inspect(files)}
    for path in files:
        entry = {"path": str(path), "id": frame_id(root, path), "bytes": path.stat().st_size,
                 "digest": quick_digest(path)}
        try:
            entry["header"] = header(path)
        except Exception as e:  # a damaged file is recorded, not fatal
            entry["header"] = None
            entry["error"] = f"{type(e).__name__}: {e}"
            entries.append(entry)
            continue
        if path in verdicts:
            entry["native"] = verdicts[path]
        entry["session"] = session_key(entry)
        entry["roll"] = roll_of(entry["id"])
        entry["film_kind"] = film_kind(entry["header"]["lsi"])
        h = entry["header"]
        film = h["lsi"]
        entry["polarity"] = {"Yes": "negative", "No": "positive"}.get(film.get("Negative"), "unknown")
        entry["linear_declared"] = film.get("HDRScan") == "Yes" and film.get("Gamma") == "1" and not h["icc_profile"]
        entry["usable_infrared"] = bool(entry.get("native", {}).get("infrared"))
        entries.append(entry)
    link_exact_duplicates([e for e in entries if e.get("header")])
    # Rescans: frames whose previews hash within `duplicate_bits` of each other.
    for i, a in enumerate(entries):
        a.setdefault("possible_duplicates", [])
        for b in entries[i + 1:]:
            ha, hb = (a.get("header") or {}).get("preview_hash"), (b.get("header") or {}).get("preview_hash")
            if ha and hb and hamming(ha, hb) <= duplicate_bits:
                a["possible_duplicates"].append(b["id"])
                b.setdefault("possible_duplicates", []).append(a["id"])
    films = sorted({e["header"]["lsi"].get("FilmBrand", "?") for e in entries if e.get("header")})
    return {
        "root": str(root),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "count": len(entries),
        "summary": {
            "films": films,
            "sessions": sorted({e["session"] for e in entries if "session" in e}),
            "negatives": sum(e.get("polarity") == "negative" for e in entries),
            "with_infrared": sum(bool(e.get("usable_infrared")) for e in entries),
            "linear_declared": sum(bool(e.get("linear_declared")) for e in entries),
            "dpis": sorted({e["header"]["dpi"] for e in entries if e.get("header") and e["header"]["dpi"]}),
            "film_kinds": {k: sum(e.get("film_kind") == k for e in entries)
                           for k in sorted({e.get("film_kind") for e in entries if e.get("film_kind")})},
            "rolls": sorted({e["roll"] for e in entries if e.get("roll")}),
        },
        "frames": entries,
    }


def write(manifest: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")


CAMERA_SUFFIXES = (".cr2", ".cr3", ".nef", ".arw", ".raf")


ROLL_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]*")


def check_roll(name: str) -> str:
    """`name` if it is a relative roll name of plain segments (`E-Hasselblad/2025-06-27`):
    no empty, `.` or `..` segment, no leading or trailing slash, so two names never
    resolve to one output folder."""
    parts = name.split("/")
    if not name or any(not ROLL_SEGMENT.fullmatch(p) or p in (".", "..") or p.endswith(".") for p in parts):
        raise SystemExit(f"{name!r} is not a roll name: use plain folder-like segments separated by single slashes")
    return name


def link_exact_duplicates(frames: list[dict]) -> None:
    """Marks frames whose files have the same digest as possible duplicates of each
    other, so a split keeps byte-identical copies in one group."""
    by_digest: dict[str, list[dict]] = {}
    for f in frames:
        if f.get("digest"):
            by_digest.setdefault(f["digest"], []).append(f)
    for same in by_digest.values():
        for f in same:
            dups = f.setdefault("possible_duplicates", [])
            for g in same:
                if g is not f and g["id"] not in dups:
                    dups.append(g["id"])


def camera_inventory(folders: dict[str, Path], kind: str = "camera-bw") -> list[dict]:
    """Negatives digitized with a camera, one roll per folder: `folders` maps a roll name
    (unique, e.g. `E-Hasselblad/2025-06-27`) to its folder. Their RAWs aren't scanner
    samples, so they are read only through the native program's experimental
    `--camera` path; nothing here opens them. Frame ids are `<roll>/<file stem>`."""
    entries = []
    for roll, folder in sorted(folders.items()):
        check_roll(roll)
        raws = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in CAMERA_SUFFIXES and p.is_file())
        stems = [r.stem for r in raws]
        if len(stems) != len(set(stems)):
            raise SystemExit(f"{folder} has two RAWs with one name in different subfolders")
        for raw in raws:
            entries.append({
                "path": str(raw), "id": f"{roll}/{raw.stem}", "bytes": raw.stat().st_size,
                "digest": quick_digest(raw), "header": {"lsi": {}, "camera_scan": True},
                "native": {"ok": True, "camera": True}, "roll": roll, "film_kind": kind,
                "session": roll, "polarity": "negative", "linear_declared": False,
                "usable_infrared": False, "possible_duplicates": [],
            })
    return entries


def merge(manifest: dict, frames: list[dict]) -> dict:
    """`manifest` with `frames` added; an id already present is an error."""
    # Ids are compared as the folders they become, case-folded: two that resolve to one
    # output folder would share its tensors.
    key = lambda fid: str(PurePosixPath(fid)).casefold()
    ids = {key(f["id"]) for f in manifest["frames"]}
    seen_new: set[str] = set()
    for f in frames:
        k = key(f["id"])
        if k in ids or k in seen_new:
            raise SystemExit(f"frame {f['id']!r} is already in the inventory (or twice in this import)")
        seen_new.add(k)
    out = dict(manifest)
    out["frames"] = sorted(manifest["frames"] + frames, key=lambda f: f["id"])
    link_exact_duplicates(out["frames"])
    out["count"] = len(out["frames"])
    out["summary"] = dict(manifest.get("summary", {}))
    out["summary"]["film_kinds"] = {k: sum((f.get("film_kind") or "unknown") == k for f in out["frames"])
                                    for k in sorted({f.get("film_kind") or "unknown" for f in out["frames"]})}
    out["summary"]["rolls"] = sorted({f["roll"] for f in out["frames"] if f.get("roll")})
    return out
