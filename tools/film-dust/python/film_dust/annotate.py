"""A local annotation tool for the fixed validation and test regions (`crops`): a page on
127.0.0.1 showing each region framed in a wide native-resolution context and the whole
frame, so dust can be told from scene content, with tools to paint its 0/1/2 label fast.

Nothing here reads a prediction: the page is never pre-filled by a model, so annotations
stay independent of every detector they will judge. The one helper that proposes pixels,
click-to-grow, works from the image alone (dark marks against a local background) and only
where the annotator clicked.

The queue is fixed by the split and the region ids alone: rolls (split groups) take turns,
frames within a roll in a seeded order, so the first `starter` regions are a roll-balanced
sample that can be scored early (`film-dust-evaluate --partial`).

Labels are written atomically; saving with review goes through `crops.mark_reviewed`, so
each review stays bound to the label's digest, the region and the frame's prepared source.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image
from scipy import ndimage

from . import crops

CONTEXT = 1536        # the native-resolution context window's least side
OVERVIEW = 1400       # the whole frame's longest side in the overview
GROW_BACKGROUND = 41  # the local background: a grey closing this wide removes dark marks narrower than it
GROW_MAX_PIXELS = 40000


def group_of(split: dict) -> dict[str, str]:
    """Each frame's split group (a roll)."""
    return {f: g for g, v in split["groups"].items() for f in v["frames"]}


def queue(split: dict, regions: list[dict], seed: int = 0) -> list[dict]:
    """The regions in annotation order: rolls take turns (in their id order), each roll's
    frames in a seeded order, both regions of a frame together. Depends only on the split,
    the region ids and the seed."""
    groups = group_of(split)
    frames: dict[str, list[str]] = {}
    for r in regions:
        g = groups.get(r["frame"], "?")
        if r["frame"] not in frames.setdefault(g, []):
            frames[g].append(r["frame"])
    for g in frames:
        frames[g].sort(key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
    order = []
    rounds = max((len(v) for v in frames.values()), default=0)
    for i in range(rounds):
        for g in sorted(frames):
            if i < len(frames[g]):
                order.append(frames[g][i])
    by_frame: dict[str, list[dict]] = {}
    for r in regions:
        by_frame.setdefault(r["frame"], []).append(r)
    rank = {s: k for k, s in enumerate(crops.STRATA)}
    return [{**r, "group": groups.get(r["frame"], "?")}
            for f in order for r in sorted(by_frame[f], key=lambda r: rank.get(r["stratum"], 9))]


def context_box(region: dict, shape: tuple[int, int], least: int = CONTEXT) -> tuple[int, int, int, int]:
    """A window of at least `least` pixels a side (or the whole frame where smaller),
    centred on the region where the frame allows: (x0, y0, x1, y1)."""
    h, w = shape
    size = max(least, 3 * region["size"])
    cx, cy = region["x"] + region["size"] // 2, region["y"] + region["size"] // 2
    x0 = int(np.clip(cx - size // 2, 0, max(w - size, 0)))
    y0 = int(np.clip(cy - size // 2, 0, max(h - size, 0)))
    return x0, y0, min(x0 + size, w), min(y0 + size, h)


def grow(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int], tolerance: float,
         background: int = GROW_BACKGROUND, limit: int = GROW_MAX_PIXELS) -> np.ndarray:
    """The dark mark under `seed_xy` (in `image` coordinates), inside `box` (x0, y0, x1, y1):
    the connected pixels whose attenuation against a local background (a grey closing
    `background` wide, which fills dark marks narrower than that) is at least `tolerance`.
    Seeds onto the most attenuated pixel within 3 px of the click. Empty when nothing there
    reaches the tolerance, or when the mark would exceed `limit` pixels (a flood)."""
    return grow_from(attenuation(image, background), box, seed_xy, tolerance, limit)


def attenuation(image: np.ndarray, background: int = GROW_BACKGROUND) -> np.ndarray:
    """1 - image / local background, lightly smoothed: how much light a mark takes away."""
    smooth = ndimage.gaussian_filter(np.asarray(image, np.float64), 1.0)
    bg = ndimage.grey_closing(smooth, size=(background, background))
    return np.clip(1 - smooth / np.maximum(bg, 1e-9), 0, 1)


def save_label(path: Path, label: np.ndarray, size: int) -> None:
    """Writes a 0/1/2 label atomically, refusing anything else."""
    if label.shape != (size, size) or label.dtype != np.uint8:
        raise ValueError(f"label must be {size} × {size} uint8")
    bad = set(np.unique(label).tolist()) - {crops.ANNOTATION_CLEAN, crops.ANNOTATION_DEFECT, crops.ANNOTATION_IGNORE}
    if bad:
        raise ValueError(f"label holds values {sorted(bad)}; only 0, 1 and 2 are allowed")
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as f:
        Image.fromarray(label).save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Session:
    """The annotation state behind the page: regions in queue order and the frames' data."""

    def __init__(self, work: Path, partition: str, reviewer: str, starter: int):
        self.work, self.partition, self.reviewer, self.starter = work, partition, reviewer, starter
        self.regions_dir = work / "regions" / partition
        doc = json.loads((self.regions_dir / "regions.json").read_text())
        split = json.loads((work / "split.json").read_text())
        kinds = {f: v.get("kind") for v in split["groups"].values() for f in v["frames"]}
        self.items = [{**r, "kind": kinds.get(r["frame"])} for r in queue(split, doc["regions"], doc.get("seed", 0))]
        self.lock = threading.Lock()
        # Required on every change: a page of another origin can't learn it, so it can't
        # write labels (a simple cross-origin POST needs no permission to be sent).
        self.token = secrets.token_urlsafe(24)
        self.port = 0

    def identity(self, r: dict) -> str:
        """What the page shows of a region: its definition and its frame's prepared source
        stamp. A save must name the identity it was made on, so a label is never certified
        against a region or source that changed after the annotator saw it."""
        stamp = self.work / "canonical" / r["frame"] / "prepared.json"
        source = stamp.read_bytes() if stamp.exists() else b""
        region = json.dumps({k: r[k] for k in ("id", "frame", "x", "y", "size", "stratum")}, sort_keys=True)
        return hashlib.sha256(region.encode() + b"\0" + source).hexdigest()

    def stamp(self, frame_id: str) -> str:
        p = self.work / "canonical" / frame_id / "prepared.json"
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""

    def status(self) -> list[dict]:
        state = crops.review_status(self.regions_dir, self.items)
        return [{"index": i, "id": r["id"], "frame": r["frame"], "group": r["group"], "kind": r["kind"],
                 "stratum": r["stratum"], "status": state[r["id"]], "starter": i < self.starter}
                for i, r in enumerate(self.items)]

    def item(self, index: int) -> dict:
        if not 0 <= index < len(self.items):
            raise KeyError(index)
        return self.items[index]

    def label_path(self, r: dict) -> Path:
        return self.regions_dir / "annotations" / f"{r['id']}.label.png"

    def meta(self, index: int) -> dict:
        r = self.item(index)
        image = frame(self.work, r["frame"], self.stamp(r["frame"]))
        h, w = image.shape
        cx0, cy0, cx1, cy1 = context_box(r, (h, w))
        scale = overview_scale((h, w))
        return {"index": index, "id": r["id"], "frame": r["frame"], "group": r["group"], "kind": r["kind"],
                "partition": self.partition,
                "stratum": r["stratum"], "size": r["size"], "region": [r["x"], r["y"]],
                "frame_size": [w, h], "context": [cx0, cy0, cx1, cy1], "overview_scale": scale,
                "white": white_point(self.work, r["frame"], self.stamp(r["frame"])), "count": len(self.items),
                "starter": self.starter, "status": crops.review_status(self.regions_dir, [r])[r["id"]],
                "identity": self.identity(r), "label_sha256": self.label_digest(r)}

    def label_digest(self, r: dict) -> str:
        """The label file's digest as it is on disk now ("" when there is none)."""
        p = self.label_path(r)
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""

    def context(self, index: int) -> bytes:
        r = self.item(index)
        image = frame(self.work, r["frame"], self.stamp(r["frame"]))
        x0, y0, x1, y1 = context_box(r, image.shape)
        return np.ascontiguousarray(image[y0:y1, x0:x1], np.float32).tobytes()

    def overview(self, index: int) -> bytes:
        f = self.item(index)["frame"]
        return overview(self.work, f, self.stamp(f)).tobytes()

    def label(self, index: int) -> bytes:
        r = self.item(index)
        return np.ascontiguousarray(crops.check_label(self.label_path(r), r["size"]), np.uint8).tobytes()

    def save(self, index: int, body: bytes, reviewed: bool, identity: str, client: str = "",
             label_sha256: str | None = None) -> dict:
        r = self.item(index)
        label = np.frombuffer(body, np.uint8)
        if label.size != r["size"] ** 2:
            raise ValueError(f"expected {r['size'] ** 2} label bytes, got {label.size}")
        with self.lock:
            # Against the manifest on disk too: `mark_reviewed` binds the review to that, so
            # it must be the very region the page showed.
            doc = json.loads((self.regions_dir / "regions.json").read_text())
            current = next((c for c in doc["regions"] if c["id"] == r["id"]), None)
            if identity != self.identity(r) or current is None or self.identity(current) != identity:
                raise Stale(f"{r['id']} or its frame's source changed since the page loaded it: restart the tool "
                            f"and reload the region")
            # The label itself must still be the one the page loaded (or last saved): a page
            # left open must never overwrite a label written since by anyone else.
            if label_sha256 is None or label_sha256 != self.label_digest(r):
                raise Stale(f"{r['id']}'s label changed on disk since this page loaded it: reload the region "
                            f"(your unsaved edits on it are not kept)")
            save_label(self.label_path(r), label.reshape(r["size"], r["size"]).copy(), r["size"])
            if reviewed:
                crops.mark_reviewed(self.regions_dir, [r["id"]], self.reviewer)
            # Every save is logged, so a label's history can be traced.
            import datetime as dt
            counts = np.bincount(label, minlength=3)
            with open(self.regions_dir / "annotations" / "annotate.log", "a") as log:
                log.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "region": r["id"],
                                      "reviewer": self.reviewer, "reviewed": reviewed, "client": client,
                                      "defect_px": int(counts[1]), "ignore_px": int(counts[2])}) + "\n")
            return {"status": crops.review_status(self.regions_dir, [r])[r["id"]], "label_sha256": self.label_digest(r)}

    def grow(self, index: int, x: int, y: int, tolerance: float) -> bytes:
        """Click-to-grow at region coordinates (x, y): a mask of the region's size."""
        r = self.item(index)
        stamp = self.stamp(r["frame"])
        image = frame(self.work, r["frame"], stamp)
        cx0, cy0, cx1, cy1 = context_box(r, image.shape)
        ctx = context_attenuation(self.work, r["frame"], (cx0, cy0, cx1, cy1), stamp)
        box = (r["x"] - cx0, r["y"] - cy0, r["x"] - cx0 + r["size"], r["y"] - cy0 + r["size"])
        mask = grow_from(ctx, box, (x + r["x"] - cx0, y + r["y"] - cy0), tolerance)
        return mask.astype(np.uint8).tobytes()


def grow_from(a: np.ndarray, box, seed_xy, tolerance: float, limit: int = GROW_MAX_PIXELS) -> np.ndarray:
    """`grow` on a precomputed attenuation map."""
    x0, y0, x1, y1 = box
    sub = a[y0:y1, x0:x1]
    sx, sy = seed_xy[0] - x0, seed_xy[1] - y0
    out = np.zeros(sub.shape, bool)
    if not (0 <= sx < sub.shape[1] and 0 <= sy < sub.shape[0]):
        return out
    ys, xs = slice(max(sy - 3, 0), sy + 4), slice(max(sx - 3, 0), sx + 4)
    k = np.unravel_index(np.argmax(sub[ys, xs]), sub[ys, xs].shape)
    py, px = ys.start + k[0], xs.start + k[1]
    if sub[py, px] < tolerance:
        return out
    lab, _ = ndimage.label(sub >= tolerance)
    out = lab == lab[py, px]
    return out if out.sum() <= limit else np.zeros(sub.shape, bool)


class Stale(Exception):
    """A save made on a region or source that has changed since."""


# The caches below are keyed by the frame's prepared-source stamp too, so a refreshed
# frame is read anew.
@lru_cache(maxsize=4)
def frame(work: Path, frame_id: str, stamp: str = "") -> np.ndarray:
    return np.load(work / "canonical" / frame_id / "intensity.npy", mmap_mode="r")


@lru_cache(maxsize=16)
def white_point(work: Path, frame_id: str, stamp: str = "") -> float:
    """The frame's 99.5th percentile: the clear film base, white in the positive view."""
    return float(np.percentile(np.asarray(frame(work, frame_id, stamp)[::7, ::7]), 99.5))


def overview_scale(shape: tuple[int, int]) -> int:
    return max(1, int(np.ceil(max(shape) / OVERVIEW)))


@lru_cache(maxsize=8)
def overview(work: Path, frame_id: str, stamp: str = "") -> np.ndarray:
    """The whole frame, block-averaged by `overview_scale`."""
    image = frame(work, frame_id, stamp)
    s = overview_scale(image.shape)
    h, w = (image.shape[0] // s) * s, (image.shape[1] // s) * s
    return np.ascontiguousarray(np.asarray(image[:h, :w], np.float32).reshape(h // s, s, w // s, s).mean((1, 3)),
                                np.float32)


@lru_cache(maxsize=8)
def context_attenuation(work: Path, frame_id: str, box: tuple[int, int, int, int], stamp: str = "") -> np.ndarray:
    x0, y0, x1, y1 = box
    return attenuation(np.asarray(frame(work, frame_id, stamp)[y0:y1, x0:x1]))


def handler(session: Session):
    page = Path(__file__).with_name("annotate.html")

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # a request that stalls can't hold a thread forever

        def log_message(self, *args):
            pass

        def local(self) -> bool:
            """Whether the request names this server as 127.0.0.1 or localhost (a page
            reaching it through another host name, as DNS rebinding does, is refused)."""
            hosts = {f"127.0.0.1:{session.port}", f"localhost:{session.port}"}
            if self.headers.get("Host") not in hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin in {f"http://{h}" for h in hosts}

        def send(self, code: int, body: bytes, kind: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def fail(self, e: Exception):
            self.send(400, json.dumps({"error": str(e)}).encode())

        def route(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            return parts, {k: v[0] for k, v in parse_qs(u.query).items()}

        def do_GET(self):
            parts, q = self.route()
            if not self.local():
                return self.send(403, b'{"error": "not this server"}')
            try:
                if not parts:
                    html = page.read_bytes().replace(b"{{TOKEN}}", session.token.encode())
                    return self.send(200, html, "text/html; charset=utf-8")
                if parts == ["api", "queue"]:
                    return self.send(200, json.dumps(session.status()).encode())
                if len(parts) == 4 and parts[:2] == ["api", "region"]:
                    i = int(parts[2])
                    if parts[3] == "meta":
                        return self.send(200, json.dumps(session.meta(i)).encode())
                    if parts[3] == "context":
                        return self.send(200, session.context(i), "application/octet-stream")
                    if parts[3] == "overview":
                        return self.send(200, session.overview(i), "application/octet-stream")
                    if parts[3] == "label":
                        return self.send(200, session.label(i), "application/octet-stream")
                    if parts[3] == "grow":
                        mask = session.grow(i, int(q["x"]), int(q["y"]), float(q["tolerance"]))
                        return self.send(200, mask, "application/octet-stream")
                self.send(404, b'{"error": "not found"}')
            except (KeyError, ValueError, SystemExit) as e:
                self.fail(e)

        def do_POST(self):
            parts, q = self.route()
            if not self.local() or not secrets.compare_digest(self.headers.get("X-Annotate-Token", ""), session.token):
                return self.send(403, b'{"error": "not allowed"}')
            try:
                if len(parts) == 4 and parts[:2] == ["api", "region"] and parts[3] == "label":
                    # The region and the exact body size are checked before anything is read.
                    r = session.item(int(parts[2]))
                    length = int(self.headers.get("Content-Length", "-1"))
                    if length != r["size"] ** 2:
                        return self.send(400, json.dumps({"error": f"a label is {r['size'] ** 2} bytes"}).encode())
                    body = self.rfile.read(length)
                    result = session.save(int(parts[2]), body, q.get("reviewed") == "1", q.get("identity", ""),
                                          self.headers.get("User-Agent", "")[:120], q.get("label"))
                    return self.send(200, json.dumps(result).encode())
                self.send(404, b'{"error": "not found"}')
            except Stale as e:
                self.send(409, json.dumps({"error": str(e)}).encode())
            except (KeyError, ValueError, SystemExit) as e:
                self.fail(e)

    return Handler


def serve(work: Path, partition: str, reviewer: str, port: int = 8765, starter: int = 24) -> None:
    session = Session(work, partition, reviewer, starter)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(session))
    session.port = server.server_address[1]
    print(f"Annotating {len(session.items)} {partition} regions as {reviewer}: open http://127.0.0.1:{port}/")
    print("Stop with Ctrl+C; every save is already on disk.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
