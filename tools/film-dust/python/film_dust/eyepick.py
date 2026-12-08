"""Marking where the eyes are, for the eye guard: a page on 127.0.0.1 showing each frame of a
partition whole (a positive, from the canonical intensity), where each eye is clicked. Every frame
is marked checked, with its eyes or none. The picks become annotation regions (`regions`): one
`size` box around each eye (eyes close together share one), painted in the annotation tool with
1 on the eye's white, iris and catchlights, the pixels a repair must never touch.

Nothing here reads a prediction. Images are made on the fly; only the picks are stored."""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import secrets
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from . import crops

THUMB = 1400   # the longest side of a frame on the page
PICKS = "picks.json"


def frames_of(work: Path, partition: str) -> list[str]:
    split = json.loads((work / "split.json").read_text())["frames"]
    return sorted(f for f, p in split.items() if p == partition and (work / "canonical" / f / "intensity.npy").exists())


@lru_cache(maxsize=4)
def thumbnail(work: Path, frame: str) -> tuple[bytes, int]:
    """The frame as a positive PNG of at most THUMB pixels a side, and its scale factor."""
    x = np.load(work / "canonical" / frame / "intensity.npy", mmap_mode="r")
    s = max(1, int(np.ceil(max(x.shape) / THUMB)))
    h, w = (x.shape[0] // s) * s, (x.shape[1] // s) * s
    small = np.asarray(x[:h, :w], np.float32).reshape(h // s, s, w // s, s).mean((1, 3))
    white = np.percentile(small, 99.5)
    pos = (1 - np.clip(small / max(white, 1e-6), 0, 1) ** (1 / 2.2))
    lo, hi = np.percentile(pos, [0.5, 99.5])
    img = (np.clip((pos - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue(), s


_PICKS_LOCK = threading.Lock()


def write_picks(path: Path, picks: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.partial")
    tmp.write_text(json.dumps(picks, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def groups_of(eyes: list[tuple[int, int]], size: int, margin: int = 48) -> list[list[tuple[int, int]]]:
    """Eyes grouped into boxes: an eye joins a group only if the group, with it, still fits a
    `size` box with `margin` pixels of context on every side; otherwise it starts its own."""
    room = size - 2 * margin
    groups: list[list[tuple[int, int]]] = []
    for p in eyes:
        for g in groups:
            xs, ys = [q[0] for q in g] + [p[0]], [q[1] for q in g] + [p[1]]
            if max(xs) - min(xs) <= room and max(ys) - min(ys) <= room:
                g.append(p)
                break
        else:
            groups.append([p])
    return groups


def regions(work: Path, partition: str = "validation", size: int = crops.SIZE, merge: int = 300) -> dict:
    """Annotation regions from the picks: one `size` box per eye, centred on it (eyes within
    `merge` pixels of each other share a box centred between them), kept inside the frame;
    with templates to paint. Written once to `WORK/regions/eyes-PARTITION/regions.json`."""
    out = work / "regions" / f"eyes-{partition}"
    picks = json.loads((out / PICKS).read_text())
    unchecked = [f for f in frames_of(work, partition) if not picks.get(f, {}).get("checked")]
    if unchecked:
        raise SystemExit(f"{len(unchecked)} frames are not checked yet, e.g. {unchecked[0]}")
    path = out / "regions.json"
    if path.exists():
        raise SystemExit(f"{path} exists: regions are fixed once chosen")
    result = []
    for frame in sorted(picks):
        eyes = [tuple(p) for p in picks[frame].get("eyes", [])]
        groups = groups_of(eyes, size)
        if not groups:
            continue
        intensity = np.load(work / "canonical" / frame / "intensity.npy", mmap_mode="r")
        h, w = intensity.shape
        chosen = []
        for k, g in enumerate(groups):
            cx, cy = np.mean([p[0] for p in g]), np.mean([p[1] for p in g])
            x = int(np.clip(cx - size // 2, 0, w - size))
            y = int(np.clip(cy - size // 2, 0, h - size))
            # Every eye of the group lies inside its box (the frame's edge allowing).
            assert all(x <= a < x + size and y <= b < y + size for a, b in g), (frame, g)
            chosen.append({"frame": frame, "x": x, "y": y, "size": size, "stratum": "eye", "id": f"{frame}-eye{k}",
                           "eyes": [[int(a), int(b)] for a, b in g]})
        crops.write_templates(chosen, intensity, out / "annotations")
        result += chosen
    doc = {"partition": f"eyes-{partition}", "size": size, "regions": result,
           "annotation_values": {"other": 0, "eye (never repair)": 1, "unsure": 2},
           "rule": "boxes around eyes clicked on whole frames, before any prediction; label 1 marks the eye's white, "
                   "iris and catchlights"}
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def uncovered(doc: dict, picks: dict) -> dict[str, list[tuple[int, int]]]:
    """Picked eyes outside every region of `doc`, by frame."""
    out: dict[str, list[tuple[int, int]]] = {}
    for frame, rec in picks.items():
        boxes = [r for r in doc["regions"] if r["frame"] == frame]
        for a, b in rec.get("eyes", []):
            if not any(r["x"] <= a < r["x"] + r["size"] and r["y"] <= b < r["y"] + r["size"] for r in boxes):
                out.setdefault(frame, []).append((a, b))
    return out


def extend(work: Path, partition: str = "validation") -> dict:
    """Adds regions for picked eyes no region holds (grouped as `regions` groups them), leaving
    the existing regions, labels and reviews as they are; records the extension."""
    out = work / "regions" / f"eyes-{partition}"
    path = out / "regions.json"
    doc = json.loads(path.read_text())
    picks = json.loads((out / PICKS).read_text())
    missing = uncovered(doc, picks)
    size = doc["size"]
    added = []
    for frame, eyes in sorted(missing.items()):
        intensity = np.load(work / "canonical" / frame / "intensity.npy", mmap_mode="r")
        h, w = intensity.shape
        taken = {r["id"] for r in doc["regions"]}
        k = 0
        chosen = []
        for g in groups_of(eyes, size):
            while f"{frame}-eye{k}" in taken:
                k += 1
            cx, cy = np.mean([p[0] for p in g]), np.mean([p[1] for p in g])
            x = int(np.clip(cx - size // 2, 0, w - size))
            y = int(np.clip(cy - size // 2, 0, h - size))
            assert all(x <= a < x + size and y <= b < y + size for a, b in g), (frame, g)
            chosen.append({"frame": frame, "x": x, "y": y, "size": size, "stratum": "eye", "id": f"{frame}-eye{k}",
                           "eyes": [[int(a), int(b)] for a, b in g]})
            taken.add(f"{frame}-eye{k}")
        crops.write_templates(chosen, intensity, out / "annotations")
        added += chosen
    if added:
        doc["regions"] = doc["regions"] + added
        doc.setdefault("extensions", []).append({"added": dt.datetime.now().isoformat(timespec="seconds"),
                                                 "regions": len(added), "reason": "picked eyes outside every region"})
        write_picks(path, doc)
    assert not uncovered(doc, picks)
    return {**doc, "added": added}


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Where are the eyes?</title>
<meta name="t" content="{{TOKEN}}"><style>
body{background:#1b1d21;color:#e4e6ea;font:14px system-ui;margin:0;display:flex;flex-direction:column;align-items:center}
#bar{margin:10px} #wrap{position:relative} canvas{max-width:96vw;max-height:80vh;cursor:crosshair}
button{font:inherit;padding:6px 14px;margin:4px;background:#323640;color:#e4e6ea;border:1px solid #555;border-radius:4px;cursor:pointer}
.b{display:flex;gap:6px} #help{color:#9aa0aa;margin:6px}</style></head><body>
<div id="bar"></div><canvas id="c"></canvas>
<div class="b"><button id="prev">◀ Prev (P)</button><button id="save">Save &amp; next (Enter)</button><button id="none">No eyes &amp; next (X)</button><button id="next">Next unchecked (N)</button></div>
<div id="help">Click the centre of every eye you can see (both eyes of a face: two clicks). Click a dot to remove it. Faces too small to tell an eye: skip them.</div>
<script>
const T=document.querySelector('meta[name=t]').content, c=document.getElementById('c'), g=c.getContext('2d');
let F=[], i=0, eyes=[], img=new Image(), scale=1, busy=false, gen=0, ready=false;
async function load(){ F=await (await fetch('/api/frames')).json(); i=Math.max(0,F.findIndex(f=>!f.checked)); show(); }
function bar(){ const n=F.filter(f=>f.checked).length; document.getElementById('bar').textContent=`${i+1}/${F.length}  ${F[i].frame}  ·  checked ${n}/${F.length}  ·  eyes here ${eyes.length}`; }
function draw(){ g.drawImage(img,0,0); g.lineWidth=3; for(const [x,y] of eyes){ g.strokeStyle='#ff3030'; g.beginPath(); g.arc(x/scale,y/scale,10,0,7); g.stroke(); } bar(); }
// Only the latest load may show its image; clicks wait until it is shown.
async function show(){ const my=++gen, k=i, f=F[k]; ready=false; eyes=(f.eyes||[]).map(p=>p.slice());
  const r=await fetch(`/api/frame/${k}/thumb`); const s=+r.headers.get('X-Scale'); const b=await r.blob(); if(my!==gen) return;
  const im=new Image(); im.onload=()=>{ if(my!==gen) return; img=im; scale=s; c.width=im.width; c.height=im.height; ready=true; draw(); }; im.src=URL.createObjectURL(b); }
c.onclick=e=>{ if(!ready||busy) return; const k=c.width/c.getBoundingClientRect().width, x=e.offsetX*k*scale, y=e.offsetY*k*scale;
  const near=eyes.findIndex(([a,b])=>Math.hypot(a-x,b-y)<14*scale); if(near>=0) eyes.splice(near,1); else eyes.push([Math.round(x),Math.round(y)]); draw(); };
// One save at a time, for the frame shown when it started; nothing moves while it runs.
async function save(list){ if(busy||!ready)return; busy=true; const k=i; try{ const r=await fetch(`/api/frame/${k}/eyes`,{method:'POST',headers:{'X-Token':T,'Content-Type':'application/json'},body:JSON.stringify(list)});
  if(!r.ok){alert((await r.json()).error);return;} F[k].checked=true; F[k].eyes=list; const n=F.findIndex((f,j)=>j>k&&!f.checked); i=n>=0?n:Math.min(k+1,F.length-1); await show(); } finally{busy=false;} }
function go(j){ if(busy) return; i=j; show(); }
document.getElementById('save').onclick=()=>save(eyes); document.getElementById('none').onclick=()=>save([]);
document.getElementById('prev').onclick=()=>{if(i>0)go(i-1);};
document.getElementById('next').onclick=()=>{const n=F.findIndex((f,k)=>k>i&&!f.checked); if(n>=0)go(n);};
addEventListener('keydown',e=>{ if(e.repeat)return; const k=e.key.toLowerCase(); if(k==='enter')save(eyes); else if(k==='x')save([]);
  else if(k==='p'&&i>0){go(i-1);} else if(k==='n'){const n=F.findIndex((f,j)=>j>i&&!f.checked); if(n>=0)go(n);} });
load();
</script></body></html>"""


def serve(work: Path, partition: str = "validation", port: int = 8767) -> None:
    frames = frames_of(work, partition)
    out = work / "regions" / f"eyes-{partition}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / PICKS
    token = secrets.token_urlsafe(24)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, *a):
            pass

        def send(self, code, body, kind="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            o = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (o is None or o in {f"http://{h}" for h in hosts})

        def do_GET(self):
            if not self.local():
                return self.send(403, b'{"error": "not this server"}')
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            picks = json.loads(path.read_text()) if path.exists() else {}
            try:
                if not parts:
                    return self.send(200, PAGE.replace("{{TOKEN}}", token).encode(), "text/html; charset=utf-8")
                if parts == ["api", "frames"]:
                    return self.send(200, json.dumps([{"frame": f, **picks.get(f, {})} for f in frames]).encode())
                if len(parts) == 4 and parts[:2] == ["api", "frame"] and parts[3] == "thumb":
                    png, s = thumbnail(work, frames[int(parts[2])])
                    return self.send(200, png, "image/png", {"X-Scale": str(s)})
            except (IndexError, ValueError) as e:
                return self.send(400, json.dumps({"error": str(e)}).encode())
            self.send(404, b'{"error": "not found"}')

        def do_POST(self):
            if not self.local() or not secrets.compare_digest(self.headers.get("X-Token", ""), token):
                return self.send(403, b'{"error": "not allowed"}')
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                n = int(self.headers.get("Content-Length", "-1"))
                if not (len(parts) == 4 and parts[:2] == ["api", "frame"] and parts[3] == "eyes") or not 0 < n < 65536:
                    return self.send(400, b'{"error": "bad request"}')
                frame = frames[int(parts[2])]
                eyes = json.loads(self.rfile.read(n))
                if not (isinstance(eyes, list) and all(isinstance(p, list) and len(p) == 2 and
                                                       all(isinstance(v, int) for v in p) for p in eyes)):
                    return self.send(400, b'{"error": "eyes must be [[x, y], ...] in frame pixels"}')
                # Read, change and publish under one lock: two saves never lose each other.
                with _PICKS_LOCK:
                    picks = json.loads(path.read_text()) if path.exists() else {}
                    picks[frame] = {"checked": True, "eyes": eyes, "time": dt.datetime.now().isoformat(timespec="seconds")}
                    write_picks(path, picks)
                return self.send(200, b'{"ok": true}')
            except (IndexError, ValueError) as e:
                return self.send(400, json.dumps({"error": str(e)}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Marking eyes on {len(frames)} {partition} frames: open http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
