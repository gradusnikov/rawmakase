"""Before and after, whole frames: a page on 127.0.0.1 to look at what a model's repair does to a
frame. Each frame is healed on demand through the native repair path (`film-dust heal-tensor`, the
same threshold, dilation, film region and refusal as the product) from a model's saved confidence
(`WORK/preds/MODEL/FRAME/confidence.tif`), and kept in memory only. The page asks for the part of the
frame it shows at the size it shows it; images are rendered on the server as 8-bit positives. Nothing
is written to disk but the healer's temporary files.

    film-dust-data compare --work WORK [--partition validation] [--port 8770]"""
from __future__ import annotations

import io
import json
import tempfile
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import native
from .crops import film_box

THRESHOLD, DILATION, MAX_COVERAGE = 0.5, 2, 0.02


class Frames:
    def __init__(self, work: Path, partition: str):
        self.work = work
        split = json.loads((work / "split.json").read_text())["frames"]
        self.frames = sorted(f for f, p in split.items()
                             if p == partition and (work / "canonical" / f / "intensity.npy").exists())
        self.models = sorted(p.name for p in (work / "preds").iterdir()
                             if p.is_dir() and any(p.rglob("confidence.tif")))
        self.lock = threading.Lock()
        self.healed: dict = {}            # (frame, model) -> (healed, repair mask, outcome); a few kept

    def intensity(self, frame: str) -> np.ndarray:
        return np.load(self.work / "canonical" / frame / "intensity.npy", mmap_mode="r")

    @lru_cache(maxsize=16)
    def white(self, frame: str) -> float:
        return float(np.percentile(np.asarray(self.intensity(frame)[::7, ::7]), 99.5))

    def heal(self, frame: str, model: str):
        key = (frame, model)
        with self.lock:
            if key in self.healed:
                return self.healed[key]
        import tifffile
        x = np.asarray(self.intensity(frame), np.float32)
        conf = tifffile.imread(self.work / "preds" / model / frame / "confidence.tif").astype(np.float32) / 65535
        box = film_box(x, 60)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            np.save(t / "x.npy", x)
            np.save(t / "m.npy", conf)
            (t / "film.json").write_text(json.dumps({"rect": list(box)}))
            native.run("heal-tensor", "--input", t / "x.npy", "--mask", t / "m.npy", "--film-region", t / "film.json",
                       "--out", t / "out", "--threshold", str(THRESHOLD), "--dilation", str(DILATION),
                       "--max-coverage", str(MAX_COVERAGE))
            healed = np.load(t / "out" / "healed.npy")
            mask = np.load(t / "out" / "repair_mask.npy").astype(bool)
            outcome = json.loads((t / "out" / "heal.json").read_text())["outcome"]
        with self.lock:
            if len(self.healed) >= 3:
                self.healed.pop(next(iter(self.healed)))
            self.healed[key] = (healed, mask, outcome)
        return self.healed[key]

    def view(self, frame: str, model: str, mode: str, x0: int, y0: int, w: int, h: int, out_w: int, outline: bool) -> bytes:
        """Exactly the rectangle [x0, x0+w) × [y0, y0+h) of the frame (any part outside it
        dark), before or after, as a PNG `out_w` wide: the page places it where it asked."""
        src = self.intensity(frame)
        H, W = src.shape
        w, h, out_w = max(1, w), max(1, h), max(1, out_w)
        k = out_w / w                                   # output pixels per frame pixel
        canvas = Image.new("RGB", (out_w, max(1, round(h * k))), (17, 17, 17))
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if cx1 <= cx0 or cy1 <= cy0:
            buf = io.BytesIO()
            canvas.save(buf, "PNG")
            return buf.getvalue()
        mask = None
        if mode == "after" or outline:
            healed, mask, _ = self.heal(frame, model)
            if mode == "after":
                src = healed
        s = max(1, int(1 / k))                          # block-average when zoomed out
        hh, ww = ((cy1 - cy0) // s) * s or s, ((cx1 - cx0) // s) * s or s
        part = np.asarray(src[cy0:cy0 + hh, cx0:cx0 + ww], np.float32)
        hh, ww = part.shape
        hh, ww = (hh // s) * s, (ww // s) * s
        part = part[:hh, :ww]
        if s > 1:
            part = part.reshape(hh // s, s, ww // s, s).mean((1, 3))
        pos = 1 - np.clip(part / self.white(frame), 0, 1) ** (1 / 2.2)
        img = Image.fromarray((np.clip(pos, 0, 1) * 255).astype(np.uint8)).convert("RGB")
        size = (max(1, round(ww * k)), max(1, round(hh * k)))
        img = img.resize(size, Image.NEAREST if k >= 1 else Image.BILINEAR)
        if outline and mask is not None:
            m = mask[cy0:cy0 + hh, cx0:cx0 + ww]
            lab, n = ndimage.label(m)
            d = ImageDraw.Draw(img)
            for sl in ndimage.find_objects(lab):
                if sl is None:
                    continue
                d.rectangle([sl[1].start * k - 3, sl[0].start * k - 3, sl[1].stop * k + 3, sl[0].stop * k + 3],
                            outline=(255, 50, 50), width=2)
        canvas.paste(img, (round((cx0 - x0) * k), round((cy0 - y0) * k)))
        buf = io.BytesIO()
        canvas.save(buf, "PNG")
        return buf.getvalue()


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Before / after</title><style>
html,body{margin:0;height:100%;background:#111;color:#e4e6ea;font:13px system-ui;overflow:hidden}
#top{position:absolute;left:0;right:0;top:0;height:34px;display:flex;align-items:center;gap:10px;padding:0 10px;background:#24272d;z-index:2}
select,button{font:inherit;background:#323640;color:#e4e6ea;border:1px solid #555;border-radius:4px;padding:3px 8px}
#v{position:absolute;left:0;right:0;top:34px;bottom:0;cursor:grab}
#v img{position:absolute;left:0;top:0;image-rendering:pixelated;user-select:none;-webkit-user-drag:none}
#tag{position:absolute;right:12px;top:44px;background:rgba(0,0,0,.65);padding:4px 10px;border-radius:4px;font-weight:600;z-index:2}
#info{color:#9aa0aa;margin-left:auto}</style></head><body>
<div id="top"><button id="prev">◀</button><select id="frame"></select><button id="next">▶</button>
<select id="model"></select><button id="fit">Fit (F)</button><button id="out">Repairs (M)</button>
<span>hold <b>Space</b> = before · wheel zoom · drag pan</span><span id="info"></span></div>
<div id="v"><img id="img"></div><div id="tag">AFTER</div>
<script>
const $=id=>document.getElementById(id); const v=$('v'), im=$('img');
let F=[],M=[],fi=0,mi=0,size=[1,1],scale=1,ox=0,oy=0,before=false,outline=false,drag=null,seq=0,timer=null;
async function init(){ const d=await (await fetch('/api/list')).json(); F=d.frames; M=d.models;
  F.forEach((f,i)=>$('frame').add(new Option(f,i))); M.forEach((m,i)=>$('model').add(new Option(`${i+1}. ${m}`,i)));
  mi=Math.max(0,M.indexOf('r4-mixed')); $('model').value=mi; await load(0); }
async function load(i){ fi=(i+F.length)%F.length; $('frame').value=fi; const m=await (await fetch(`/api/frame/${fi}`)).json(); size=m.size; fit(); }
function fit(){ scale=Math.min(v.clientWidth/size[0], v.clientHeight/size[1]); ox=(size[0]-v.clientWidth/scale)/2; oy=(size[1]-v.clientHeight/scale)/2; render(); }
function render(){ clearTimeout(timer); timer=setTimeout(fetchView,60); }
async function fetchView(){ const my=++seq, w=Math.ceil(v.clientWidth/scale), h=Math.ceil(v.clientHeight/scale);
  const x0=Math.floor(ox), y0=Math.floor(oy), mode=before?'before':'after';
  $('tag').textContent=(before?'BEFORE':'AFTER')+(outline?' · repairs outlined':''); $('info').textContent='rendering…';
  const r=await fetch(`/api/view?f=${fi}&m=${mi}&mode=${mode}&x0=${x0}&y0=${y0}&w=${w}&h=${h}&out=${v.clientWidth}&outline=${outline?1:0}`);
  if(my!==seq) return; if(!r.ok){ $('info').textContent=(await r.json()).error; return; }
  const b=await r.blob(); if(my!==seq) return; const u=URL.createObjectURL(b); im.onload=()=>URL.revokeObjectURL(u); im.src=u;
  im.style.left=((x0-ox)*scale)+'px'; im.style.top=((y0-oy)*scale)+'px'; im.style.width=v.clientWidth+'px';
  const o=r.headers.get('X-Outcome'); $('info').textContent=`${(scale*100).toFixed(0)}%  ${o||''}`; }
v.addEventListener('wheel',e=>{e.preventDefault(); const fx=ox+e.offsetX/scale, fy=oy+(e.clientY-v.getBoundingClientRect().top)/scale;
  scale=Math.min(8,Math.max(0.02,scale*(e.deltaY<0?1.3:1/1.3))); ox=fx-e.offsetX/scale; oy=fy-(e.clientY-v.getBoundingClientRect().top)/scale; render();},{passive:false});
v.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY,ox,oy]; v.style.cursor='grabbing';});
addEventListener('mouseup',()=>{drag=null; v.style.cursor='grab';});
addEventListener('mousemove',e=>{ if(!drag)return; ox=drag[2]-(e.clientX-drag[0])/scale; oy=drag[3]-(e.clientY-drag[1])/scale;
  im.style.left=(parseFloat(im.style.left||0)+e.movementX)+'px'; im.style.top=(parseFloat(im.style.top||0)+e.movementY)+'px'; render(); });
addEventListener('keydown',e=>{ if(e.target.tagName==='SELECT')return; const k=e.key.toLowerCase();
  if(k===' '){ e.preventDefault(); if(!before){before=true; render();} }
  else if(k==='f') fit(); else if(k==='m'){outline=!outline; render();}
  else if(k==='n') load(fi+1); else if(k==='p') load(fi-1);
  else if(/^[1-9]$/.test(k) && +k<=M.length){ mi=+k-1; $('model').value=mi; render(); } });
addEventListener('keyup',e=>{ if(e.key===' '){ before=false; render(); } });
$('frame').onchange=e=>load(+e.target.value); $('model').onchange=e=>{mi=+e.target.value; render();};
$('prev').onclick=()=>load(fi-1); $('next').onclick=()=>load(fi+1); $('fit').onclick=fit; $('out').onclick=()=>{outline=!outline; render();};
addEventListener('resize',render); init();
</script></body></html>"""


def serve(work: Path, partition: str = "validation", port: int = 8770) -> None:
    data = Frames(work, partition)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        timeout = 120

        def log_message(self, *a):
            pass

        def send(self, code, body, kind="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, val in (extra or {}).items():
                self.send_header(k, val)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.send(403, b'{"error": "not this server"}')
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if not parts:
                    return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
                if parts == ["api", "list"]:
                    return self.send(200, json.dumps({"frames": data.frames, "models": data.models}).encode())
                if len(parts) == 3 and parts[:2] == ["api", "frame"]:
                    f = data.frames[int(parts[2])]
                    h, w = data.intensity(f).shape
                    return self.send(200, json.dumps({"frame": f, "size": [w, h]}).encode())
                if parts == ["api", "view"]:
                    f, m = data.frames[int(q["f"])], data.models[int(q["m"])]
                    png = data.view(f, m, q.get("mode", "after"), int(q["x0"]), int(q["y0"]), int(q["w"]), int(q["h"]),
                                    min(4000, int(q["out"])), q.get("outline") == "1")
                    extra = {}
                    if (f, m) in data.healed:
                        o = data.healed[(f, m)][2]
                        extra["X-Outcome"] = ("refused: the repair would cover too much of the film" if o.get("refused")
                                              else f"{o.get('regions', 0)} repairs · {o.get('pixels', 0)} px")
                    return self.send(200, png, "image/png", extra)
            except (KeyError, ValueError, IndexError) as e:
                return self.send(400, json.dumps({"error": str(e)}).encode())
            except RuntimeError as e:
                return self.send(500, json.dumps({"error": str(e)[-300:]}).encode())
            self.send(404, b'{"error": "not found"}')

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Before/after on {len(data.frames)} {partition} frames, models {data.models}: open http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
