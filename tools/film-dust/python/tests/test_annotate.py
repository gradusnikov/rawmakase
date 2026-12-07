"""The annotation tool's queue, region extension, label saving, click-to-grow and HTTP API."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from film_dust import annotate, crops


def frame_image(seed, h=1400, w=2000):
    rng = np.random.default_rng(seed)
    x = 0.5 + 0.02 * rng.standard_normal((h, w))
    x[:40], x[-40:], x[:, :40], x[:, -40:] = 0.01, 0.01, 0.01, 0.01   # unexposed rebate
    return x.astype(np.float32)


@pytest.fixture
def work(tmp_path):
    """A work folder: two rolls of validation frames, one kind each, with canonical data."""
    frames = {"rollA/f1": "silver-bw", "rollA/f2": "silver-bw", "rollA/f3": "silver-bw",
              "rollB/g1": "camera-bw", "rollB/g2": "camera-bw"}
    groups = {"group-A": {"split": "validation", "kind": "silver-bw", "frames": ["rollA/f1", "rollA/f2", "rollA/f3"]},
              "group-B": {"split": "validation", "kind": "camera-bw", "frames": ["rollB/g1", "rollB/g2"]}}
    split = {"frames": {f: "validation" for f in frames}, "groups": groups}
    (tmp_path / "split.json").write_text(json.dumps(split))
    for k, f in enumerate(frames):
        d = tmp_path / "canonical" / f
        d.mkdir(parents=True)
        np.save(d / "intensity.npy", frame_image(k))
        (d / "prepared.json").write_text(json.dumps({"sha256": f"digest-{k}", "mode": "scanner"}))
    return tmp_path, split


def test_the_queue_alternates_rolls_and_keeps_a_frames_regions_together(work):
    path, split = work
    crops.make(split, path / "canonical", path / "regions" / "validation", "validation", 0)
    regions = json.loads((path / "regions" / "validation" / "regions.json").read_text())["regions"]
    q = annotate.queue(split, regions)
    assert len(q) == len(regions) == 10
    frames = [r["frame"] for r in q[::2]]
    assert [r["frame"] for r in q[1::2]] == frames                       # both regions of a frame together
    assert [r["stratum"] for r in q[:2]] == ["random", "difficult"]
    rolls = [r["group"] for r in q[::2]]
    assert rolls[:4] == ["group-A", "group-B", "group-A", "group-B"]     # rolls take turns
    assert annotate.queue(split, list(reversed(regions))) == q           # independent of the list's order


def test_extend_adds_only_missing_frames_and_keeps_reviews(work):
    path, split = work
    out = path / "regions" / "validation"
    partial = {**split, "frames": {f: p for f, p in split["frames"].items() if f.startswith("rollA")}}
    crops.make(partial, path / "canonical", out, "validation", 0)
    before = json.loads((out / "regions.json").read_text())["regions"]
    rid = before[0]["id"]
    label = np.zeros((512, 512), np.uint8)
    label[10:20, 10:20] = 1
    Image.fromarray(label).save(out / "annotations" / f"{rid}.label.png")
    crops.mark_reviewed(out, [rid], "tester")

    result = crops.extend(split, path / "canonical", out, "validation")
    doc = json.loads((out / "regions.json").read_text())
    assert doc["regions"][:len(before)] == before
    assert {r["frame"] for r in result["added"]} == {"rollB/g1", "rollB/g2"}
    assert doc["extensions"][0]["regions"] == 4
    assert crops.review_status(out, doc["regions"])[rid] == "reviewed"
    # The same rule and seed as `make` would have used.
    for r in result["added"]:
        img = np.load(path / "canonical" / r["frame"] / "intensity.npy")
        assert {k: r[k] for k in ("x", "y", "stratum")} in [
            {k: s[k] for k in ("x", "y", "stratum")} for s in crops.select(r["frame"], img, doc["seed"])]
    assert crops.extend(split, path / "canonical", out, "validation")["added"] == []


def test_labels_are_saved_atomically_and_checked(tmp_path):
    p = tmp_path / "x.label.png"
    good = np.zeros((8, 8), np.uint8)
    good[2, 2], good[3, 3] = 1, 2
    annotate.save_label(p, good, 8)
    assert np.array_equal(crops.check_label(p, 8), good)
    assert not list(tmp_path.glob("*.partial"))
    with pytest.raises(ValueError):
        annotate.save_label(p, np.full((8, 8), 3, np.uint8), 8)
    with pytest.raises(ValueError):
        annotate.save_label(p, np.zeros((4, 8), np.uint8), 8)
    assert np.array_equal(crops.check_label(p, 8), good)               # a refused save leaves the file


def test_grow_finds_the_clicked_mark_only():
    img = np.full((200, 200), 0.5)
    yy, xx = np.mgrid[:200, :200]
    img[np.hypot(yy - 100, xx - 100) < 6] = 0.1                          # a dark speck
    img[np.hypot(yy - 40, xx - 40) < 5] = 0.15                           # another, elsewhere
    box = (50, 50, 150, 150)
    m = annotate.grow(img, box, (101, 99), 0.3)
    assert m.shape == (100, 100) and 90 < m.sum() < 140
    assert not m[:20, :20].any()
    assert not annotate.grow(img, box, (60, 60), 0.3).any()             # clean film: nothing
    assert not annotate.grow(img, box, (101, 99), 0.95).any()           # above the mark's depth


@pytest.fixture
def server(work):
    path, split = work
    crops.make(split, path / "canonical", path / "regions" / "validation", "validation", 0)
    session = annotate.Session(path, "validation", "tester", starter=4)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), annotate.handler(session))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", session
    httpd.shutdown()
    httpd.server_close()


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def test_the_page_and_api_serve_a_region_and_save_its_review(server):
    base, session = server
    assert b"Film dust annotation" in get(base + "/")
    q = json.loads(get(base + "/api/queue"))
    assert len(q) == 10 and sum(i["starter"] for i in q) == 4 and all(i["status"] == "unreviewed" for i in q)
    meta = json.loads(get(base + "/api/region/0/meta"))
    x0, y0, x1, y1 = meta["context"]
    assert x1 - x0 >= 1536 and y1 - y0 >= 1400 - 0                      # the frame is 1400 high
    assert x0 <= meta["region"][0] and meta["region"][0] + 512 <= x1
    assert len(get(base + "/api/region/0/context")) == (x1 - x0) * (y1 - y0) * 4
    s = meta["overview_scale"]
    assert len(get(base + "/api/region/0/overview")) == (1400 // s) * (2000 // s) * 4
    assert len(get(base + "/api/region/0/label")) == 512 * 512

    label = np.zeros(512 * 512, np.uint8)
    label[:100] = 1
    req = urllib.request.Request(base + "/api/region/0/label?reviewed=1", data=label.tobytes(), method="POST")
    assert json.loads(urllib.request.urlopen(req).read())["status"] == "reviewed"
    assert json.loads(get(base + "/api/queue"))[0]["status"] == "reviewed"

    bad = urllib.request.Request(base + "/api/region/0/label", data=np.full(512 * 512, 7, np.uint8).tobytes(),
                                 method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(bad)
    assert e.value.code == 400
    assert json.loads(get(base + "/api/queue"))[0]["status"] == "reviewed"   # the refused save changed nothing
    with pytest.raises(urllib.error.HTTPError):
        get(base + "/api/region/99/meta")
    mask = get(base + "/api/region/0/grow?x=200&y=200&tolerance=0.3")
    assert len(mask) == 512 * 512
