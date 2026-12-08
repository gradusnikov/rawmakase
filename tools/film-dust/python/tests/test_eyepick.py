"""Marking eyes for the eye guard: picks become regions; the page server stores only valid picks."""
import json
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from film_dust import eyepick


@pytest.fixture
def work(tmp_path):
    frames = ["roll/a", "roll/b"]
    (tmp_path / "split.json").write_text(json.dumps({"frames": {f: "validation" for f in frames},
                                                     "groups": {"g": {"split": "validation", "kind": "silver-bw", "frames": frames}}}))
    for f in frames:
        d = tmp_path / "canonical" / f
        d.mkdir(parents=True)
        np.save(d / "intensity.npy", np.full((1200, 1800), 0.4, np.float32))
        (d / "prepared.json").write_text('{"sha256": "x"}')
    return tmp_path


def test_picks_become_boxes_one_per_face(work):
    out = work / "regions" / "eyes-validation"
    out.mkdir(parents=True)
    picks = {"roll/a": {"checked": True, "eyes": [[900, 600], [1000, 610], [10, 10]]},
             "roll/b": {"checked": False, "eyes": []}}
    (out / eyepick.PICKS).write_text(json.dumps(picks))
    with pytest.raises(SystemExit):
        eyepick.regions(work)                                   # a frame not checked yet
    picks["roll/b"]["checked"] = True
    (out / eyepick.PICKS).write_text(json.dumps(picks))
    doc = eyepick.regions(work)
    rs = doc["regions"]
    assert len(rs) == 2                                         # two eyes of a face share a box
    face = [r for r in rs if len(r["eyes"]) == 2][0]
    assert face["x"] <= 900 and 1000 < face["x"] + 512 and face["y"] <= 600 < face["y"] + 512
    corner = [r for r in rs if len(r["eyes"]) == 1][0]
    assert corner["x"] == 0 and corner["y"] == 0                # kept inside the frame
    assert (out / "annotations" / f"{face['id']}.label.png").exists()
    with pytest.raises(SystemExit):
        eyepick.regions(work)                                   # fixed once chosen


def test_the_page_server_keeps_valid_picks_only(work):
    port = 18767
    threading.Thread(target=eyepick.serve, args=(work, "validation", port), daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            page = urllib.request.urlopen(base + "/").read().decode()
            break
        except OSError:
            time.sleep(0.1)
    token = re.search(r'name="t" content="([^"]+)"', page).group(1)
    frames = json.loads(urllib.request.urlopen(base + "/api/frames").read())
    assert [f["frame"] for f in frames] == ["roll/a", "roll/b"]
    r = urllib.request.urlopen(base + "/api/frame/0/thumb")
    assert r.headers["X-Scale"] == "2" and r.read()[:4] == b"\x89PNG"

    def post(body, tok=token):
        req = urllib.request.Request(base + "/api/frame/0/eyes", data=json.dumps(body).encode(), method="POST",
                                     headers={"X-Token": tok, "Content-Type": "application/json"})
        return urllib.request.urlopen(req)
    post([[100, 200]])
    picks = json.loads((work / "regions/eyes-validation" / eyepick.PICKS).read_text())
    assert picks["roll/a"]["eyes"] == [[100, 200]] and picks["roll/a"]["checked"]
    for bad, tok in (([[1.5, 2]], token), ([[1, 2, 3]], token), ([[1, 2]], "guess")):
        with pytest.raises(urllib.error.HTTPError):
            post(bad, tok)


def test_a_row_of_eyes_gets_boxes_holding_every_eye(work):
    groups = eyepick.groups_of([(400, 600), (650, 600), (900, 600), (1150, 600)], 512)
    assert all(max(p[0] for p in g) - min(p[0] for p in g) <= 512 - 96 for g in groups)
    assert sum(len(g) for g in groups) == 4 and len(groups) == 2


def test_extend_covers_eyes_the_old_grouping_left_out(work):
    out = work / "regions" / "eyes-validation"
    out.mkdir(parents=True)
    picks = {"roll/a": {"checked": True, "eyes": [[400, 600], [650, 600], [900, 600], [1150, 600]]},
             "roll/b": {"checked": True, "eyes": []}}
    (out / eyepick.PICKS).write_text(json.dumps(picks))
    old = {"regions": [{"frame": "roll/a", "x": 519, "y": 344, "size": 512, "stratum": "eye", "id": "roll/a-eye0",
                        "eyes": [[400, 600], [650, 600], [900, 600], [1150, 600]]}], "size": 512}
    (out / "regions.json").write_text(json.dumps(old))
    assert sum(len(v) for v in eyepick.uncovered(old, picks).values()) == 2
    doc = eyepick.extend(work)
    assert doc["regions"][0] == old["regions"][0] and len(doc["added"]) == 2
    assert not eyepick.uncovered(doc, picks)


def test_simultaneous_saves_keep_both(work, tmp_path):
    import threading
    out = work / "regions" / "eyes-validation"
    out.mkdir(parents=True, exist_ok=True)
    path = out / eyepick.PICKS

    def save(frame):
        with eyepick._PICKS_LOCK:
            picks = json.loads(path.read_text()) if path.exists() else {}
            time.sleep(0.05)
            picks[frame] = {"checked": True, "eyes": []}
            eyepick.write_picks(path, picks)
    ts = [threading.Thread(target=save, args=(f,)) for f in ("roll/a", "roll/b")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert set(json.loads(path.read_text())) == {"roll/a", "roll/b"}
