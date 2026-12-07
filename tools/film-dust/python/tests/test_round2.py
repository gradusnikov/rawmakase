"""Silver B&W rolls, stratified splits, grain statistics and developed sources."""
import pytest
import json
from pathlib import Path

import numpy as np

from conftest import needs_native
from film_dust import grainstats, inventory, split, synth


def test_film_kinds():
    assert inventory.film_kind({"FilmVendor": "Ilford", "FilmBrand": "HP5 Plus"}) == "silver-bw"
    assert inventory.film_kind({"FilmVendor": "Ilford", "FilmBrand": "XP2 Super"}) == "chromogenic-bw"
    assert inventory.film_kind({"FilmVendor": "Kodak", "FilmBrand": "Gold"}) == "color"
    assert inventory.film_kind({}) == "unknown"


def test_each_kind_gets_its_own_held_out_rolls(tmp_path):
    frames = []
    for r in range(10):
        frames += [{"id": f"bw{r}/f{i}", "roll": f"bw{r}", "film_kind": "silver-bw", "header": {},
                    "possible_duplicates": []} for i in range(30)]
    frames += [{"id": f"color/f{i}", "roll": "color", "film_kind": "color", "header": {},
                "possible_duplicates": []} for i in range(40)]
    result = split.make({"frames": frames}, tmp_path / "s.json", seed=0)
    assert split.check_isolation(result) == []
    bw = result["by_kind"]["silver-bw"]
    assert bw["validation"]["groups"] >= 1 and bw["test"]["groups"] >= 1 and not bw["exploratory"]
    assert result["by_kind"]["color"]["exploratory"]
    assert {result["frames"][f"color/f{i}"] for i in range(40)} == {"train"}
    # A roll's frames stay together.
    for r in range(10):
        assert len({result["frames"][f"bw{r}/f{i}"] for i in range(30)}) == 1


def test_grain_is_measured_on_flat_blocks_only():
    rng = np.random.default_rng(0)
    flat = np.exp(np.log(0.3) + rng.normal(0, 0.05, (512, 512)))
    rows = grainstats.measure(flat)
    assert len(rows) > 0
    assert abs(np.median(rows[:, 1]) - 0.05) < 0.01
    edges = np.where(np.indices((512, 512))[1] % 64 < 32, 0.05, 0.6)
    assert len(grainstats.measure(edges)) == 0


def test_recorded_source_partitions_win_over_the_hash(tmp_path):
    for name in ("shootA__1", "shootB__2"):
        (tmp_path / name).mkdir()
    (tmp_path / "sources.json").write_text(json.dumps({"shootA__1": "validation",
                                                       "shootB__2": {"partition": "test", "frame": "2", "shoot": "shootB"}}))
    assert synth.source_partition(tmp_path / "shootA__1") == "validation"
    assert synth.source_partition(tmp_path / "shootB__2") == "test"


@needs_native
def test_parallel_generation_writes_the_same_samples(tmp_path):
    cfg = synth.SynthConfig(size=64, zero_defect_share=0.0)
    synth.run(tmp_path / "one", 6, 3, cfg, "train", [], [], jobs=1)
    synth.run(tmp_path / "many", 6, 3, cfg, "train", [], [], jobs=3)
    for i in range(6):
        a, b = np.load(tmp_path / "one" / f"{i:06d}.npz"), np.load(tmp_path / "many" / f"{i:06d}.npz")
        assert all(np.array_equal(a[k], b[k]) for k in a.files)
    assert (tmp_path / "one" / "samples.jsonl").read_text() == (tmp_path / "many" / "samples.jsonl").read_text()


def test_a_developed_source_avoids_clipped_pixels(tmp_path):
    d = tmp_path / "shoot__1"
    d.mkdir()
    rgb = np.full((128, 128, 3), 0.2, np.float32)
    rgb[64, 64] = 50.0  # a hot pixel
    np.save(d / "linear.npy", rgb)
    clipped = np.zeros((128, 128), np.uint8)
    clipped[:, :24] = 1
    np.save(d / "clipped.npy", clipped)
    crop = synth.load_source(d, np.random.default_rng(0), 64)
    assert crop.shape == (64, 64) and crop.max() < 2


def develop(tmp_path, monkeypatch, assign, reassign=False):
    from film_dust import cli, native

    def fake(*args):
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "linear.npy", np.full((8, 8, 3), 0.2, np.float32))
        if "fail" in str(args[1]):
            raise RuntimeError("meta.json could not be written")
        (out / "meta.json").write_text(json.dumps({"input": str(args[1])}))
        return ""
    monkeypatch.setattr(native, "run", fake)
    argv = ["develop-sources", "--out", str(tmp_path / "src"), "--assign", *assign]
    if reassign:
        argv.append("--reassign")
    cli.data_main(argv)
    return json.loads((tmp_path / "src" / "sources.json").read_text())


def test_a_copied_frame_never_lands_in_two_partitions_across_runs(tmp_path, monkeypatch):
    import pytest
    for shoot in ("a", "b"):
        (tmp_path / shoot).mkdir()
        (tmp_path / shoot / "IMG_1.CR2").write_bytes(b"x")
    (tmp_path / "b" / "IMG_2.CR2").write_bytes(b"another photo")
    develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train"])
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/b=test"])
    assert {k: v["partition"] for k, v in record.items()} == {"a__IMG_1": "train", "b__IMG_2": "test"}
    with pytest.raises(SystemExit):
        develop(tmp_path, monkeypatch, [f"{tmp_path}/a=validation"])
    assert develop(tmp_path, monkeypatch, [f"{tmp_path}/a=validation"], reassign=True)["a__IMG_1"]["partition"] == "validation"


def test_shoot_names_with_double_underscores_keep_frame_identity(tmp_path, monkeypatch):
    for shoot in ("a__summer", "b"):
        (tmp_path / shoot).mkdir()
        (tmp_path / shoot / "IMG_1.CR2").write_bytes(b"x")
    develop(tmp_path, monkeypatch, [f"{tmp_path}/a__summer=train"])
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/b=test"])
    assert list(record) == ["a__summer__IMG_1"]


def test_a_refused_reassignment_develops_and_orphans_nothing(tmp_path, monkeypatch):
    import pytest
    for shoot in ("a", "b"):
        (tmp_path / shoot).mkdir()
        (tmp_path / shoot / f"IMG_{shoot}.CR2").write_bytes(shoot.encode())
    develop(tmp_path, monkeypatch, [f"{tmp_path}/b=train"])
    with pytest.raises(SystemExit):
        develop(tmp_path, monkeypatch, [f"{tmp_path}/a=test", f"{tmp_path}/b=validation"])
    assert not (tmp_path / "src" / "a__IMG_a").exists()
    # A developed folder the record doesn't name is never used.
    (tmp_path / "src" / "stray__1").mkdir()
    np.save(tmp_path / "src" / "stray__1" / "linear.npy", np.zeros((8, 8, 3), np.float32))
    assert synth.source_partition(tmp_path / "src" / "stray__1") is None


def test_only_sources_are_taken_from_a_sources_folder(tmp_path):
    good = tmp_path / "shoot__1"
    good.mkdir()
    np.save(good / "linear.npy", np.full((8, 8, 3), 0.2, np.float32))
    (good / "meta.json").write_text("{}")
    (tmp_path / "sources.json").write_text("{}")
    (tmp_path / "empty").mkdir()
    assert [p.name for p in sorted(tmp_path.iterdir()) if synth.is_source(p)] == ["shoot__1"]


def test_a_source_clipped_everywhere_gives_no_crop(tmp_path):
    d = tmp_path / "shoot__1"
    d.mkdir()
    np.save(d / "linear.npy", np.full((64, 64, 3), 0.2, np.float32))
    np.save(d / "clipped.npy", np.ones((64, 64), np.uint8))
    assert synth.load_source(d, np.random.default_rng(0), 64) is None


def test_two_frames_never_share_an_output_name(tmp_path, monkeypatch):
    import pytest
    (tmp_path / "a__summer").mkdir()
    (tmp_path / "a__summer" / "IMG_1.CR2").write_bytes(b"x")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "summer__IMG_1.CR2").write_bytes(b"a different photo")
    develop(tmp_path, monkeypatch, [f"{tmp_path}/a__summer=train"])
    with pytest.raises(SystemExit):
        develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train"])


def test_a_failed_development_leaves_nothing_usable(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "fail_1.CR2").write_bytes(b"x")
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/a=test"])
    assert record == {}
    assert (tmp_path / "src" / "sources.json").exists()
    assert not (tmp_path / "src" / "a__fail_1").exists()


def test_an_unrecorded_folder_is_never_used_and_is_developed_afresh(tmp_path, monkeypatch):
    import pytest
    from film_dust import synth as synth_module
    (tmp_path / "a__summer").mkdir()
    (tmp_path / "a__summer" / "IMG_1.CR2").write_bytes(b"x")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "summer__IMG_1.CR2").write_bytes(b"x")
    real_write = synth_module.write_sources_record
    calls = {"n": 0}

    def failing(folder, record):
        calls["n"] += 1
        if calls["n"] == 2:  # the save after the first development fails
            raise OSError("disk full")
        real_write(folder, record)
    monkeypatch.setattr(synth_module, "write_sources_record", failing)
    with pytest.raises(OSError):
        develop(tmp_path, monkeypatch, [f"{tmp_path}/a__summer=train"])
    monkeypatch.setattr(synth_module, "write_sources_record", real_write)
    assert synth_module.source_partition(tmp_path / "src" / "a__summer__IMG_1") is None
    # The unrecorded folder is never used; the next RAW mapping onto its name develops
    # it afresh and records itself, and the first RAW is then refused that name.
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train"])
    meta = json.loads((tmp_path / "src" / "a__summer__IMG_1" / "meta.json").read_text())
    assert meta["input"] == str(tmp_path / "a" / "summer__IMG_1.CR2")
    assert record["a__summer__IMG_1"]["shoot"] == "a"
    with pytest.raises(SystemExit):
        develop(tmp_path, monkeypatch, [f"{tmp_path}/a__summer=train"])


class RandomSource:
    """A picklable training source for DataLoader workers under any start method."""

    def sample(self, rng, crop):
        x = rng.random((crop, crop)).astype(np.float32)
        return x, (x > 0.5).astype(np.uint8)


def test_training_samples_are_reproducible_per_worker():
    torch = __import__("pytest").importorskip("torch")
    from film_dust import train

    make = lambda: train.Samples({"s": RandomSource()}, ["s"], np.array([1.0]), 7, 16, None)
    a = torch.utils.data.DataLoader(make(), batch_size=4, num_workers=2)
    b = torch.utils.data.DataLoader(make(), batch_size=4, num_workers=2)
    for (xa, ya), (xb, yb), _ in zip(a, b, range(3)):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
        assert xa.shape == (4, 16, 16)


def test_different_photos_sharing_a_file_name_are_both_kept(tmp_path, monkeypatch):
    for shoot, content in (("a", b"first photo"), ("b", b"second photo")):
        (tmp_path / shoot).mkdir()
        (tmp_path / shoot / "IMG_0014.CR2").write_bytes(content)
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train", f"{tmp_path}/b=validation"])
    assert {k: v["partition"] for k, v in record.items()} == {"a__IMG_0014": "train", "b__IMG_0014": "validation"}


def test_a_development_cut_off_mid_write_is_done_again(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "IMG_1.CR2").write_bytes(b"photo")
    stale = tmp_path / "src" / "a__IMG_1"
    stale.mkdir(parents=True)
    for f in ("linear.npy", "meta.json"):
        (stale / f).write_bytes(b"")
    assert not synth.is_source(stale)
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train"])
    assert record["a__IMG_1"]["partition"] == "train"
    assert synth.is_source(stale)


def test_identical_camera_raws_stay_in_one_group(tmp_path):
    from film_dust import inventory, split
    for roll in ("a", "b", "c"):
        (tmp_path / roll).mkdir()
        (tmp_path / roll / "IMG_001.CR2").write_bytes(b"one negative")
        (tmp_path / roll / f"IMG_{roll}.CR2").write_bytes(roll.encode() * 10)
    frames = inventory.camera_inventory({r: tmp_path / r for r in ("a", "b", "c")})
    manifest = inventory.merge({"frames": []}, frames)
    result = split.make(manifest, tmp_path / "s.json", seed=0)
    assert len({result["frames"][f"{r}/IMG_001"] for r in ("a", "b", "c")}) == 1


def test_roll_names_are_checked(tmp_path):
    import pytest
    from film_dust import inventory
    for bad in ("roll/", "/roll", "a//b", "../x", "a/./b", ""):
        with pytest.raises(SystemExit):
            inventory.check_roll(bad)
    assert inventory.check_roll("E-Hasselblad/2025-06-27") == "E-Hasselblad/2025-06-27"
    with pytest.raises(SystemExit):
        inventory.merge({"frames": [{"id": "Roll/IMG_1"}]}, [{"id": "roll/IMG_1"}])
    assert inventory.merge({"frames": [{"id": "x", "header": None}]}, [{"id": "y", "film_kind": "camera-bw"}])


def test_an_offline_legacy_source_still_blocks_a_same_named_copy(tmp_path, monkeypatch):
    for shoot in ("old", "copy"):
        (tmp_path / shoot).mkdir()
    (tmp_path / "copy" / "IMG_1.CR2").write_bytes(b"photo")
    src = tmp_path / "src"
    (src / "old__IMG_1").mkdir(parents=True)
    np.save(src / "old__IMG_1" / "linear.npy", np.zeros((8, 8, 3), np.float32))
    (src / "old__IMG_1" / "meta.json").write_text(json.dumps({"input": str(tmp_path / "gone" / "IMG_1.CR2")}))
    (src / "sources.json").write_text(json.dumps({"old__IMG_1": "train"}))
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/copy=test"])
    assert list(record) == ["old__IMG_1"]


def test_prepare_redoes_outputs_made_from_another_file(tmp_path, monkeypatch):
    from film_dust import cli, native, registration
    calls = []
    scan = tmp_path / "scan.tif"
    scan.write_bytes(b"scan one")
    from film_dust.inventory import quick_digest

    def fake_canonical(path, out, visible=False, camera=False):
        calls.append(("canonical", str(path)))
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "intensity.npy", np.zeros((4, 4), np.float32))
        (out / "meta.json").write_text(json.dumps({"input": str(path), "camera_gain": None}))
    monkeypatch.setattr(native, "canonical", fake_canonical)
    frame = {"id": "f", "path": str(scan), "digest": quick_digest(scan), "header": {}, "native": {"ok": True},
             "usable_infrared": False}
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"frames": [frame]}))
    run = lambda: cli.data_main(["prepare", "--inventory", str(inv), "--work", str(tmp_path / "w")])
    run()
    run()
    assert len(calls) == 1, "an unchanged frame is not prepared again"
    scan.write_bytes(b"scan two, replaced")
    frame["digest"] = quick_digest(scan)
    inv.write_text(json.dumps({"frames": [frame]}))
    run()
    assert len(calls) == 2, "a replaced file is prepared again"


def test_a_recorded_source_cut_off_mid_write_is_redone_under_its_name(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "IMG_1.CR2").write_bytes(b"photo")
    src = tmp_path / "src"
    (src / "a__IMG_1").mkdir(parents=True)
    for f in ("linear.npy", "meta.json"):
        (src / "a__IMG_1" / f).write_bytes(b"")
    (src / "sources.json").write_text(json.dumps({"a__IMG_1": {"partition": "train", "frame": "IMG_1", "shoot": "a"}}))
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train"])
    assert record["a__IMG_1"]["content"] and synth.is_source(src / "a__IMG_1")


def test_a_failed_refresh_is_never_adopted(tmp_path, monkeypatch):
    import pytest
    from film_dust import cli, native
    from film_dust.inventory import quick_digest
    scan = tmp_path / "scan.tif"
    scan.write_bytes(b"old scan")
    fail = {"now": False}

    def fake_canonical(path, out, visible=False, camera=False):
        if fail["now"]:
            raise RuntimeError("transient")
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "intensity.npy", np.full((4, 4), len(Path(path).read_bytes()), np.float32))
        (out / "meta.json").write_text(json.dumps({"input": str(path), "camera_gain": None}))
    monkeypatch.setattr(native, "canonical", fake_canonical)
    inv = tmp_path / "inv.json"
    frame = lambda: {"id": "f", "path": str(scan), "digest": quick_digest(scan), "header": {}, "native": {"ok": True}}
    run = lambda: cli.data_main(["prepare", "--inventory", str(inv), "--work", str(tmp_path / "w")])
    inv.write_text(json.dumps({"frames": [frame()]}))
    run()
    scan.write_bytes(b"a replacement scan")
    inv.write_text(json.dumps({"frames": [frame()]}))
    fail["now"] = True
    with pytest.raises(RuntimeError):
        run()
    fail["now"] = False
    run()
    assert np.load(tmp_path / "w" / "canonical" / "f" / "intensity.npy")[0, 0] == len(b"a replacement scan")


def test_a_migrated_source_still_blocks_a_same_named_copy_after_its_raw_is_replaced(tmp_path, monkeypatch):
    for shoot in ("old", "copy"):
        (tmp_path / shoot).mkdir()
    (tmp_path / "old" / "IMG_1.CR2").write_bytes(b"photo B now at the old path")
    (tmp_path / "copy" / "IMG_1.CR2").write_bytes(b"photo A")
    src = tmp_path / "src"
    (src / "old__IMG_1").mkdir(parents=True)
    np.save(src / "old__IMG_1" / "linear.npy", np.zeros((8, 8, 3), np.float32))
    (src / "old__IMG_1" / "meta.json").write_text(json.dumps({"input": str(tmp_path / "old" / "IMG_1.CR2")}))
    (src / "sources.json").write_text(json.dumps({"old__IMG_1": "train"}))
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/copy=test"])
    assert list(record) == ["old__IMG_1"]


def test_unstamped_outputs_are_never_adopted(tmp_path, monkeypatch):
    from film_dust import cli, native
    from film_dust.inventory import quick_digest
    calls = []
    scan = tmp_path / "scan.tif"
    scan.write_bytes(b"scan")

    def fake_canonical(path, out, visible=False, camera=False):
        calls.append(path)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "intensity.npy", np.zeros((4, 4), np.float32))
        (out / "meta.json").write_text(json.dumps({"input": str(path), "camera_gain": None}))
    monkeypatch.setattr(native, "canonical", fake_canonical)
    can = tmp_path / "w" / "canonical" / "f"
    fake_canonical(scan, can)  # outputs from an older run, without a stamp
    calls.clear()
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"frames": [{"id": "f", "path": str(scan), "digest": quick_digest(scan),
                                           "header": {}, "native": {"ok": True}}]}))
    cli.data_main(["prepare", "--inventory", str(inv), "--work", str(tmp_path / "w")])
    assert len(calls) == 1


def test_reusing_a_migrated_source_redevelops_it_first(tmp_path, monkeypatch):
    (tmp_path / "old").mkdir()
    (tmp_path / "copy").mkdir()
    (tmp_path / "old" / "IMG_1.CR2").write_bytes(b"photo B, replacing A")
    (tmp_path / "copy" / "IMG_1.CR2").write_bytes(b"photo A")
    src = tmp_path / "src"
    (src / "old__IMG_1").mkdir(parents=True)
    np.save(src / "old__IMG_1" / "linear.npy", np.zeros((8, 8, 3), np.float32))
    (src / "old__IMG_1" / "meta.json").write_text(json.dumps({"input": str(tmp_path / "old" / "IMG_1.CR2")}))
    (src / "sources.json").write_text(json.dumps({"old__IMG_1": "train"}))
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/old=train"])
    assert record["old__IMG_1"]["content_source"] == "developed"
    # It now holds photo B, as recorded; photo A may enter test without leaking.
    linear = np.load(src / "old__IMG_1" / "linear.npy")
    assert linear.shape == (8, 8, 3) and abs(float(linear[0, 0, 0]) - 0.2) < 1e-6
    record = develop(tmp_path, monkeypatch, [f"{tmp_path}/copy=test"])
    assert record["copy__IMG_1"]["partition"] == "test"


def test_a_run_names_its_data_and_keeps_every_checkpoint(tmp_path):
    torch = __import__("pytest").importorskip("torch")
    from film_dust import train
    cfg = synth.SynthConfig(size=64, zero_defect_share=0.0, zero_grain_share=1.0)
    for name, part in (("tr", "train"), ("va", "validation")):
        synth.run(tmp_path / name, 4, 1, cfg, part, [], [])
    (tmp_path / "run.json").write_text(json.dumps({
        "seed": 0, "out": "runs/x", "model": {"base": 4, "depth": 2}, "workers": 0, "crop": 32, "batch": 2,
        "steps": 4, "lr": 1e-3, "data": {"synthetic": ["tr"], "mix": {"synthetic": 1, "ir": 0}},
        "validation": {"synthetic": ["va"], "every": 2, "patience": 5, "select": "dice"}}))
    train.train(tmp_path / "run.json")
    meta = json.loads((tmp_path / "runs/x/run.json").read_text())
    assert meta["data"]["synthetic"]["tr"]["samples"] and meta["data"]["synthetic"]["tr"]["count"] == 4
    assert meta["schedule"] == "cosine"
    assert sorted(p.name for p in (tmp_path / "runs/x/checkpoints").iterdir()) == ["step_000002.pt", "step_000004.pt"]


@needs_native
def test_tensor_healing_matches_file_healing_and_the_benchmark_runs(tmp_path):
    import tifffile
    from film_dust import native, repairbench
    rng = np.random.default_rng(0)
    clean = (0.4 + rng.normal(0, 0.01, (96, 96))).astype(np.float32)
    damaged = clean.copy()
    damaged[40:46, 40:46] *= 0.3
    coverage = np.zeros_like(clean)
    coverage[40:46, 40:46] = 0.7
    # The same pixels as a 16-bit grey SilverFast-declared TIFF, healed by `heal`.
    samples = np.round(damaged * 65535).astype(np.uint16)
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:Silverfast="LSI/" Silverfast:HDRScan="Yes" Silverfast:Gamma="1" '
           'Silverfast:Negative="Yes"/></rdf:RDF></x:xmpmeta>')
    tifffile.imwrite(tmp_path / "scan.tif", samples, software="SilverFast 9.2.9",
                     extratags=[(700, 1, len(xmp), xmp.encode(), True)])
    mask = (coverage > 0).astype(np.uint8)
    np.save(tmp_path / "mask.npy", mask)
    (tmp_path / "film.json").write_text(json.dumps({"rect": [0, 0, 96, 96]}))
    native.run("heal", tmp_path / "scan.tif", "--mask", tmp_path / "mask.npy", "--film-region", tmp_path / "film.json",
               "--out", tmp_path / "file")
    np.save(tmp_path / "x.npy", samples.astype(np.float32) / 65535)
    native.run("heal-tensor", "--input", tmp_path / "x.npy", "--mask", tmp_path / "mask.npy", "--film-region",
               tmp_path / "film.json", "--out", tmp_path / "tensor")
    a = np.load(tmp_path / "file" / "healed.npy")[..., 0]
    b = np.load(tmp_path / "tensor" / "healed.npy")
    assert np.abs(a - b).max() < 1e-6
    assert np.array_equal(np.load(tmp_path / "file" / "repair_mask.npy"), np.load(tmp_path / "tensor" / "repair_mask.npy"))
    np.savez(tmp_path / "s.npz", clean=clean, damaged=damaged, coverage=coverage, label=np.zeros_like(mask))
    report = repairbench.bench([tmp_path / "s.npz"], None, None)
    c = report["conditions"]
    assert c["oracle"]["support_mean_abs_error"] < 0.5 * c["none"]["support_mean_abs_error"]
    assert c["oracle"]["outside_changed_px"] == 0


@needs_native
def test_a_replaced_sample_fails_its_sets_identity(tmp_path):
    import pytest
    from film_dust import train
    synth.run(tmp_path / "s", 3, 1, synth.SynthConfig(size=64), "train", [], None)
    assert train.verify_samples(tmp_path / "s")
    d = dict(np.load(tmp_path / "s" / "000001.npz"))
    d["label"] = np.ones_like(d["label"])
    np.savez_compressed(tmp_path / "s" / "000001.npz", **d)
    with pytest.raises(SystemExit):
        train.verify_samples(tmp_path / "s")


def test_a_moved_region_needs_its_review_again(tmp_path):
    from PIL import Image
    from film_dust import crops
    regions_dir = tmp_path / "work" / "regions" / "validation"
    (regions_dir / "annotations").mkdir(parents=True)
    for frame in ("f", "replacement"):
        (tmp_path / "work" / "canonical" / frame).mkdir(parents=True)
        (tmp_path / "work" / "canonical" / frame / "prepared.json").write_text(json.dumps({"sha256": frame}))
    region = {"id": "f-random", "frame": "f", "x": 0, "y": 0, "size": 16, "stratum": "random"}
    (regions_dir / "regions.json").write_text(json.dumps({"regions": [region]}))
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(regions_dir / "annotations" / "f-random.label.png")
    crops.mark_reviewed(regions_dir, ["f-random"], "tester")
    assert crops.review_status(regions_dir, [region])["f-random"] == "reviewed"
    moved = {**region, "x": 100, "y": 200, "frame": "replacement"}
    assert crops.review_status(regions_dir, [moved])["f-random"] == "changed"


@needs_native
def test_grain_is_measured_where_repairs_wrote_and_not_for_refusals(tmp_path):
    from film_dust import repairbench
    rng = np.random.default_rng(0)
    clean = (0.4 * np.exp(rng.normal(0, 0.05, (96, 96)))).astype(np.float64)
    support = np.zeros((96, 96), bool)
    support[40:46, 40:46] = True
    requested = np.zeros_like(support)
    requested[36:50, 36:50] = True
    damaged = clean.copy()
    damaged[support] *= 0.3
    flat = damaged.copy()
    flat[requested] = 0.4                      # a repair that wipes out the grain
    m = repairbench.measure(clean, damaged, flat, support, requested)
    assert m["grain_ratio"] < 0.2
    assert "grain_ratio" not in repairbench.measure(clean, damaged, damaged, support, requested, refused=True)


def test_a_rebuilt_library_refreshes_the_defect_model(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()

    def write(width):
        mask = np.ones((1, width), np.float32)
        from film_dust import exemplars
        np.savez(lib / "S.npz", S_1=mask)
        (lib / "manifest.json").write_text(json.dumps({"scans": {"S": {"partition": "train", "size": [2000, 1400]}},
                                                       "exemplars": [{"id": "S#1", "scan": "S", "class": "Long hair",
                                                                      "partition": "train", "bbox": [0, 0, width, 1],
                                                                      "mask_sha256": exemplars.mask_digest(mask)}]}))
    write(12)
    cfg = synth.SynthConfig(exemplar_library=str(lib), exemplar_share=0.7)
    small = synth.defect_model(cfg).max_exemplar_px
    write(1000)
    assert synth.defect_model(cfg).max_exemplar_px > 900 > small


def test_validation_sets_outside_the_config_folder_are_reported(tmp_path):
    torch = __import__("pytest").importorskip("torch")
    from film_dust import train
    cfg = synth.SynthConfig(size=64, zero_defect_share=0.0, zero_grain_share=1.0)
    data = tmp_path / "data"
    for name, part in (("tr", "train"), ("va", "validation"), ("vb", "validation")):
        synth.run(data / name, 2, 1, cfg, part, [], None)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "run.json").write_text(json.dumps({
        "seed": 0, "out": "runs/x", "model": {"base": 4, "depth": 2}, "workers": 0, "crop": 32, "batch": 2,
        "steps": 2, "lr": 1e-3, "data": {"synthetic": [str(data / "tr")], "mix": {"synthetic": 1, "ir": 0}},
        "validation": {"synthetic": [str(data / "va"), str(data / "vb")], "every": 2, "patience": None, "select": "dice"}}))
    summary = train.train(tmp_path / "configs" / "run.json")
    assert set(summary["history"][0]["strata"]) == {str(data / "va"), str(data / "vb")}


def test_broad_control_and_treatment_pair_outside_the_broad_defects(tmp_path):
    from dataclasses import replace
    base = synth.SynthConfig(size=96, zero_defect_share=0.0, defect_scale=(0.35, 0.35))
    plain = synth.generate(3, 7, base, [], None, "train")
    control = synth.generate(3, 7, replace(base, broad_density=0.0), [], None, "train")
    treated = synth.generate(3, 7, replace(base, broad_density=0.2), [], None, "train")
    assert np.array_equal(plain["clean"], synth.generate(3, 7, base, [], None, "train")["clean"])
    assert np.array_equal(control["clean"], treated["clean"])
    broad = [d for d in treated["meta"]["defects"] if d["family"] == "broad"]
    assert broad and not any(d["family"] == "broad" for d in control["meta"]["defects"])
    ordinary = lambda s: [d for d in s["meta"]["defects"] if d["family"] != "broad"]
    assert ordinary(control) == ordinary(treated)


@pytest.mark.parametrize("flag", [["--broad-density", "-0.1"], ["--broad-density", "nan"],
                                  ["--soft-share", "1.5"], ["--soft-share", "inf"],
                                  ["--soft-defocus-mm", "-0.1", "-0.01"], ["--soft-defocus-mm", "0.1", "0.01"]])
def test_nonsense_synthesis_settings_are_refused_before_writing(tmp_path, flag):
    from film_dust.cli import data_main
    with pytest.raises(SystemExit):
        data_main(["synthesize", "--out", str(tmp_path / "s"), "--partition", "train", "--count", "1", "--size", "64", *flag])
    assert not (tmp_path / "s").exists()


def test_zero_valued_broad_and_soft_settings_are_accepted(tmp_path):
    from film_dust.cli import data_main
    data_main(["synthesize", "--out", str(tmp_path / "s"), "--partition", "train", "--count", "1", "--size", "64",
               "--broad-density", "0", "--soft-share", "0", "--soft-defocus-mm", "0", "0"])
    cfg = json.loads((tmp_path / "s" / "config.json").read_text())
    assert cfg["config"]["broad_density"] == 0.0 and cfg["defect_model"]["broad_density"] == 0.0


def test_damage_left_outside_a_tight_request_is_measured():
    from film_dust import repairbench
    clean = np.full((64, 64), 0.5)
    damaged = clean.copy()
    damaged[20:40, 20:40] = 0.45                 # halo
    damaged[27:33, 27:33] = 0.1                  # core
    support = np.zeros((64, 64), bool)
    support[27:33, 27:33] = True
    healed = damaged.copy()
    healed[support] = 0.5                        # the core repaired, the halo left
    m = repairbench.measure(clean, damaged, healed, support, support)
    assert m["extent_px"] == 400 and m["extent_left_px"] == 364
    assert abs(m["extent_left_abs_error"] / 364 - 0.05) < 1e-9


def test_a_perfect_halo_repair_is_not_a_false_repair():
    from film_dust import defects, repairbench
    m = defects.DefectModel(broad_density=0.0)
    blob = {"family": "broad", "class": "Broad blob", "x": 128.0, "y": 128.0, "opacity": 0.9, "defocus_px": 0.25 * 60,
            "size_mm": 0.8, "angle": 0.0, "flip": False, "scale_jitter": 1.0, "soft": True}
    a, _ = defects.render([blob], 256, 60.0, m, None, lambda k: np.random.default_rng(0))
    clean = np.full(a.shape, 0.5)
    damaged = clean * (1 - a)
    r = repairbench.measure(clean, damaged, clean, a > 0.02, a > 0.01)
    assert r["extent_left_px"] == 0 and r["false_px"] == 0 and r["false_components"] == 0


def test_generation_validates_even_with_a_warm_model_cache():
    from dataclasses import replace
    base = synth.SynthConfig(size=96, zero_defect_share=0)
    synth.defect_model(base)
    for bad in (replace(base, zero_defect_share=-0.1), replace(base, zero_grain_share=float("nan"))):
        with pytest.raises(SystemExit):
            synth.generate(0, 0, bad, [], None, "train")


def _m(recall, precision, pos, gfp=100.0, clean=1.0):
    dice = 2 * recall * precision / max(recall + precision, 1e-12)
    tp = round(recall * pos)
    fp = round(tp / precision - tp) if precision > 0 else round(gfp * clean)
    return {"recall": recall, "precision": precision, "dice": dice, "positive_px": pos,
            "grain_fp_per_mp": gfp, "clean_megapixels": clean,
            "counts": {"tp": tp, "fp": fp, "fn": pos - tp, "fp_clean": 0, "clean_px": 0}}


def test_macro_selection_counts_each_primary_set_once():
    from film_dust import train
    metrics = {"strata": {"a": _m(0.8, 0.8, 1000), "b": _m(0.6, 0.6, 1000), "stress": _m(0.95, 0.95, 50000),
                          "grain": _m(0, 0, 0)}}
    assert abs(train.selection_score(metrics, ["a", "b", "grain"], "macro") - 0.7) < 1e-9
    # Pooled over primary sets only: the crowded stress set doesn't enter.
    assert abs(train.selection_score(metrics, ["a", "b"], "dice") - 0.7) < 1e-9


def test_per_set_guards_catch_a_regression_the_pooled_score_hides():
    from film_dust import train
    base = {**_m(0.7, 0.8, 3000), "strata": {"a": _m(0.7, 0.8, 1000), "stress": _m(0.2, 0.9, 2000),
                                             "grain": _m(0, 0, 0, gfp=400.0)}}
    now = {**_m(0.8, 0.8, 3000), "strata": {"a": _m(0.7, 0.6, 1000), "stress": _m(0.9, 0.9, 2000),
                                            "grain": _m(0, 0, 0, gfp=900.0)}}
    guard = {"recall_drop": 0.05, "per_set": {"recall_drop": 0.05, "precision_drop": 0.05, "grain_fp_factor": 1.25}}
    fails = train.guard_failures(now, base, guard)
    assert "a precision" in fails and "grain grain false positives" in fails
    assert not train.guard_failures(now, base, {"recall_drop": 0.05})       # the pooled guard alone passes it
    assert train.guard_failures(now, None, guard) == []                    # no initial model: nothing to compare


def test_a_fine_tune_must_state_its_guard(tmp_path):
    torch = pytest.importorskip("torch")
    from film_dust import train
    from film_dust.model import build
    cfg = synth.SynthConfig(size=64, zero_defect_share=0.0)
    synth.run(tmp_path / "tr", 2, 1, cfg, "train", [], None)
    synth.run(tmp_path / "va", 2, 1, cfg, "validation", [], None)
    torch.save({"model": build({"base": 4, "depth": 2}).state_dict(), "meta": {}}, tmp_path / "init.pt")
    run = {"seed": 0, "out": "runs/x", "model": {"base": 4, "depth": 2}, "workers": 0, "crop": 32, "batch": 2,
           "steps": 2, "lr": 1e-3, "init": "init.pt", "data": {"synthetic": ["tr"], "mix": {"synthetic": 1, "ir": 0}},
           "validation": {"synthetic": ["va"], "every": 2, "patience": None, "select": "macro"}}
    (tmp_path / "run.json").write_text(json.dumps(run))
    with pytest.raises(SystemExit):
        train.train(tmp_path / "run.json")
    run["validation"]["guard"] = None
    (tmp_path / "run.json").write_text(json.dumps(run))
    summary = train.train(tmp_path / "run.json")
    assert summary["history"][-1]["guard_passed"] and "selection_score" in summary["history"][-1]


def test_a_faithful_refill_is_not_charged_like_a_left_tail():
    from film_dust import repairbench
    rng = np.random.default_rng(0)
    clean = 0.5 * np.exp(rng.normal(0, 0.05, (128, 128)))
    coverage = np.zeros((128, 128))
    coverage[50:78, 50:78] = 0.1                 # faint tail
    coverage[58:70, 58:70] = 0.9                 # core
    damaged = clean * (1 - coverage)
    support = coverage > 0.02
    refill = damaged.copy()
    refill[support] = 0.5 * np.exp(rng.normal(0, 0.05, int(support.sum())))   # other grain, right level
    core_only = damaged.copy()
    core = coverage >= 0.25
    core_only[core] = refill[core]               # the tail left as it was
    a = repairbench.measure(clean, damaged, refill, support, support, coverage=coverage)
    b = repairbench.measure(clean, damaged, core_only, support, support, coverage=coverage)
    # Pixel error can prefer leaving the tail; the low-frequency error doesn't.
    assert a["tail_lowfreq_abs_error"] < b["tail_lowfreq_abs_error"]
    assert a["core_px"] == 144 and a["tail_px"] == 28 * 28 - 144


def test_a_review_without_its_source_stamp_is_unbound(tmp_path):
    from PIL import Image
    from film_dust import crops
    regions_dir = tmp_path / "work" / "regions" / "validation"
    (regions_dir / "annotations").mkdir(parents=True)
    region = {"id": "f-random", "frame": "f", "x": 0, "y": 0, "size": 16, "stratum": "random"}
    (regions_dir / "regions.json").write_text(json.dumps({"regions": [region]}))
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(regions_dir / "annotations" / "f-random.label.png")
    with pytest.raises(SystemExit):
        crops.mark_reviewed(regions_dir, ["f-random"], "tester")          # nothing to bind it to
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "f").mkdir(parents=True)
    (elsewhere / "f" / "prepared.json").write_text('{"sha256": "x"}')
    crops.mark_reviewed(regions_dir, ["f-random"], "tester", canonical_root=elsewhere)
    assert crops.review_status(regions_dir, [region], canonical_root=elsewhere)["f-random"] == "reviewed"
    assert crops.review_status(regions_dir, [region])["f-random"] == "unbound"



def test_every_selection_metric_pools_primary_counts_only():
    from film_dust import train
    metrics = {"strata": {"a": {**_m(1.0, 1.0, 100), "counts": {"tp": 100, "fp": 0, "fn": 0, "fp_clean": 0, "clean_px": 0}},
                          "grain": {**_m(0, 0, 0), "counts": {"tp": 0, "fp": 900, "fn": 0, "fp_clean": 900, "clean_px": 1000}},
                          "stress": {**_m(0.5, 0.1, 1000), "counts": {"tp": 500, "fp": 4500, "fn": 500, "fp_clean": 0, "clean_px": 0}}}}
    assert abs(train.selection_score(metrics, ["a", "grain"], "dice") - 200 / 1100) < 1e-9   # grain's false positives count
    assert train.selection_score(metrics, ["a"], "recall") == 1.0                             # stress excluded
    assert train.selection_score(metrics, ["a"], "precision") == 1.0
