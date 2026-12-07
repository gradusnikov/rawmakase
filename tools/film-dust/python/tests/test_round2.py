"""Silver B&W rolls, stratified splits, grain statistics and developed sources."""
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


def test_an_unrecorded_folder_is_reused_only_for_its_own_raw(tmp_path, monkeypatch):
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
    with pytest.raises(SystemExit):
        develop(tmp_path, monkeypatch, [f"{tmp_path}/a=train"])
    assert synth_module.source_partition(tmp_path / "src" / "a__summer__IMG_1") is None


def test_training_samples_are_reproducible_per_worker():
    torch = __import__("pytest").importorskip("torch")
    from film_dust import train

    class Source:
        def sample(self, rng, crop):
            x = rng.random((crop, crop)).astype(np.float32)
            return x, (x > 0.5).astype(np.uint8)
    make = lambda: train.Samples({"s": Source()}, ["s"], np.array([1.0]), 7, 16, None)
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
