"""Silver B&W rolls, stratified splits, grain statistics and developed sources."""
import json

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
    (tmp_path / "sources.json").write_text(json.dumps({"shootA__1": "validation", "shootB__2": "test"}))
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
    clipped[:, :64] = 1
    np.save(d / "clipped.npy", clipped)
    crop = synth.load_source(d, np.random.default_rng(0), 64)
    assert crop.shape == (64, 64) and crop.max() < 2
