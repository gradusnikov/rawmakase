import numpy as np

from film_dust import evaluate


def region():
    a = np.zeros((64, 64), np.uint8)
    a[20:23, 20:23] = 1        # a defect
    a[40:42, 40:42] = 1        # a defect that will be missed
    a[30:34, 50:54] = 2        # ignored
    return a


def test_one_to_one_matching_with_halo_and_ignore():
    a = region()
    c = np.zeros((64, 64), np.float32)
    c[21:24, 21:24] = 0.9      # found, one pixel off
    c[10:12, 10:12] = 0.9      # a false detection
    c[31:33, 51:53] = 0.9      # inside ignore: not counted
    c[0:3, 30:33] = 0.9        # in the halo: not counted
    r = evaluate.score_region(a, c, 0.5, halo=4, tolerance=3)
    assert (r["defects"], r["found"], r["false"]) == (2, 1, 1)


def test_one_prediction_matches_one_defect():
    a = np.zeros((64, 64), np.uint8)
    a[20:22, 20:22] = 1
    a[20:22, 25:27] = 1
    c = np.zeros((64, 64), np.float32)
    c[20:22, 22:24] = 0.9      # between both, within tolerance of each
    r = evaluate.score_region(a, c, 0.5, halo=4, tolerance=3)
    assert r["found"] == 1 and r["false"] == 0


def test_evaluation_counts_only_reviewed_regions(tmp_path):
    import json
    import pytest
    from PIL import Image
    from film_dust import crops
    regions_dir = tmp_path / "work" / "regions" / "validation"
    (regions_dir / "annotations").mkdir(parents=True)
    (tmp_path / "work" / "canonical" / "f").mkdir(parents=True)
    (tmp_path / "work" / "canonical" / "f" / "prepared.json").write_text('{"sha256": "x"}')
    regions = [{"id": f"f-{i}", "frame": "f", "x": 0, "y": 0, "size": 16, "stratum": "random"} for i in range(3)]
    (regions_dir / "regions.json").write_text(json.dumps({"regions": regions}))
    for r in regions:
        Image.fromarray(np.zeros((16, 16), np.uint8)).save(regions_dir / "annotations" / f"{r['id']}.label.png")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"groups": {"g": {"frames": ["f"]}}, "frames": {"f": "validation"}}))
    preds = tmp_path / "pred" / "f"
    preds.mkdir(parents=True)
    np.save(preds / "confidence.npy", np.zeros((16, 16), np.float32))
    run = lambda partial=False: evaluate.evaluate(regions_dir / "regions.json", regions_dir / "annotations", split,
                                                  tmp_path / "pred", None, 0.5, 2, 3, partial)
    with pytest.raises(SystemExit):
        run()  # untouched templates are not clean film until reviewed
    crops.mark_reviewed(regions_dir, ["f-0"], "tester")
    report = run(partial=True)
    assert report["coverage"]["reviewed"] == 1 and report["overall"]["regions"] == 1
    # Editing a reviewed label makes it unreviewed again.
    Image.fromarray(np.ones((16, 16), np.uint8)).save(regions_dir / "annotations" / "f-0.label.png")
    assert crops.review_status(regions_dir, regions)["f-0"] == "changed"
    Image.fromarray(np.full((16, 16), 7, np.uint8)).save(regions_dir / "annotations" / "f-1.label.png")
    with pytest.raises(SystemExit):
        crops.mark_reviewed(regions_dir, ["f-1"], "tester")


def test_a_defect_ringed_by_ignored_pixels_can_still_be_found():
    a = np.zeros((64, 64), np.uint8)
    a[28:36, 28:36] = 2          # the ring an IR label puts round a defect
    a[30:34, 30:34] = 1
    c = np.zeros((64, 64), np.float32)
    c[29:35, 29:35] = 0.9        # covers the defect and spills into its ring
    r = evaluate.score_region(a, c, 0.5, halo=4, tolerance=3)
    assert (r["defects"], r["found"], r["false"]) == (1, 1, 0)


def test_an_unbound_review_is_reported_not_silently_dropped(tmp_path):
    import json
    from PIL import Image
    from film_dust import crops
    regions_dir = tmp_path / "work" / "regions" / "validation"
    (regions_dir / "annotations").mkdir(parents=True)
    stamp = tmp_path / "work" / "canonical" / "f" / "prepared.json"
    stamp.parent.mkdir(parents=True)
    stamp.write_text('{"sha256": "x"}')
    regions = [{"id": "f-0", "frame": "f", "x": 0, "y": 0, "size": 16, "stratum": "random"}]
    (regions_dir / "regions.json").write_text(json.dumps({"regions": regions}))
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(regions_dir / "annotations" / "f-0.label.png")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"groups": {"g": {"frames": ["f"]}}, "frames": {"f": "validation"}}))
    (tmp_path / "pred" / "f").mkdir(parents=True)
    np.save(tmp_path / "pred" / "f" / "confidence.npy", np.zeros((16, 16), np.float32))
    crops.mark_reviewed(regions_dir, ["f-0"], "tester")
    stamp.unlink()
    report = evaluate.evaluate(regions_dir / "regions.json", regions_dir / "annotations", split,
                               tmp_path / "pred", None, 0.5, 2, 3, True)
    assert report["coverage"]["unbound"] == 1 and report["not_scored"]["unbound"] == ["f-0"]
