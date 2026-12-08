import numpy as np
from scipy import ndimage

from conftest import needs_native
from film_dust import LABEL_DEFECT, LABEL_IGNORE, synth


def cfg(**kw):
    return synth.SynthConfig(size=128, **kw)


@needs_native
def test_generation_is_deterministic_and_grain_is_shared():
    c = cfg(zero_defect_share=0.0, zero_grain_share=0.0)
    a = synth.generate(4, 11, c, [], [], "train")
    b = synth.generate(4, 11, c, [], [], "train")
    for k in ("clean", "damaged", "coverage", "label"):
        assert np.array_equal(a[k], b[k])
    assert a["meta"]["grain"]["amount"] > 0
    # Away from any defect's blurred reach both branches are identical: one grain, one noise draw.
    far = ~ndimage.binary_dilation(a["coverage"] > 0, iterations=4)
    assert np.array_equal(a["clean"][far], a["damaged"][far])
    # Defect labels only where there is coverage.
    assert (a["coverage"][a["label"] == LABEL_DEFECT] >= c.coverage_positive).all()


@needs_native
def test_grain_only_samples_have_no_defects():
    c = cfg(zero_defect_share=1.0, zero_grain_share=0.0)
    for i in range(4):
        s = synth.generate(i, 2, c, [], [], "train")
        assert not s["meta"]["defects"]
        assert not (s["label"] == LABEL_DEFECT).any()
        assert not (s["label"] == LABEL_IGNORE).any()
        assert np.array_equal(s["clean"], s["damaged"])


def test_partitions_are_stable_and_disjoint():
    names = [f"src{i}" for i in range(200)]
    parts = [synth.partition_of(n) for n in names]
    assert parts == [synth.partition_of(n) for n in names]
    assert {"train", "validation", "test"} == set(parts)


@needs_native
def test_the_same_seed_gives_different_samples_in_each_partition():
    c = cfg(zero_defect_share=0.0)
    samples = [synth.generate(0, 0, c, [], [], p) for p in ("train", "validation", "test")]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not np.array_equal(samples[i]["damaged"], samples[j]["damaged"])


def test_the_context_margin_makes_the_crop_independent_of_the_canvas_edge():
    c = cfg()
    m = synth.context_margin(c)
    rng = np.random.default_rng(0)
    big = rng.random((c.size + 4 * m, c.size + 4 * m)) * 0.5 + 0.2
    z = rng.normal(size=big.shape)
    inner = lambda a, k: a[k:k + c.size, k:k + c.size]
    # Scan and label a canvas with the margin, and a larger one: the centre crops agree.
    def run(k):
        window = (slice(2 * m - k, 2 * m + c.size + k),) * 2
        field, zz = big[window], z[window]
        clean = synth.scan(field, c.blur_sigma[1], zz, 1e-6, 1e-8)
        damaged = synth.scan(field * 0.9, c.blur_sigma[1], zz, 1e-6, 1e-8)
        cov = np.full(field.shape, 0.1, np.float32)
        return inner(clean, k), inner(synth.labels_from(clean, damaged, cov, c), k)
    a, la = run(m)
    b, lb = run(2 * m)
    assert np.abs(a - b).max() < 2e-5
    assert np.array_equal(la, lb)


@needs_native
def test_samples_keep_their_size_with_context():
    s = synth.generate(0, 0, cfg(zero_defect_share=0.0), [], [], "train")
    assert s["clean"].shape == s["label"].shape == s["coverage"].shape == (128, 128)
    assert s["meta"]["context"] == synth.context_margin(cfg())


def test_a_visible_defocused_speck_is_a_defect_not_ignored():
    c = cfg()
    rng = np.random.default_rng(0)
    clean = (0.4 + rng.normal(0, 0.002, (128, 128))).astype(np.float32)
    att = np.zeros((128, 128))
    att[60:68, 60:68] = 0.6
    coverage = ndimage.gaussian_filter(att, 6)          # strongly defocused: peak far below 0.25
    assert coverage.max() < 0.25
    damaged = (clean * (1 - coverage)).astype(np.float32)
    label = synth.labels_from(clean, damaged, coverage.astype(np.float32), c)
    assert label[64, 64] == LABEL_DEFECT


def _source(tmp_path, clipped_blobs):
    d = tmp_path / "shoot__frame"
    d.mkdir()
    rng = np.random.default_rng(0)
    lin = (0.2 + 0.05 * rng.random((300, 300, 3))).astype(np.float32)
    clipped = np.zeros((300, 300), bool)
    for (y, x, r) in clipped_blobs:
        yy, xx = np.mgrid[:300, :300]
        disc = np.hypot(yy - y, xx - x) <= r
        clipped |= disc
        lin[disc] = 1.0
    np.save(d / "linear.npy", lin)
    np.save(d / "clipped.npy", clipped)
    return d


def test_small_clipped_highlights_are_accepted_only_when_asked(tmp_path):
    from dataclasses import replace
    import pytest
    src = _source(tmp_path, [(60, 60, 2), (220, 220, 40)])     # a catchlight and a big blown sky
    base = synth.SynthConfig()
    assert not synth.acceptable(np.load(src / "clipped.npy")[40:100, 40:100], base)
    small = replace(base, clipped_highlights="small")
    assert synth.acceptable(np.load(src / "clipped.npy")[40:100, 40:100], small)
    assert not synth.acceptable(np.load(src / "clipped.npy")[180:260, 180:260], small)   # too big
    centres = synth.small_highlights(src, small.max_clipped_cluster)
    assert len(centres) == 1 and abs(centres[0][0] - 60) <= 1
    with pytest.raises(SystemExit):
        synth.validate(replace(base, highlight_share=0.5))      # needs "small"


def test_a_highlight_crop_keeps_its_highlight_inside_the_margin(tmp_path):
    from dataclasses import replace
    src = _source(tmp_path, [(20, 280, 2)])                      # near the source's corner
    cfg = replace(synth.SynthConfig(), clipped_highlights="small")
    for k in range(20):
        got = synth.load_highlight(src, np.random.default_rng(k), 128, cfg, 30)
        if got is None:
            continue
        scene, (y, x) = got
        assert 30 <= y < 98 and 30 <= x < 98
        assert scene[y, x] >= np.percentile(scene, 99.9)


@needs_native
def test_highlight_samples_are_strict_and_recorded(tmp_path, monkeypatch):
    from dataclasses import replace
    import pytest
    from film_dust import synth as s
    good = _source(tmp_path, [(150, 150, 2)])
    plain = tmp_path / "plain__frame"
    plain.mkdir()
    np.save(plain / "linear.npy", np.full((300, 300, 3), 0.3, np.float32))
    np.save(plain / "clipped.npy", np.zeros((300, 300), bool))
    cfg = replace(s.SynthConfig(size=96, zero_defect_share=1.0), clipped_highlights="small", highlight_share=1.0)
    for i in range(4):
        out = s.generate(i, 3, cfg, [plain, good], None, "train")
        y, x = out["meta"]["highlight"]
        assert out["meta"]["source"] == good.name and 0 <= y < 96 and 0 <= x < 96
    with pytest.raises(RuntimeError):
        s.generate(0, 3, cfg, [plain], None, "train")             # none can be had: refuse, don't fall back


def test_the_default_rule_is_unchanged(tmp_path):
    src = _source(tmp_path, [(150, 150, 3)])
    for k in range(5):
        a = synth.load_source(src, np.random.default_rng(k), 64)
        b = synth.load_source(src, np.random.default_rng(k), 64, synth.SynthConfig())
        assert (a is None and b is None) or np.array_equal(a, b)


@needs_native
def test_a_nonconvex_highlight_is_kept_not_just_its_centre(tmp_path):
    import pytest
    from dataclasses import replace
    from film_dust import synth as s

    def source(name, top):
        d = tmp_path / name
        d.mkdir()
        lin = np.full((640, 640, 3), 0.1, np.float32)
        clipped = np.zeros((640, 640), bool)
        clipped[top:top + 4, top:top + 45] = True
        clipped[top:top + 45, top:top + 4] = True          # an L: its centre of mass lies outside it
        lin[clipped] = 1.0
        np.save(d / "linear.npy", lin)
        np.save(d / "clipped.npy", clipped)
        return d, clipped

    cfg = replace(s.SynthConfig(size=512, zero_defect_share=1.0, zero_grain_share=1.0), clipped_highlights="small",
                  highlight_share=1.0)
    corner, clipped = source("shoot__corner", 20)
    (y, x), = s.small_highlights(corner, 400)
    assert clipped[y, x]                                    # an anchor on the highlight itself
    with pytest.raises(RuntimeError):                       # it can't lie inside the kept part: refused
        s.generate(0, 71, cfg, [corner], None, "validation")
    inner, _ = source("shoot__inner", 100)
    out = s.generate(0, 71, cfg, [inner], None, "validation")
    hy, hx = out["meta"]["highlight"]
    # In the kept sample: dense on the negative, so among its lowest transmissions.
    assert out["clean"][hy, hx] <= np.percentile(out["clean"], 0.5)
