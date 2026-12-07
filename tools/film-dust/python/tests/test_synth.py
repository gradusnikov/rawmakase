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
