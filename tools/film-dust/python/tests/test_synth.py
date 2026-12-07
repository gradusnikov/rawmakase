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
