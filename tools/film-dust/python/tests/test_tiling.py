import numpy as np

from film_dust import tiling


def test_positions_and_mirror_match_the_native_rules():
    assert tiling.positions(10, 64, 16) == [0]
    assert tiling.positions(65, 64, 16) == [0, 1]
    assert tiling.positions(200, 64, 16) == [0, 48, 96, 136]
    assert list(tiling.mirror(np.arange(9), 4)) == [0, 1, 2, 3, 2, 1, 0, 1, 2]


def test_identity_blends_back_at_odd_sizes():
    rng = np.random.default_rng(0)
    for h, w in [(97, 131), (9, 17), (1, 1), (129, 65)]:
        img = rng.random((h, w)).astype(np.float32)
        out = tiling.run_frame(lambda t: t, img, 64, 16)
        assert np.allclose(out, img, atol=1e-6)
