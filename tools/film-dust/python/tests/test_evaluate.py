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
