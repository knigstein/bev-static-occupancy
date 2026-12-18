import numpy as np
from .error_regions import regions
from .revisit import bundle


def test_regions():
    a = np.zeros((9, 11), dtype="u1")
    a[:, 5:] = 1
    a[:2, :] = 255
    r = regions(a)
    np.testing.assert_array_equal(sum(x.astype(int) for x in r.values()), a != 255)
    assert r["boundary"][3, 4] and r["boundary"][3, 5]
    assert r["sparse"][-1, 0] and r["homogeneous"][5, 2]
    assert r["boundary"].sum() == 14


def test_reject_sparse():
    assert bundle({}, {}, "", np.zeros((7, 2)), np.zeros((7, 2))) is None
