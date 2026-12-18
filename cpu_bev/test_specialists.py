import numpy as np
from .specialists import components
from .divergence import compare


def test_component_membership():
    a = np.zeros((8, 9), "f4")
    a[1:4, 2:4] = 0.8
    m = np.ones_like(a, bool)
    x = components(a, m).reshape(8, 9, 12)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[1, 2, :4], [np.log(7), 1, 0.8, 2 / 3], rtol=1e-5)
    assert not x[0, 0, :4].any()
    assert not x[1, 2, 4:8].any()
    np.testing.assert_allclose(x[1, 2, 8:], x[1, 2, :4])


def test_disagreement():
    a = np.full((1, 188, 126), 0.3, "f4")
    b = a + 0.1
    b[:, :, 0] = 0.3
    a[:, :, 0] = 0.05
    for r in compare(a, b, [0]).values():
        assert r["flip"] == 1
        assert abs(r["bias"] - 0.1) < 1e-5


def test_batches():
    from .specialists import batches

    class Demo:
        def predict_proba(self, x):
            return np.column_stack([1 - x.sum(1), x.sum(1)])

    x = np.arange(10).reshape(5, 2) * 0.01
    y = x[:, :1]
    np.testing.assert_equal(batches(Demo(), x, y, 2), np.column_stack([x, y]).sum(1))
    np.testing.assert_equal(batches(Demo(), x, step=3), x.sum(1))
