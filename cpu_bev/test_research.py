import numpy as np
from . import research


def test_ray_geometry():
    a = np.broadcast_to(np.arange(188, dtype="f4")[:, None], (188, 126)).copy()
    angle, distance, peak, mean, *samples = research.ray_features(a)
    np.testing.assert_allclose(angle, angle[:, ::-1])
    np.testing.assert_allclose(distance, distance[:, ::-1])
    assert mean[50, 62] < peak[50, 62] < 50 < samples[-1][50, 62]
    for f in samples:
        assert np.isfinite(f).all() and f.shape == a.shape


def test_transfer_support(monkeypatch):
    monkeypatch.setattr(research, "gt", lambda x: x)
    a = np.full((188, 126), 255, dtype="u1")
    a[3, :] = 1
    p = {0: np.full(a.shape, 0.3, dtype="f4")}
    r = dict(i=0, j=0, photo=0.5, corr=0.8, support=30, n=40, yaw=0, x=0, y=0)
    q, n = research.places(p, [a], [r], "relax")
    assert n == 1
    np.testing.assert_array_equal(q[0][a == 255], p[0][a == 255])
    np.testing.assert_allclose(q[0][3], 0.3 + 0.28 * 0.7)
    b = a.copy()
    b[3] = 0
    q, n = research.places(p, [a, b], [r, dict(r, j=1)], "multi")
    np.testing.assert_allclose(q[0][3], 0.3 + 0.28 * 0.2)
