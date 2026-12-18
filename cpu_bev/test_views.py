import numpy as np
from .followup import radial, depth
from .views import sample, cached
from . import views


def test_radial():
    a = np.full((188, 126), 0.35, "f4")
    slope, bins = radial(a)
    assert set(np.unique(bins)) == {0, 1, 2, 3}
    assert np.all(slope == 0)
    assert np.all(depth([0], {0: a}, {0: np.zeros_like(a)}) == 0)
    a[:, 0] = 0.6
    assert np.all(depth([0], {0: a}, {0: np.full_like(a, 255)}) == 0)


def test_no_projection():
    a = np.zeros((188, 126), "f4")
    m = a == 1
    m[3, 65] = True
    assert np.array_equal(sample({}, a, m, np.full((1, 6), -1)), np.zeros((1, 13)))


def test_feature_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(views, "OUT", tmp_path)
    (tmp_path / "views").mkdir()
    data = np.arange(39).reshape(3, 13)
    mask = np.array([[False, True], [True, True]])
    np.savez(tmp_path / "views/2.npz", mask=mask, data=data)
    mask[1, 0] = False
    for mode, cols in [
        ("origin", slice(0, 5)),
        ("photo", slice(5, None)),
        ("photo_origin", slice(None)),
    ]:
        np.testing.assert_array_equal(cached(2, mask, mode), data[[0, 2], cols])
