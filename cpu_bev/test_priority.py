import pytest
from .data import ROOT
import numpy as np
from .priority import polar, boundary, camera
from .data import rows, roles


def test_first_return():
    a = np.zeros((188, 126), "f4")
    a[20:24] = 1
    m = np.zeros_like(a, bool)
    m[10, 63] = m[30, 63] = True
    z = polar(a, m)
    assert z[0, 0] < 0 < z[1, 0]
    assert np.all(np.isfinite(z))
    m[21, 63] = True
    assert list(np.sign(boundary(a, m)[:, 0])) == [-1, 1, -1]


@pytest.mark.skipif(
    not (ROOT / "autonomy_yandex_dataset_val/info.csv").exists(),
    reason="Requires the competition camera calibration files",
)
def test_camera_priority():
    v = rows("val")
    row = v[roles(rows("train"), v).index("select")]
    m = np.ones((188, 126), bool)
    auto = camera(row, m)
    far = camera(row, m, True)
    assert np.all(np.isfinite(far))
    assert np.any(far[:, 0] == 1)
    assert np.all((auto[:, 0] == far[:, 0]) | (far[:, 0] == 1))
    assert np.array_equal(far[:, 0] == -1, far[:, 1] == 0)
    np.testing.assert_equal(far[:, 1], auto[:, 1])
    assert np.all(far[:, 2] <= auto[:, 2])
