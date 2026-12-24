"""Offline geometry and gradient checks with synthetic inputs."""

import pytest
import torch
from research.ray_pyramid import RayPyramid, criterion


def test_camera_order_and_missing_support():
    torch.manual_seed(68)
    model = RayPyramid().eval()
    tokens = torch.randint(-127, 128, (1, 4, 24, 48, 96), dtype=torch.int8)
    projection = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.5], [1.0, 0.0, 0.0, 0.0]]
    ).repeat(1, 4, 1, 1)
    projection[0, 1, 0, 0] = 0.5
    projection[0, 2, 0, 0] = -0.5
    projection[0, 3] = 0.0
    with torch.no_grad():
        y, m = model(tokens, projection)
        assert y.shape == (1, 2, 188, 126) and m.shape == (1, 1, 188, 126)
        assert m.any() and not m.all()
        y2, m2 = model(tokens.flip(1), projection.flip(1))
        torch.testing.assert_close(y, y2, atol=1e-5, rtol=1e-5)
        assert torch.equal(m, m2)
        z, s = model(tokens, projection * 0)
        assert not s.any() and torch.isfinite(z).all()
        assert criterion(z, s, torch.zeros(1, 188, 126)).item() == 0
        with pytest.raises(ValueError):
            model(tokens, projection[:, :2])


def test_unknown_cells_only_supervise_availability():
    x = torch.zeros(1, 2, 32, 32, requires_grad=True)
    g = torch.full((1, 32, 32), 255)
    g[:, 0, 0] = 1
    mask = torch.ones_like(g[:, None], dtype=torch.bool)
    mask[:, :, -1] = False
    loss = criterion(x, mask, g)
    loss.backward()
    assert x.grad[0, 1, 0, 0] < 0
    assert x.grad[0, 1].count_nonzero() == 1
    assert x.grad[0, 0, 1, 1] > 0
    assert not x.grad[:, :, -1].any()
