"""Geometry checks for car-frame yaw/scale. No training."""
import json
import math

import numpy as np
import torch

from bda import COLS, ROWS, SCALE_MAX, SCALE_MIN, YAW_LIMIT_DEG, apply_bda, car_frame, sample_bda
from data import mirror
from model import COLS as MODEL_COLS
from model import ROWS as MODEL_ROWS


def pixels(k, t, point):
    cam = t @ point
    uvw = k @ cam[:3]
    return uvw[:2] / uvw[2]


def numpy_A(yaw_deg, scale):
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [scale * c, -scale * s, 0.0, 0.0],
            [scale * s, scale * c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def numpy_warp(grid, yaw_deg, scale):
    inv = np.linalg.inv(numpy_A(yaw_deg, scale))
    out = np.full_like(grid, 255)
    for row in range(ROWS):
        for col in range(COLS):
            x = (row + 0.5) * (150.0 / ROWS)
            y = (col + 0.5) * (100.0 / COLS) - 50.0
            old = inv @ np.array([x, y, 0.0, 1.0])
            src_r = math.floor(old[0] * ROWS / 150.0)
            src_c = math.floor((old[1] + 50.0) * COLS / 100.0)
            if 0 <= src_r < ROWS and 0 <= src_c < COLS:
                out[row, col] = grid[src_r, src_c]
    return out


def ring_fraction(grid):
    ring = np.zeros(grid.shape, dtype=bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    return float((grid[ring] == 255).mean())


def camera_extrinsics():
    """car_to_cam for a forward camera and a translated copy. Optical axis is +X."""
    cam_to_car = torch.tensor(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float64
    )
    base = torch.eye(4, dtype=torch.float64)
    base[:3, :3] = cam_to_car.T
    shifted = base.clone()
    shifted[:3, 3] = -cam_to_car.T @ torch.tensor([0.2, -0.4, 1.1], dtype=torch.float64)
    return base, shifted


def main():
    assert (ROWS, COLS) == (MODEL_ROWS, MODEL_COLS) == (188, 126)
    yaw, scale = sample_bda(20000, torch.Generator().manual_seed(0))
    assert yaw.min() >= -YAW_LIMIT_DEG and yaw.max() <= YAW_LIMIT_DEG
    assert scale.min() >= SCALE_MIN and scale.max() <= SCALE_MAX

    k = torch.tensor([[900.0, 0.0, 510.0], [0.0, 880.0, 240.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    base_t, shifted_t = camera_extrinsics()
    points = torch.tensor(
        [
            [12.0, 0.5, 0.2, 1.0],
            [40.0, -15.0, 1.4, 1.0],
            [90.0, 22.0, -0.6, 1.0],
            [140.0, -40.0, 2.5, 1.0],
            [6.0, 8.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    cases = [(0.0, 1.0), (10.0, 1.0), (-10.0, 1.0), (0.0, 0.95), (0.0, 1.05), (7.5, 0.97), (-4.0, 1.02)]
    max_px = 0.0
    float32_px = 0.0
    for yaw_deg, sc in cases:
        A, A_inv = car_frame(yaw_deg, sc)
        assert torch.allclose(A @ A_inv, torch.eye(4, dtype=torch.float64), atol=1e-12)
        for extr in (base_t, shifted_t):
            got = pixels(k, extr @ A_inv, A @ points.T)
            ref = pixels(k, extr, points.T)
            max_px = max(max_px, (got - ref).abs().max().item())
        t = torch.stack((base_t, shifted_t, base_t, shifted_t))
        batch = dict(
            t=t.unsqueeze(0),
            k=k.expand(1, 4, 3, 3).clone(),
            image=torch.zeros(1, 4, 3, 2, 2),
            keep=torch.ones(1, 4, dtype=torch.bool),
        )
        out = apply_bda(batch, yaw_deg=yaw_deg, scale=sc)
        formula = t.double() @ A_inv
        assert torch.allclose(out["t"][0].double(), formula, atol=1e-10, rtol=0)
        stored = pixels(k, out["t"][0, 1], A @ points.T)
        max_px = max(max_px, (stored - pixels(k, t[1], points.T)).abs().max().item())
        narrow = apply_bda({**batch, "t": t.unsqueeze(0).float()}, yaw_deg=yaw_deg, scale=sc)
        stored32 = pixels(k, narrow["t"][0, 1].double(), A @ points.T)
        float32_px = max(float32_px, (stored32 - pixels(k, t[1], points.T)).abs().max().item())

    # Two batch items must use their own A, and every camera of an item shares that A.
    row = torch.stack((base_t, shifted_t, base_t, shifted_t))
    mixed = apply_bda(
        dict(t=row.unsqueeze(0).expand(2, -1, -1, -1).clone()),
        yaw_deg=[8.0, -3.0],
        scale=[0.96, 1.04],
    )
    for item, yaw_deg, sc in ((0, 8.0, 0.96), (1, -3.0, 1.04)):
        _, inv = car_frame(yaw_deg, sc)
        assert torch.allclose(mixed["t"][item].double(), row.double() @ inv, atol=1e-10, rtol=0)

    pattern = np.zeros((ROWS, COLS), dtype=np.int32)
    pattern[40:55, 60:75] = 1
    pattern[100:120, 8:30] = 255
    pattern[10:20, 90:110] = 1
    grid = torch.from_numpy(pattern).view(1, 1, ROWS, COLS)
    held = base_t.view(1, 1, 4, 4).repeat(1, 4, 1, 1).clone()
    held[0, 0, 0, 3] = 0.1
    identity = apply_bda(dict(t=held, grid=grid.clone()), yaw_deg=0.0, scale=1.0)
    assert torch.equal(identity["t"], held)
    assert torch.equal(identity["grid"], grid)

    warp_cases = {}
    for yaw_deg, sc in ((0.0, 0.95), (0.0, 1.05), (10.0, 1.0), (-8.0, 0.98), (6.0, 1.03)):
        expected = numpy_warp(pattern, yaw_deg, sc)
        got = apply_bda(
            dict(t=held, grid=grid.clone()),
            yaw_deg=yaw_deg,
            scale=sc,
        )["grid"][0, 0].numpy()
        if not np.array_equal(got, expected):
            raise AssertionError(f"grid mismatch at yaw={yaw_deg} scale={sc}")
        values = set(np.unique(got).tolist())
        if not values <= {0, 1, 255}:
            raise AssertionError(f"leaked labels {values}")
        warp_cases[f"{yaw_deg}:{sc}"] = dict(
            ignore_fraction=float((got == 255).mean()),
            border_ignore=ring_fraction(got),
        )
    zoom_out = apply_bda(dict(t=held, grid=torch.ones(1, 1, ROWS, COLS, dtype=torch.int32)), yaw_deg=0.0, scale=0.95)
    assert torch.all(zoom_out["grid"][0, 0, -1] == 255)
    zoom_in = apply_bda(dict(t=held, grid=torch.ones(1, 1, ROWS, COLS, dtype=torch.int32)), yaw_deg=0.0, scale=1.05)
    assert torch.all(zoom_in["grid"] == 1)

    image = torch.arange(4 * 3 * 2 * 2).reshape(1, 4, 3, 2, 2)
    k_batch = torch.eye(3).expand(1, 4, 3, 3).clone()
    mirrored = mirror(dict(image=image, k=k_batch, t=held, keep=torch.ones(1, 4, dtype=torch.bool), grid=grid.clone()))
    augmented = apply_bda(mirrored, yaw_deg=9.0, scale=0.96)
    assert augmented["image"] is mirrored["image"] and augmented["k"] is mirrored["k"]
    A, A_inv = car_frame(9.0, 0.96)
    mirror_px = 0.0
    for cam in range(4):
        got = pixels(augmented["k"][0, cam].double(), augmented["t"][0, cam].double(), A @ points.T)
        ref = pixels(mirrored["k"][0, cam].double(), mirrored["t"][0, cam].double(), points.T)
        mirror_px = max(mirror_px, (got - ref).abs().max().item())
    max_px = max(max_px, mirror_px)

    report = dict(
        status="PASS" if max_px < 1e-5 else "FAIL",
        max_projection_px=max_px,
        float32_projection_px=float32_px,
        mirror_bda_px=mirror_px,
        grids=warp_cases,
        zoom_out_border_ignore=ring_fraction(zoom_out["grid"][0, 0].numpy()),
    )
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
