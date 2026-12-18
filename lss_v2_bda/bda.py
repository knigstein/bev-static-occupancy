"""BEV augmentation in the car frame: yaw about Z and a ground-plane scale.

A maps a point in the original car frame to the augmented car frame.
Extrinsics stay consistent by T_new = T @ A_inv. The occupancy grid is
resampled with nearest lookup of cell centers; cells that leave the map
become 255 and 0/1 are never blended with ignore.
"""
import math

import torch

ROWS, COLS = 188, 126
YAW_LIMIT_DEG = 10.0
SCALE_MIN = 0.95
SCALE_MAX = 1.05


def sample_bda(n, generator=None):
    yaw = torch.empty(n).uniform_(-YAW_LIMIT_DEG, YAW_LIMIT_DEG, generator=generator)
    scale = torch.empty(n).uniform_(SCALE_MIN, SCALE_MAX, generator=generator)
    return yaw, scale


def car_frame(yaw_deg, scale):
    """4×4 car-frame transform. Scale applies to x and y; z and the origin stay."""
    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    sc = float(scale)
    A = torch.tensor(
        [
            [sc * c, -sc * s, 0.0, 0.0],
            [sc * s, sc * c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    return A, torch.linalg.inv(A)


def _draw(n, yaw_deg, scale, generator):
    if yaw_deg is None and scale is None:
        return sample_bda(n, generator)
    if yaw_deg is None or scale is None:
        raise ValueError("pass both yaw_deg and scale, or neither")
    yaw = torch.as_tensor(yaw_deg, dtype=torch.float64).reshape(-1)
    scales = torch.as_tensor(scale, dtype=torch.float64).reshape(-1)
    if yaw.numel() == 1:
        yaw = yaw.expand(n).clone()
    if scales.numel() == 1:
        scales = scales.expand(n).clone()
    if yaw.numel() != n or scales.numel() != n:
        raise ValueError("yaw_deg and scale must be scalar or length B")
    return yaw, scales


def warp_grid(grid, A_inv):
    """Nearest inverse-map of each cell center. Outside the source map -> 255."""
    squeezed = grid.dim() == 3
    if squeezed:
        grid = grid.unsqueeze(1)
    if grid.shape[-2:] != (ROWS, COLS):
        raise ValueError(f"grid spatial shape must be {(ROWS, COLS)}")
    batch = grid.shape[0]
    if A_inv.dim() == 2:
        A_inv = A_inv.expand(batch, -1, -1)
    device = grid.device
    row, col = torch.meshgrid(
        torch.arange(ROWS, dtype=torch.float64, device=device),
        torch.arange(COLS, dtype=torch.float64, device=device),
        indexing="ij",
    )
    x = (row + 0.5) * (150.0 / ROWS)
    y = (col + 0.5) * (100.0 / COLS) - 50.0
    points = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)), 0).reshape(4, -1)
    old = A_inv.to(device=device, dtype=torch.float64) @ points
    src_r = torch.floor(old[:, 0] * (ROWS / 150.0)).long()
    src_c = torch.floor((old[:, 1] + 50.0) * (COLS / 100.0)).long()
    valid = (src_r >= 0) & (src_r < ROWS) & (src_c >= 0) & (src_c < COLS)
    index = src_r.clamp(0, ROWS - 1) * COLS + src_c.clamp(0, COLS - 1)
    gathered = grid[:, 0].reshape(batch, -1).gather(1, index)
    filled = torch.where(valid, gathered, torch.full_like(gathered, 255))
    out = filled.view(batch, 1, ROWS, COLS)
    return out.squeeze(1) if squeezed else out


def apply_bda(batch, yaw_deg=None, scale=None, generator=None):
    """Update car_to_cam and the occupancy grid. Images and K stay put."""
    t = batch["t"]
    if t.dim() != 4 or tuple(t.shape[-2:]) != (4, 4):
        raise ValueError("t must have shape (B, V, 4, 4)")
    yaw, scales = _draw(t.shape[0], yaw_deg, scale, generator)
    out = dict(batch)
    if bool(torch.all(yaw == 0) and torch.all(scales == 1)):
        out["t"] = t.clone()
        if "grid" in batch:
            out["grid"] = batch["grid"].clone()
        return out
    A_inv = torch.stack([car_frame(float(y), float(s))[1] for y, s in zip(yaw.tolist(), scales.tolist())])
    # (B, 1, 4, 4) broadcasts over cameras. (B, 4, 4) would line up with V instead.
    new_t = t.double() @ A_inv.to(device=t.device, dtype=torch.float64)[:, None, :, :]
    out["t"] = new_t.to(dtype=t.dtype)
    if "grid" in batch:
        out["grid"] = warp_grid(batch["grid"], A_inv)
    return out
