"""FB-BEV Lite: dense linear LSS plus depth-gated backward sampling.

The backward lattice is 94×63, two times coarser than the output. Each coarse
cell is the center of a 2×2 block of the 188×126 map, then bilinearly upsampled.
That is the resolution that keeps a global batch of 4 on a 16 GB T4, together
with ConvNeXt-Small and 128 depth bins, inside a 10 GB target.
"""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models


ROWS, COLS = 188, 126
BACK_ROWS, BACK_COLS = 94, 63
HEIGHTS = (-0.5, 0.0, 0.5, 1.0, 2.0, 3.0)


@dataclass
class Config:
    channels: int = 96
    D: int = 128
    depth_min: float = 1.0
    depth_max: float = 160.0


def row_centers():
    return (torch.arange(ROWS) + 0.5) * (150 / ROWS)


def cells(x, y):
    return (x * (ROWS / 150)).floor().long(), ((y + 50) * (COLS / 100)).floor().long()


def projection(k, t, hw, height, width, depths):
    """Valid (camera, depth, feature pixel) tuples and flat batched BEV indices.

    `depths` are optical-axis depths. Index order matches `prob` laid out as
    (camera, depth, H, W) and flattened over the last two axes.
    """
    batch, cams = k.shape[:2]
    v, u = torch.meshgrid(
        torch.arange(height, device=k.device),
        torch.arange(width, device=k.device),
        indexing="ij",
    )
    size = hw.flatten(0, 1)
    u = (u.flatten() + 0.5) * (size[:, 1:] / width) - 0.5
    v = (v.flatten() + 0.5) * (size[:, :1] / height) - 0.5
    uv1 = torch.stack((u, v, torch.ones_like(v)), dim=1)
    rays = torch.linalg.solve(k.float().reshape(-1, 3, 3), uv1)
    cam_to_car = torch.linalg.inv(t.reshape(-1, 4, 4).float())
    direction = cam_to_car[:, :3, :3] @ rays
    xyz = direction[:, :, None, :] * depths[None, None, :, None] + cam_to_car[:, :3, 3, None, None]
    x, y, z = xyz.unbind(1)
    row, col = cells(x, y)
    view, depth, pixel = torch.where(
        (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS) & (z >= -1) & (z < 3)
    )
    index = (view // cams * ROWS + row[view, depth, pixel]) * COLS + col[view, depth, pixel]
    return view, depth, pixel, index


def splat(prob, context, view, depth, pixel, index, batch):
    """Mass-normalized splat. `prob` is (camera, D, H, W), not (camera, H*W, D)."""
    channels = context.shape[1]
    weight = prob.flatten(2)[view, depth, pixel, None]
    features = context.flatten(2).transpose(1, 2)[view, pixel].float()
    sums = features.new_zeros(batch * ROWS * COLS, channels).index_add_(0, index, features * weight)
    mass = features.new_zeros(batch * ROWS * COLS, 1).index_add_(0, index, weight)
    bev = torch.cat((sums / mass.clamp_min(1e-6), mass.log1p()), 1)
    return bev.view(batch, ROWS, COLS, channels + 1).permute(0, 3, 1, 2)


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.GroupNorm(8, b), nn.SiLU())


def up(x, skip):
    return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)


class Encoder(nn.Module):
    def __init__(self, cfg, pretrained):
        super().__init__()
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        net = models.convnext_small(weights=weights)
        self.s8, self.s16 = net.features[:4], net.features[4:6]
        self.lateral = nn.Conv2d(192, cfg.channels, 1)
        self.top = nn.Conv2d(384, cfg.channels, 1)
        self.fuse = block(cfg.channels, cfg.channels)

    def forward(self, images):
        shallow = self.s8(images)
        return self.fuse(self.lateral(shallow) + up(self.top(self.s16(shallow)), shallow))


class DepthHead(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.calibration = nn.Sequential(nn.Linear(23, c), nn.SiLU(), nn.Linear(c, c), nn.Sigmoid())
        self.depth = nn.Sequential(block(c, c), nn.Conv2d(c, d, 1))
        self.context = nn.Conv2d(c, c, 1)

    def forward(self, feat, k, t, hw):
        h, w = hw.flatten(0, 1).float().unbind(1)
        scale = torch.stack((w, h, torch.ones_like(h)), dim=1)
        values = torch.cat(
            (
                (k.reshape(-1, 3, 3) / scale[:, :, None]).flatten(1),
                t.reshape(-1, 4, 4)[:, :3].flatten(1),
                hw.reshape(-1, 2) / 1024,
            ),
            dim=1,
        )
        gate = self.calibration(values)[:, :, None, None]
        return self.depth(feat * gate).float().softmax(1), self.context(feat)


class BEVUNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.entry = block(channels, 32)
        self.half_res = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.quarter = nn.Sequential(block(48, 64, 2), block(64, 64))
        self.fuse_half = block(112, 48)
        self.pre = block(80, 32)

    def forward(self, bev):
        full = self.entry(bev)
        half = self.half_res(full)
        mid = self.fuse_half(torch.cat((half, up(self.quarter(half), half)), 1))
        return self.pre(torch.cat((full, up(mid, full)), 1))


class FBBEV(nn.Module):
    def __init__(self, cfg=None, pretrained=True):
        super().__init__()
        self.cfg = cfg or Config()
        self.backbone = Encoder(self.cfg, pretrained)
        self.depth_head = DepthHead(self.cfg.channels, self.cfg.D)
        self.backward_reduce = nn.Sequential(
            nn.Conv2d(self.cfg.channels * len(HEIGHTS), self.cfg.channels, 1, bias=False),
            nn.GroupNorm(8, self.cfg.channels),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(self.cfg.channels * 2 + 2, self.cfg.channels, 1, bias=False),
            nn.GroupNorm(8, self.cfg.channels),
            nn.SiLU(),
        )
        self.bev_unet = BEVUNet(self.cfg.channels)
        self.occupancy = nn.Conv2d(32, 1, 1)
        self.boundary_head = nn.Conv2d(32, 1, 1)
        depths = torch.linspace(self.cfg.depth_min, self.cfg.depth_max, self.cfg.D)
        self.register_buffer("depths", depths)
        self.register_buffer("heights", torch.tensor(HEIGHTS))

    def lift(self, prob, context, k, t, hw, batch):
        view, depth, pixel, index = projection(k.float(), t.float(), hw, *context.shape[-2:], self.depths)
        return splat(prob, context.float(), view, depth, pixel, index, batch)

    def sample_backward(self, prob, context, k, t, hw, batch):
        """Depth-gated bilinear samples at six heights on the 94×63 lattice."""
        device = context.device
        cams = k.shape[1]
        views = batch * cams
        rows = torch.arange(BACK_ROWS, device=device)
        cols = torch.arange(BACK_COLS, device=device)
        rr, cc = torch.meshgrid(rows, cols, indexing="ij")
        x = (rr.float() + 0.5) * (150 / BACK_ROWS)
        y = (cc.float() + 0.5) * (100 / BACK_COLS) - 50
        ones = torch.ones_like(x)
        points = []
        for height in self.heights:
            points.append(torch.stack((x, y, torch.full_like(x, float(height)), ones), 0))
        points = torch.stack(points, 0).flatten(2)
        extrinsic = t.float().reshape(views, 4, 4)
        intrinsic = k.float().reshape(views, 3, 3)
        camera = extrinsic[:, None] @ points[None]
        optical = camera[:, :, 2]
        pixels = intrinsic[:, None] @ camera[:, :, :3]
        u = pixels[:, :, 0] / optical.clamp_min(1e-6)
        v = pixels[:, :, 1] / optical.clamp_min(1e-6)
        size = hw.float().reshape(views, 2)
        x_norm = (u + 0.5) / size[:, None, 1, None] * 2 - 1
        y_norm = (v + 0.5) / size[:, None, 0, None] * 2 - 1
        z_index = (optical - self.cfg.depth_min) / (self.cfg.depth_max - self.cfg.depth_min) * (self.cfg.D - 1)
        z_norm = (z_index + 0.5) / self.cfg.D * 2 - 1
        valid = (
            (optical > 0.5)
            & (optical >= self.cfg.depth_min)
            & (optical <= self.cfg.depth_max)
            & (u >= -0.5)
            & (v >= -0.5)
            & (u <= size[:, None, 1, None] - 0.5)
            & (v <= size[:, None, 0, None] - 0.5)
        )
        query = x_norm.shape[-1]
        feature_grid = torch.stack((x_norm, y_norm), -1).reshape(views, 1, -1, 2)
        depth_grid = torch.stack((x_norm, y_norm, z_norm), -1).reshape(views, 1, 1, -1, 3)
        sampled = F.grid_sample(
            context.float(), feature_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        density = F.grid_sample(
            prob.float().unsqueeze(1), depth_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        channels = context.shape[1]
        sampled = sampled.reshape(views, channels, len(HEIGHTS), query)
        density = density.reshape(views, len(HEIGHTS), query)
        # P(d_z | u, v) gates the feature. Invisible or out-of-range samples get zero.
        weight = density * valid.reshape(views, len(HEIGHTS), query).float()
        gated = sampled * weight[:, None]
        gated = gated.view(batch, cams, channels, len(HEIGHTS), BACK_ROWS, BACK_COLS)
        weight = weight.view(batch, cams, 1, len(HEIGHTS), BACK_ROWS, BACK_COLS)
        mixed = gated.sum(1) / weight.sum(1).clamp_min(1e-6)
        reduced = self.backward_reduce(
            mixed.permute(0, 2, 1, 3, 4).reshape(batch, channels * len(HEIGHTS), BACK_ROWS, BACK_COLS)
        )
        reduced = F.interpolate(reduced, size=(ROWS, COLS), mode="bilinear", align_corners=False)
        seen = (weight[:, :, 0].amax(1) > 0).float().amax(1, keepdim=True)
        seen = F.interpolate(seen, size=(ROWS, COLS), mode="bilinear", align_corners=False)
        return reduced, seen

    def forward(self, images, k, t, hw):
        feat = self.backbone(images.flatten(0, 1))
        prob, context = self.depth_head(feat, k.float(), t, hw)
        batch = images.shape[0]
        with torch.autocast(device_type=images.device.type, enabled=False):
            forward_bev = self.lift(prob, context, k, t, hw, batch)
            backward_bev, coverage = self.sample_backward(prob, context, k, t, hw, batch)
            fused = torch.cat((forward_bev[:, :-1], backward_bev, forward_bev[:, -1:], coverage), 1)
        decoded = self.bev_unet(self.fuse(fused))
        return self.occupancy(decoded), self.boundary_head(decoded)


def backward_support(k, t, hw):
    """Fine-cell mask covered by the 94×63 backward lattice, before learning.

    A fine cell is covered when its coarse parent projects into any camera at
    any of the six heights with optical depth inside [1, 160] m.
    """
    batch, cams = k.shape[:2]
    device = k.device
    rows = torch.arange(BACK_ROWS, device=device)
    cols = torch.arange(BACK_COLS, device=device)
    rr, cc = torch.meshgrid(rows, cols, indexing="ij")
    x = (rr.float() + 0.5) * (150 / BACK_ROWS)
    y = (cc.float() + 0.5) * (100 / BACK_COLS) - 50
    hit = torch.zeros(batch, BACK_ROWS, BACK_COLS, dtype=torch.bool, device=device)
    for height in HEIGHTS:
        points = torch.stack((x, y, torch.full_like(x, height), torch.ones_like(x)), 0).flatten(1)
        for b in range(batch):
            for cam in range(cams):
                camera = t[b, cam].float() @ points
                optical = camera[2]
                pixels = k[b, cam].float() @ camera[:3]
                u = pixels[0] / optical.clamp_min(1e-6)
                v = pixels[1] / optical.clamp_min(1e-6)
                width, height_px = hw[b, cam, 1], hw[b, cam, 0]
                valid = (
                    (optical >= 1) & (optical <= 160) & (u >= -0.5) & (v >= -0.5)
                    & (u <= width - 0.5) & (v <= height_px - 0.5)
                )
                hit[b] |= valid.view(BACK_ROWS, BACK_COLS)
    return hit.repeat_interleave(2, -2).repeat_interleave(2, -1)
