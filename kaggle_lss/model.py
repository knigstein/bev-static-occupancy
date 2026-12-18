import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models


@dataclass
class Config:
    backbone: str = "convnext_small"
    channels: int = 96
    D: int = 96
    DEPTH_MAX: float = 160.
    use_log_depth: bool = True


ROWS, COLS = 188, 126


def row_centers():
    return (torch.arange(ROWS) + 0.5) * (150 / ROWS)


def cells(x, y):
    return (x * (ROWS / 150)).floor().long(), ((y + 50) * (COLS / 100)).floor().long()


def projection(k, t, hw, height, width, depths):
    """Return valid (camera, depth, feature pixel) and flat batched BEV indices."""
    batch, cams = k.shape[:2]
    v, u = torch.meshgrid(torch.arange(height, device=k.device), torch.arange(width, device=k.device),
                          indexing="ij")
    size = hw.flatten(0, 1)
    u = (u.flatten() + .5) * (size[:, 1:] / width) - .5
    v = (v.flatten() + .5) * (size[:, :1] / height) - .5
    uv1 = torch.stack((u, v, torch.ones_like(v)), dim=1)
    rays = torch.linalg.solve(k.float().reshape(-1, 3, 3), uv1)
    cam_to_car = torch.linalg.inv(t.reshape(-1, 4, 4))
    direction = cam_to_car[:, :3, :3] @ rays
    xyz = direction[:, :, None, :] * depths[None, None, :, None] + cam_to_car[:, :3, 3, None, None]
    x, y, z = xyz.unbind(1)
    row, col = cells(x, y)
    view, depth, pixel = torch.where((row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS)
                                     & (z >= -1) & (z < 3))
    index = ((view // cams * ROWS + row[view, depth, pixel]) * COLS + col[view, depth, pixel])
    return view, depth, pixel, index


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.GroupNorm(8, b), nn.SiLU())


def up(x, skip):
    return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)


class Encoder(nn.Module):
    def __init__(self, cfg, pretrained):
        super().__init__()
        if cfg.backbone == "convnext_small":
            net = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None)
            self.s8, self.s16 = net.features[:4], net.features[4:6]
            a, b = 192, 384
        elif cfg.backbone == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.s8 = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
            self.s16 = net.layer3
            a, b = 512, 1024
        else:
            raise ValueError(cfg.backbone)
        self.lateral = nn.Conv2d(a, cfg.channels, 1)
        self.top = nn.Conv2d(b, cfg.channels, 1)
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
        values = torch.cat(((k.reshape(-1, 3, 3) / scale[:, :, None]).flatten(1),
                            t.reshape(-1, 4, 4)[:, :3].flatten(1), hw.reshape(-1, 2) / 1024), dim=1)
        gate = self.calibration(values)[:, :, None, None]
        return self.depth(feat * gate).float().softmax(1), self.context(feat)


class BEVDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.entry = block(c + 1, 32)
        self.half_res = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.quarter = nn.Sequential(block(48, 64, 2), block(64, 64))
        self.fuse_half = block(112, 48)
        self.output = nn.Sequential(block(80, 32), nn.Conv2d(32, 1, 1))

    def forward(self, bev):
        full = self.entry(bev)
        half = self.half_res(full)
        mid = self.fuse_half(torch.cat((half, up(self.quarter(half), half)), 1))
        return self.output(torch.cat((full, up(mid, full)), 1))


class LSS(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.backbone = Encoder(cfg, pretrained)
        self.depth_head = DepthHead(cfg.channels, cfg.D)
        self.bev_decoder = BEVDecoder(cfg.channels)
        depths = (torch.logspace(0, math.log10(cfg.DEPTH_MAX), cfg.D) if cfg.use_log_depth
                  else torch.linspace(1, cfg.DEPTH_MAX, cfg.D))
        self.register_buffer("depths", depths)

    def forward(self, images, k, t, hw):
        feat = self.backbone(images.flatten(0, 1))
        prob, context = self.depth_head(feat, k.float(), t, hw)
        b, c = images.size(0), context.size(1)
        with torch.autocast(device_type=images.device.type, enabled=False):
            view, depth, pixel, index = projection(k.float(), t.float(), hw, *feat.shape[-2:], self.depths)
            weight = prob.flatten(2)[view, depth, pixel, None]
            features = context.flatten(2).transpose(1, 2)[view, pixel].float()
            sums = features.new_zeros(b * ROWS * COLS, c).index_add_(0, index, features * weight)
            mass = features.new_zeros(b * ROWS * COLS, 1).index_add_(0, index, weight)
            bev = torch.cat((sums / mass.clamp_min(1e-6), mass.log1p()), 1)
        return self.bev_decoder(bev.view(b, ROWS, COLS, c + 1).permute(0, 3, 1, 2))
