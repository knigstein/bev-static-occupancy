"""LSS v2 camera-head: FiLM on p8 and a separate depth head for the far camera.

Camera order is middle, far, left, right. The BEV grid is 188×126:
x in [0, 150) forward, y in [-50, 50) left-positive. Ignore label is 255.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models

ROWS, COLS = 188, 126
N_CAMERAS = 4
CHANNELS = 256
DEPTH_BINS = 112
FAR_CAMERA = 1


def warmup():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select GPU T4 x2")
    for i in range(2):
        eye = torch.eye(4, device=f"cuda:{i}")
        torch.linalg.solve(eye, eye)
        torch.linalg.inv(eye)
        torch.cuda.synchronize(i)


def hybrid_depths():
    """112 bin centers: 64 log bins on [1, 40] and 48 linear bins on [40, 160]."""
    log_edges = torch.logspace(math.log10(1.0), math.log10(40.0), 65)
    lin_edges = torch.linspace(40.0, 160.0, 49)
    edges = torch.cat((log_edges[:-1], lin_edges))
    return 0.5 * (edges[:-1] + edges[1:])


def row_centers():
    return (torch.arange(ROWS) + 0.5) * (150 / ROWS)


def cells(x, y):
    return (x * (ROWS / 150)).floor().long(), ((y + 50) * (COLS / 100)).floor().long()


def projection(k, t, feat_h, feat_w, img_h, img_w, depths, keep):
    """Valid (camera, depth, feature pixel) tuples and flat batched BEV indices."""
    batch, cams = k.shape[:2]
    v, u = torch.meshgrid(
        torch.arange(feat_h, device=k.device),
        torch.arange(feat_w, device=k.device),
        indexing="ij",
    )
    u = (u.flatten() + 0.5) * (img_w / feat_w) - 0.5
    v = (v.flatten() + 0.5) * (img_h / feat_h) - 0.5
    uv1 = torch.stack((u, v, torch.ones_like(v)), 0).unsqueeze(0).expand(batch * cams, -1, -1)
    rays = torch.linalg.solve(k.float().reshape(-1, 3, 3), uv1)
    cam_to_car = torch.linalg.inv(t.reshape(-1, 4, 4))
    direction = cam_to_car[:, :3, :3] @ rays
    xyz = direction[:, :, None, :] * depths[None, None, :, None] + cam_to_car[:, :3, 3, None, None]
    x, y, z = xyz.unbind(1)
    row, col = cells(x, y)
    view, depth, pixel = torch.where(
        (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS) & (z >= -1) & (z < 3)
    )
    alive = keep.reshape(-1)[view]
    view, depth, pixel = view[alive], depth[alive], pixel[alive]
    index = (view // cams * ROWS + row[view, depth, pixel]) * COLS + col[view, depth, pixel]
    return view, depth, pixel, index


def block(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False),
        nn.GroupNorm(8, b),
        nn.SiLU(),
    )


def up(x, skip):
    return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)


class Encoder(nn.Module):
    """ConvNeXt-Base through stride 16. p8 is the fused stride-8 map, 256 channels."""

    def __init__(self, pretrained):
        super().__init__()
        weights = models.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.convnext_base(weights=weights)
        self.s8 = net.features[:4]
        self.s16 = net.features[4:6]
        self.lateral = nn.Conv2d(256, CHANNELS, 1)
        self.top = nn.Conv2d(512, CHANNELS, 1)
        self.fuse = block(CHANNELS, CHANNELS)
        self.checkpoint = False

    def _run(self, layers, x):
        if not (self.checkpoint and self.training):
            return layers(x)
        for layer in layers:
            x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
        return x

    def forward(self, images):
        shallow = self._run(self.s8, images)
        deep = self._run(self.s16, shallow)
        return self.fuse(self.lateral(shallow) + up(self.top(deep), shallow))


class DepthCtx(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.bins = bins
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.depth = nn.Conv2d(channels, bins, 1)
        self.context = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        hidden = self.net(x)
        return self.depth(hidden), self.context(hidden)


class BEVDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.entry = block(channels + 1, 32)
        self.half_res = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.quarter = nn.Sequential(block(48, 64, 2), block(64, 64))
        self.fuse_half = block(112, 48)
        self.output = nn.Sequential(block(80, 32), nn.Conv2d(32, 1, 1))

    def forward(self, bev):
        full = self.entry(bev)
        half = self.half_res(full)
        mid = self.fuse_half(torch.cat((half, up(self.quarter(half), half)), 1))
        return self.output(torch.cat((full, up(mid, full)), 1))


class LSSv2(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = Encoder(pretrained)
        # 4 one-hot + fx/W, fy/H, cx/W, cy/H. Last layer starts at 0 so scale=shift=0.
        self.cam_mlp = nn.Sequential(nn.Linear(8, CHANNELS), nn.SiLU(), nn.Linear(CHANNELS, CHANNELS * 2))
        nn.init.zeros_(self.cam_mlp[-1].weight)
        nn.init.zeros_(self.cam_mlp[-1].bias)
        self.depth_ctx_main = DepthCtx(CHANNELS, DEPTH_BINS)
        self.depth_ctx_far = DepthCtx(CHANNELS, DEPTH_BINS)
        self.bev_decoder = BEVDecoder(CHANNELS)
        depths = hybrid_depths()
        if depths.numel() != DEPTH_BINS or not torch.all(depths[1:] > depths[:-1]):
            raise RuntimeError("hybrid112 depth lattice must be 112 increasing centers")
        self.register_buffer("depths", depths)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def head_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith("backbone.")]

    def camera_features(self, k, cam_ids, height, width):
        kk = k.reshape(-1, 3, 3).float()
        optics = torch.stack((
            kk[:, 0, 0] / width,
            kk[:, 1, 1] / height,
            kk[:, 0, 2] / width,
            kk[:, 1, 2] / height,
        ), dim=1)
        one_hot = F.one_hot(cam_ids, N_CAMERAS).to(optics.dtype)
        return torch.cat((one_hot, optics), dim=1)

    def _modulate(self, p8, cam_ids, k):
        # ConvNeXt stem is stride 8, so the network image is 8 times the stride-8 map.
        height, width = p8.shape[-2] * 8, p8.shape[-1] * 8
        scale, shift = self.cam_mlp(self.camera_features(k, cam_ids, height, width)).chunk(2, dim=-1)
        scale = scale.to(dtype=p8.dtype)[:, :, None, None]
        shift = shift.to(dtype=p8.dtype)[:, :, None, None]
        return p8 * (1 + scale) + shift

    def _depth_and_context(self, feat, cam_ids):
        # Both heads see the whole batch, then the far camera keeps only its head.
        # Slicing the batch would change the conv implementation and the zero-init
        # output would no longer match a single shared head.
        if not bool((cam_ids == FAR_CAMERA).any()) or not bool((cam_ids != FAR_CAMERA).any()):
            raise RuntimeError("batch must include the far camera and one of middle/left/right")
        d_main, c_main = self.depth_ctx_main(feat)
        d_far, c_far = self.depth_ctx_far(feat)
        far = (cam_ids == FAR_CAMERA).view(-1, 1, 1, 1)
        return torch.where(far, d_far, d_main), torch.where(far, c_far, c_main)

    def forward(self, image, k, t, keep):
        b, v, _, h, w = image.shape
        if v != N_CAMERAS:
            raise ValueError(f"expected {N_CAMERAS} cameras, got {v}")
        x = (image.flatten(0, 1).float() / 255 - self.mean) / self.std
        p8 = self.backbone(x)
        cam_ids = torch.arange(v, device=image.device).repeat(b)
        feat = self._modulate(p8, cam_ids, k)
        depth_logits, context = self._depth_and_context(feat, cam_ids)
        with torch.autocast(device_type=image.device.type, enabled=False):
            prob = depth_logits.float().softmax(1)
            view, depth, pixel, index = projection(
                k.float(), t.float(), p8.shape[-2], p8.shape[-1], h, w, self.depths, keep
            )
            weight = prob.flatten(2)[view, depth, pixel, None]
            values = context.float().flatten(2).transpose(1, 2)[view, pixel]
            sums = values.new_zeros(b * ROWS * COLS, CHANNELS).index_add_(0, index, values * weight)
            mass = values.new_zeros(b * ROWS * COLS, 1).index_add_(0, index, weight)
            bev = torch.cat((sums / mass.clamp_min(1e-6), mass.log1p()), 1)
        return self.bev_decoder(bev.view(b, ROWS, COLS, CHANNELS + 1).permute(0, 3, 1, 2))
