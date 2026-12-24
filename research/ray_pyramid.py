"""Portable K68 head and objective. No data access or encoder download."""

import torch
from torch import nn
from torch.nn import functional as F


def convolve(c, d, k=3):
    return nn.Sequential(
        nn.Conv2d(c, d, k, padding=k // 2, bias=False), nn.GroupNorm(4, d), nn.SiLU()
    )


class RayPyramid(nn.Module):
    """K68 BEV head for two concatenated 48-channel whitened feature levels.

    Inputs are tokens [batch, cameras, 24, 48, 96] quantized at scale 20,
    and car-to-normalized-image projection matrices [batch, cameras, 3, 4].
    Returns annotation and occupancy logits, then the geometric support mask.
    """

    def __init__(self, stride=2, width=48, depth=16):
        super().__init__()
        if stride not in (1, 2, 4):
            raise ValueError("stride must divide 188 and fit the published grid")
        self.stride = stride
        self.rows = 188 // stride
        self.cols = (126 + stride - 1) // stride
        x, y = torch.meshgrid(
            (torch.arange(self.rows) + 0.5) * stride * (150 / 188),
            (torch.arange(self.cols) + 0.5) * stride * (100 / 126) - 50,
            indexing="ij",
        )
        pts = torch.stack(
            [
                torch.stack([x, y, torch.full_like(x, z), torch.ones_like(x)], -1)
                for z in (0.0, 1.2, 2.7)
            ],
            2,
        )
        self.register_buffer("points", pts.reshape(-1, 4).T.contiguous())
        self.register_buffer(
            "geometry",
            torch.stack([x / 75 - 1, y / 50, torch.atan2(y, x), y.abs() / 50], 0)[None],
        )
        self.embed = nn.Sequential(nn.Linear(96, depth), nn.SiLU())
        self.token = convolve(depth, depth, 1)
        self.surround = convolve(depth, depth, 3)
        self.fuse = convolve(3 * (2 * depth + 1) + 4 + 4 * depth, width, 1)
        # Approximately logarithmic offsets vary the physical receptive field with distance.
        grids = [
            torch.stack([y * scale / 50, x * scale / 75 - 1], -1)
            for scale in (0.65, 0.81, 0.92, 1.08, 1.235, 1.54)
        ]
        self.register_buffer("rays", torch.cat(grids, dim=0)[None])
        self.project_ray = convolve(width, 12, 1)
        self.ray = convolve(72 + width, width, 1)
        self.pyramid = nn.Sequential(
            convolve(width, width), convolve(width, width), convolve(width, width)
        )
        self.refine = nn.Sequential(convolve(3 * width, width), convolve(width, width))
        self.local = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.SiLU(), nn.Conv2d(width, stride**2, 1)
        )
        self.res = nn.Sequential(convolve(width, width), convolve(width, width))
        self.read = nn.Sequential(
            convolve(2 * width, width), nn.Conv2d(width, stride**2, 1)
        )

    def project(self, P):
        B, V = P.shape[:2]
        pts = P @ self.points
        z = pts[:, :, 2]
        uv = (pts[:, :, :2] / z.clamp_min(1e-4)[:, :, None]).transpose(2, 3)
        valid = (z > 1e-4) & (uv.abs() <= 1).all(-1)
        uv = torch.where(valid[..., None], uv, 0.0).reshape(
            B * V, self.rows, self.cols * 3, 2
        )
        valid = valid.reshape(B, V, self.rows, self.cols, 3).permute(0, 1, 4, 2, 3)
        # Perspective on the image plane. Projected vertical approximates the
        # local ground-ray direction with reversed sign. Build a tangent pair
        # in token coordinates, useful when 2.7m spans much less than one token.
        q = uv.view(B * V, self.rows, self.cols, 3, 2)
        centre = q[..., 1, :]
        column = P[:, :, :, 2].reshape(B * V, 1, 1, 3)
        shift = centre.new_tensor([2 / 48, 2 / 24])
        vec = F.normalize((column[..., :2] - centre * column[..., 2:]) / shift, dim=-1)
        side = torch.stack([-vec[..., 1], vec[..., 0]], -1)
        offsets = torch.stack([vec, -vec, side, -side], -2)
        scan = centre[..., None, :] + offsets * shift
        scan = scan.reshape(B * V, self.rows, 4 * self.cols, 2)
        return uv, valid, scan

    def forward(self, tokens, P):
        if tokens.ndim != 5 or tokens.shape[2:] != (24, 48, 96):
            raise ValueError("Expected features on the 24 by 48 token grid")
        B, V = tokens.shape[:2]
        if V == 0 or P.shape != (B, V, 3, 4):
            raise ValueError("Expected one 3 by 4 projection per view")
        uv, valid, scan = self.project(P.float())
        if self.training:
            keep = torch.rand(B, V, device=tokens.device) > 0.06
            keep = keep | (keep.sum(1, keepdim=True) == 0)
            valid = valid & keep[:, :, None, None, None]
        x = self.embed(tokens.float() / 20).flatten(0, 1).permute(0, 3, 1, 2)
        h = self.token(x)
        h = h + self.surround(h)
        flank = F.grid_sample(h, scan, align_corners=False, padding_mode="border")
        flank = flank.view(B, V, -1, self.rows, self.cols, 4).permute(0, 1, 2, 5, 3, 4)
        img = F.grid_sample(h, uv, align_corners=False, padding_mode="border")
        img = img.view(B, V, -1, self.rows, self.cols, 3).permute(0, 1, 2, 5, 3, 4)
        count = valid.sum(1)
        weights = valid[:, :, None].to(img.dtype)
        denom = count[:, None].clamp_min(1).to(img.dtype)
        mean = (img * weights).sum(1) / denom
        var = (img.square() * weights).sum(1) / denom - mean.square()
        cross = ((flank - img[:, :, :, 1:2]) * weights[:, :, :, 1:2]).sum(1) / denom[
            :, :, 1:2
        ]
        z = torch.cat(
            [
                mean.flatten(1, 2),
                cross.flatten(1, 2),
                var.clamp_min(0).flatten(1, 2),
                count.float() * 0.5,
                self.geometry.expand(B, -1, -1, -1),
            ],
            1,
        )
        z = self.fuse(z)
        det = self.res(z) + z
        coarse = F.avg_pool2d(det, 2, ceil_mode=True)
        pool = F.interpolate(
            self.pyramid(coarse),
            size=det.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        rays = F.grid_sample(
            self.project_ray(det),
            self.rays.expand(B, -1, -1, -1),
            align_corners=False,
            padding_mode="border",
        ).reshape(B, -1, self.rows, self.cols)
        radial = self.ray(torch.cat([det, rays], 1))
        refined = det + self.refine(torch.cat([det, pool, radial], 1))
        point = self.local(refined)
        context = self.read(torch.cat([refined, radial], 1))
        result = F.pixel_shuffle(torch.cat([point, context], 1), self.stride)[..., :126]
        visible = F.interpolate(
            (count.amax(1, keepdim=True) > 0).float(),
            scale_factor=self.stride,
            mode="nearest",
        )[..., :126].bool()
        return result, visible


def criterion(logits, valid, g):
    """Train on targets [B, 188, 126] with free=0, occupied=1 and unknown=255.

    Unknown cells supervise annotation availability only. Invisible cells
    contribute to neither term. The local overlap loss uses 16x16 windows.
    """
    known = g[:, None] != 255
    mask = known & valid
    label = (g[:, None] == 1).float()
    vis = F.binary_cross_entropy_with_logits(
        logits[:, :1], known.float(), reduction="none"
    )
    occupancy = logits[:, 1:]
    n = mask.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(occupancy, label, reduction="none")
    # Local ratio term under annotated support only.
    p = occupancy.sigmoid()
    inter = F.avg_pool2d(mask * p * label, 16, 8)
    union = F.avg_pool2d(mask * (label + (1 - label) * p), 16, 8)
    support = F.avg_pool2d(mask.float(), 16, 8)
    jaccard = (
        support * (1 - (inter + 0.025) / (union + 0.025))
    ).sum() / support.sum().clamp_min(1)
    return (
        (mask * bce).sum() / n
        + 0.18 * jaccard
        + 0.28 * (valid * vis).sum() / valid.sum().clamp_min(1)
    )
