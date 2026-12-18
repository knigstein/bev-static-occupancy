import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import convnext_base, ConvNeXt_Base_Weights

ROWS, COLS = 188, 126
D_BINS = 112
CTX_CH = 64


def warmup():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select GPU T4 x2")
    for i in range(2):
        eye = torch.eye(4, device=f"cuda:{i}")
        torch.linalg.solve(eye, eye)
        torch.linalg.inv(eye)
        torch.cuda.synchronize(i)


def block(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False),
        nn.GroupNorm(16 if b % 16 == 0 else 8, b),
        nn.SiLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(block(ch, ch), block(ch, ch))

    def forward(self, x):
        return x + self.net(x)


def resize(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class LSSv2(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT if pretrained else None)
        f = base.features
        self.s8 = nn.Sequential(f[0], f[1], f[2], f[3])   # 256 ch, /8
        self.s16 = nn.Sequential(f[4], f[5])              # 512 ch, /16
        self.s32 = nn.Sequential(f[6], f[7])              # 1024 ch, /32

        self.lat32 = nn.Conv2d(1024, 256, 1)
        self.lat16 = nn.Conv2d(512, 256, 1)
        self.lat8 = nn.Conv2d(256, 256, 1)
        self.fpn_fuse = block(256, 256)

        self.cam_mlp = nn.Sequential(
            nn.Linear(21, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 256),
        )
        self.depth_ctx = nn.Sequential(
            block(256, 256),
            nn.Conv2d(256, D_BINS + CTX_CH, 1),
        )

        # BEV U-Net (64 context + 1 log1p(mass))
        self.e0 = nn.Sequential(block(CTX_CH + 1, 96), ResBlock(96))
        self.e1 = nn.Sequential(block(96, 160, 2), ResBlock(160))
        self.e2 = nn.Sequential(block(160, 256, 2), ResBlock(256), ResBlock(256))
        self.u1 = nn.Sequential(block(256 + 160, 160), ResBlock(160))
        self.u0 = nn.Sequential(block(160 + 96, 96), ResBlock(96))
        self.head = nn.Sequential(block(96, 48), nn.Conv2d(48, 1, 1))

        # Hybrid depth bins: dense near/mid, smooth up to 155m
        lin = torch.linspace(1.0, 155.0, D_BINS)
        log = torch.exp(torch.linspace(torch.log(torch.tensor(1.0)), torch.log(torch.tensor(155.0)), D_BINS))
        depths = 0.65 * lin + 0.35 * log
        self.register_buffer("depths", depths, persistent=False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def splat(self, depth_prob, ctx, k, t, keep):
        # depth_prob: (B, V, D, fh, fw), ctx: (B, V, C, fh, fw)
        b, v, d, fh, fw = depth_prob.shape
        device = depth_prob.device
        u = (torch.arange(fw, device=device, dtype=torch.float32) + 0.5) * 8.0 - 0.5
        vv = (torch.arange(fh, device=device, dtype=torch.float32) + 0.5) * 8.0 - 0.5
        dd = self.depths.to(device=device, dtype=torch.float32)
        dg, vg, ug = torch.meshgrid(dd, vv, u, indexing="ij")  # (D, fh, fw)
        pts_img = torch.stack([ug * dg, vg * dg, dg], dim=-1).reshape(-1, 3)  # (N, 3)

        k_inv = torch.linalg.inv(k.float())  # (B, V, 3, 3)
        t_inv = torch.linalg.inv(t.float())  # (B, V, 4, 4)
        # cam coords: (B, V, N, 3)
        pts_cam = torch.einsum("bvij,nj->bvni", k_inv, pts_img)
        r_inv = t_inv[..., :3, :3]
        t_tr = t_inv[..., :3, 3]
        pts_car = torch.einsum("bvij,bvnj->bvni", r_inv, pts_cam) + t_tr[:, :, None, :]

        ix = torch.floor(pts_car[..., 0] * (ROWS / 150.0)).long()
        iy = torch.floor((pts_car[..., 1] + 50.0) * (COLS / 100.0)).long()
        z = pts_car[..., 2]
        valid = (
            (ix >= 0) & (ix < ROWS) &
            (iy >= 0) & (iy < COLS) &
            (z >= -3.0) & (z <= 5.0) &
            keep[:, :, None]
        )

        flat_idx = (ix * COLS + iy).clamp(0, ROWS * COLS - 1)  # (B, V, N)
        flat_idx = flat_idx.reshape(b, -1)  # (B, V*N)
        valid_f = valid.reshape(b, -1).float()  # (B, V*N)

        # (B, V, D, fh, fw) -> (B, V*N)
        dp = depth_prob.reshape(b, -1) * valid_f
        # (B, V, C, fh, fw) -> (B, C, V*N)
        ctx_rep = ctx.unsqueeze(3).expand(b, v, CTX_CH, d, fh, fw).permute(0, 2, 1, 3, 4, 5).reshape(b, CTX_CH, -1)
        weighted = ctx_rep * dp[:, None, :]

        bev_feat = torch.zeros(b, CTX_CH, ROWS * COLS, device=device, dtype=torch.float32)
        bev_mass = torch.zeros(b, 1, ROWS * COLS, device=device, dtype=torch.float32)
        bev_feat.scatter_add_(2, flat_idx[:, None, :].expand(-1, CTX_CH, -1), weighted)
        bev_mass.scatter_add_(2, flat_idx[:, None, :], dp[:, None, :])

        bev_feat = bev_feat / bev_mass.clamp_min(1e-4)
        bev = torch.cat([bev_feat, torch.log1p(bev_mass)], dim=1).reshape(b, CTX_CH + 1, ROWS, COLS)
        return bev

    def forward(self, image, k, t, keep):
        b, v, _, h, w = image.shape
        x = (image.flatten(0, 1).float() / 255.0 - self.mean) / self.std
        f8 = self.s8(x)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        p16 = self.lat16(f16) + resize(self.lat32(f32), f16)
        p8 = self.fpn_fuse(self.lat8(f8) + resize(p16, f8))

        cam_vec = torch.cat([k.float().flatten(-2), t.float()[..., :3, :].flatten(-2)], dim=-1)
        cam_emb = self.cam_mlp(cam_vec.reshape(b * v, 21))[:, :, None, None]
        dc = self.depth_ctx(p8 + cam_emb)

        with torch.amp.autocast(image.device.type, enabled=False):
            dc = dc.float()
            depth_prob = dc[:, :D_BINS].softmax(dim=1).reshape(b, v, D_BINS, dc.shape[-2], dc.shape[-1])
            ctx = dc[:, D_BINS:].reshape(b, v, CTX_CH, dc.shape[-2], dc.shape[-1])
            bev = self.splat(depth_prob, ctx, k, t, keep)

        e0 = self.e0(bev)
        e1 = self.e1(e0)
        e2 = self.e2(e1)
        u1 = self.u1(torch.cat([e1, resize(e2, e1)], dim=1))
        u0 = self.u0(torch.cat([e0, resize(u1, e0)], dim=1))
        return self.head(u0)
