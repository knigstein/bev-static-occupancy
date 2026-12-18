import torch
import torch.nn.functional as F
from torch import nn

from common import evaluation, model
from targets import depth_loss, prior, schedule


class Student(model.LSSv2):
    def __init__(self, cfg, pretrained=False):
        super().__init__(pretrained)
        if cfg.get("fb"):
            self.refine = nn.Conv2d(3, 1, 1)
            nn.init.zeros_(self.refine.weight)
            nn.init.zeros_(self.refine.bias)
        if cfg.get("aux"):
            self.auxiliary = nn.Conv2d(32, 1, 1)
            self.bev_decoder.output[0].register_forward_hook(self.capture)

    def capture(self, module, args, out):
        self.features = out

    def _depth_and_context(self, feat, cam_ids):
        logits, ctx = super()._depth_and_context(feat, cam_ids)
        self.z = logits
        return logits, ctx

    def forward(self, image, k, t, keep, training_outputs=False):
        out = super().forward(image, k, t, keep)
        z = self.z
        del self.z
        aux = None
        if hasattr(self, "auxiliary"):
            if training_outputs:
                aux = self.auxiliary(self.features)
            del self.features
        if hasattr(self, "refine"):
            with torch.autocast(image.device.type, enabled=False):
                support = backward_support(
                    z.float(), self.depths, k.float(), t.float(), keep
                )
            out = out + self.refine(support)
        return (out, z, aux) if training_outputs else out


def backward_support(z, bins, k, t, keep):
    # Project three heights into the camera probability volumes at fractional bin index.
    n = z.shape[0]
    x, y, h = torch.meshgrid(
        model.row_centers().to(z),
        (torch.arange(126, device=z.device) + 0.5) * 100 / 126 - 50,
        z.new_tensor([0.4, 1.2, 2.0]),
        indexing="ij",
    )
    points = torch.stack([x, y, h, torch.ones_like(x)]).flatten(1)
    cam = t.reshape(n, 4, 4)[:, :3] @ points
    d = cam[:, 2]
    uv = k.reshape(n, 3, 3) @ cam
    u, v = (uv[:, :2] / d[:, None].clamp_min(0.01)).unbind(1)
    i = torch.searchsorted(bins, d.contiguous()).clamp(1, len(bins) - 1)
    idx = i - 1 + (d - bins[i - 1]) / (bins[i] - bins[i - 1])
    grid = torch.stack(
        [(u + 0.5) / 384 - 1, (v + 0.5) / 192 - 1, (idx + 0.5) * 2 / len(bins) - 1], -1
    )
    support = F.grid_sample(
        z.softmax(1)[:, None], grid.view(n, 188, 126, 3, 3), align_corners=False
    )
    return (
        (support.view(-1, 4, 188, 126, 3) * keep[..., None, None, None])
        .sum(1)
        .permute(0, 3, 1, 2)
    )


def lovasz(out, gt):
    mask = gt != 255
    y = gt[mask].float()
    if not y.numel():
        return out.sum() * 0
    errors, order = (1 - out[mask] * (2 * y - 1)).sort(descending=True)
    y = y[order]
    j = 1 - (y.sum() - y.cumsum(0)) / (y.sum() + (1 - y).cumsum(0)).clamp_min(1)
    return errors.relu() @ torch.diff(j, prepend=j.new_zeros(1))


def losses(pred, b, cfg, f):
    out, z, aux = pred
    occ = evaluation.objective(out, b["grid"])
    loss = occ
    stats = dict(occupancy=occ.detach())
    if cfg["weight"] or cfg.get("geometry"):
        depth, geo, s = depth_loss(z, b, cfg)
        weighted = schedule(cfg, f) * depth
        loss = loss + weighted + cfg.get("geometry", 0) * geo
        stats.update(
            s, depth=depth.detach(), weighted=weighted.detach(), geometry=geo.detach()
        )
    if cfg.get("lovasz"):
        loss = loss + cfg["lovasz"] * lovasz(out.float(), b["grid"])
    if cfg.get("aux"):
        density = torch.stack(
            [prior(*a)[0] for a in zip(b["depth"], b["k"], b["t"], b["conf"])]
        )
        mask = (density > 0) & (b["grid"][:, 0] != 255)
        loss = loss + cfg["aux"] * (
            (aux[:, 0].float() - density.log1p()).abs() * mask
        ).sum() / mask.sum().clamp_min(1)
    return loss, stats
