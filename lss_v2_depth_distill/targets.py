import math

import torch
import torch.nn.functional as F

from common import cloud, model, rays, transform


def edges(device="cpu"):
    return torch.cat(
        [
            torch.logspace(0, math.log10(40), 65, device=device)[:-1],
            torch.linspace(40, 160, 49, device=device),
        ]
    )


def distribution(
    d, e, hard=False, relative=0.05, minimum=0.5, width_factor=0.25, uncertainty=1.0
):
    d = d.detach().float()
    valid = (d >= e[0]) & (d < e[-1])
    d = torch.where(valid, d, e[0])
    idx = torch.bucketize(d.contiguous(), e[1:-1], right=True)
    if hard:
        return F.one_hot(idx, len(e) - 1).float() * valid[..., None]
    sigma = (
        torch.maximum(
            (relative * d).clamp_min(minimum), width_factor * (e[idx + 1] - e[idx])
        )
        * uncertainty
    )
    cdf = torch.special.ndtr((e - d[..., None]) / sigma[..., None].clamp_min(1e-5))
    q = cdf.diff().clamp_min(0)
    mass = q.sum(-1, keepdim=True)
    return torch.where(valid[..., None] & (mass > 1e-5), q / mass.clamp_min(1e-5), 0.0)


@torch.no_grad()
def consistency(d, k, t, tau=0.12):
    # One scene, four cameras. A negative value denotes no visible match.
    xyz = cloud(d, k, t)
    K = transform(k, (384, 768), d.shape[-2:])
    n, h, w = d.shape
    total = torch.zeros_like(d).flatten(1)
    count = torch.zeros_like(total)
    for j in range(n):
        cam = t[j, :3, :3] @ xyz + t[j, :3, 3:]
        z = cam[:, 2]
        u, v = (
            ((K[j] @ cam)[:, :2] / z[:, None].clamp_min(1e-6)).round().long().unbind(1)
        )
        mask = (z > 0) & (d.flatten(1) > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        mask[j] = False
        idx = (u + w * v).clamp(0, h * w - 1)
        ref = d[j].flatten()[idx]
        front = (
            torch.full_like(z, float("inf"))
            .scatter_reduce_(1, idx, z.masked_fill(~mask, float("inf")), "amin")
            .gather(1, idx)
        )
        mask &= (ref > 0) & (z <= front * 1.03 + 0.1) & (z <= ref * 1.08 + 0.25)
        delta = (z.clamp_min(0.01).log() - ref.clamp_min(0.01).log()).abs()
        total += mask * torch.exp(-delta / tau)
        count += mask
    return torch.where(count > 0, total / count.clamp_min(1), -1).view_as(d)


def prior(d, k, t, conf):
    x, y, z = cloud(d, k, t).unbind(1)
    r, c = model.cells(x, y)
    mask = (
        (d.flatten(1) > 0)
        & (r >= 0)
        & (r < 188)
        & (c >= 0)
        & (c < 126)
        & (z > 0.3)
        & (z < 3)
    )
    idx = r[mask] * 126 + c[mask]
    return torch.stack(
        [
            x.new_zeros(188 * 126).scatter_add_(0, idx, a[mask]).view(188, 126)
            for a in (torch.ones_like(z), conf.flatten(1), z)
        ]
    )


def patches(x, h, w):
    n, H, W = x.shape
    return x.view(n, h, H // h, w, W // w).transpose(2, 3).reshape(n, h, w, -1)


@torch.no_grad()
def representatives(d, c, h, w, mode):
    a, b = patches(d, h, w), patches(c, h, w)
    if mode == "nearest":
        i = (d.size(1) // h // 2) * (d.size(2) // w) + d.size(2) // w // 2
        return [(a[..., i], b[..., i])]
    if mode == "min":
        i = a.masked_fill(b <= 0, float("inf")).argmin(-1, keepdim=True)
        return [(a.gather(-1, i).squeeze(-1), b.gather(-1, i).squeeze(-1))]
    if mode not in ("median", "mixture"):
        raise ValueError(mode)
    s, i = a.sort(-1)
    weight = b.gather(-1, i)
    cum = weight.cumsum(-1)
    total = cum[..., -1:]
    fractions = (0.25, 0.75) if mode == "mixture" else (0.5,)
    return [
        (
            s.gather(
                -1, (cum < total * q).sum(-1, keepdim=True).clamp_max(s.size(-1) - 1)
            ).squeeze(-1),
            b.mean(-1) / len(fractions),
        )
        for q in fractions
    ]


def depth_loss(logits, batch, cfg):
    with torch.autocast(logits.device.type, enabled=False):
        p = logits.float().permute(0, 2, 3, 1)
        n, h, w, _ = p.shape
        d = batch["depth"].detach().float().reshape(n, *batch["depth"].shape[-2:])
        valid = (d >= 1) & (d <= 155)
        d = torch.where(valid, d, 0.0)
        c = valid.float()
        if cfg.get("confidence"):
            c *= batch["conf"].detach().reshape_as(d).nan_to_num().clamp(0, 1)
        if cfg.get("cross"):
            match = batch["cross"].detach().reshape_as(d)
            c *= torch.where(match >= 0, match, 1.0)
        e = edges(p.device)
        centers = (e[1:] + e[:-1]) / 2
        logp = p.log_softmax(-1)
        prob = logp.detach().exp()
        expected = (prob * centers).sum(-1)
        entropy = -(prob * logp.detach()).sum(-1).mean()
        del prob
        geo = cfg.get("geometry", 0)
        if geo:
            R = torch.linalg.inv(batch["t"].reshape(n, 4, 4))[:, :2, :3]
            scale = (R @ rays(batch["k"].reshape(n, 3, 3), h, w)).norm(dim=1).view(
                n, h, w
            ) / 0.8
            student = (logp.exp() * centers).sum(-1)
        loss = den = g = err = 0.0
        for mu, weight in representatives(d, c, h, w, cfg.get("patch", "nearest")):
            q = distribution(
                mu,
                e,
                cfg.get("hard", False),
                cfg.get("sigma", 0.05),
                cfg.get("minimum", 0.5),
                cfg.get("width_factor", 0.25),
                1 + 0.5 * (1 - weight * (2 if cfg.get("patch") == "mixture" else 1))
                if cfg.get("confidence")
                else 1.0,
            )
            weight = weight * (q.sum(-1) > 0) * (1 + cfg.get("far", 0) * (mu >= 60))
            loss = loss - ((q * logp).sum(-1) * weight).sum()
            den = den + weight.sum()
            err = err + ((expected - mu).abs() * weight).sum()
            if geo:
                g = (
                    g
                    + (
                        weight
                        * F.smooth_l1_loss(
                            (student - mu) * scale / (1 + 0.05 * mu),
                            torch.zeros_like(mu),
                            reduction="none",
                        )
                    ).sum()
                )
        den = den + 1e-6
        stats = dict(
            entropy=entropy,
            mae_proxy=err / den,
            rejected=(~valid).sum(),
            confidence=c.mean(),
            logit_min=p.detach().min(),
            logit_max=p.detach().max(),
        )
        for i, v in enumerate(valid.float().view(-1, 4, *d.shape[-2:]).mean((0, 2, 3))):
            stats[f"coverage{i}"] = v
        for lo in range(0, 150, 30):
            stats[f"z{lo}"] = ((d >= max(1, lo)) & (d < lo + 30)).float().mean()
        return loss / den, g / den, stats


def schedule(cfg, f):
    warm = cfg.get("warm", 0.08)
    tail = cfg.get("decay", 0.0)
    return cfg["weight"] * min(
        1, f / warm if warm else 1, (1 - f) / tail if tail else 1
    )
