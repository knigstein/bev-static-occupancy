import copy, hashlib, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import Frames, mirror
from model import LSSv2, warmup

ROOT = Path("/kaggle/temp/lss_data")
OUT = Path("/kaggle/working/lss_v2_512")
EPOCHS = 9
ACCUM = 2
ANCHOR = 0.32
THRESHOLDS = np.arange(11, 19, dtype=np.float32) / 40

def loader(ds, shuffle=False, workers=2):
    return DataLoader(ds, batch_size=2, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)

def move(batch, device="cuda"):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

def forward(net, b):
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=b["image"].is_cuda):
        return net(*(b[k] for k in ("image", "k", "t", "keep"))).float()

def objective(logits, grid):
    valid, target = grid != 255, (grid == 1).float()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = logits.sigmoid()
    hit = (prob * target).sum()
    union = ((prob + target - prob * target) * valid).sum()
    return bce[valid].sum() / valid.sum().clamp(min=1) + 0.5 * (1 - (hit + 1) / (union + 1))

@torch.no_grad()
def update_ema(ema, raw, step):
    decay = min(0.997, step / (step + 10))
    torch._foreach_lerp_(list(ema.parameters()), list(raw.parameters()), 1 - decay)

@torch.inference_mode()
def predict(net, b):
    prob = (forward(net, b).sigmoid() + forward(net, mirror(b)).sigmoid().flip(-1)) * 0.5
    if not torch.isfinite(prob).all():
        raise FloatingPointError("Non-finite TTA probabilities")
    return prob

def partitions(train, val):
    keys = lambda f: list(f[["rover", "ride_date"]].itertuples(index=False, name=None))
    seen, vk = set(keys(train)), keys(val)
    fresh = sorted(set(vk) - seen, key=lambda k: hashlib.sha256(repr(k).encode()).digest())
    roles = {key: ("select", "calibrate", "select", "audit")[i % 4] for i, key in enumerate(fresh)}
    return np.array([roles.get(key, "overlap") for key in vk])

@torch.inference_mode()
def evaluate(net, batches, device="cuda"):
    net.eval()
    probs, labels = [], []
    for b in batches:
        labels.append(b["grid"].numpy())
        probs.append(predict(net, move(b, device)).cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels)

def iou(p, g, t):
    pred = p >= t
    return float((pred & (g == 1)).sum() / max(1, ((g == 1) | (pred & (g == 0))).sum()))

def calibrate(p, g, roles):
    cal = roles == "calibrate"
    scores = np.array([iou(p[cal], g[cal], t) for t in THRESHOLDS])
    plateau = THRESHOLDS[scores >= scores.max() - 0.001]
    thr = float(min(plateau, key=lambda t: abs(t - ANCHOR)))
    rep = {r: round(iou(p[roles == r], g[roles == r], thr), 4) for r in np.unique(roles)}
    rep["all_val"] = round(iou(p, g, thr), 4)
    print("IoU by split:", rep, "thr:", thr, flush=True)
    aud = roles == "audit"
    dist = (np.arange(188) + 0.5) * 150 / 188
    bands = {f"audit_{lo}_{hi}m": round(iou(p[aud][:, :, (dist >= lo) & (dist < hi)],
                                            g[aud][:, :, (dist >= lo) & (dist < hi)], thr), 4)
             for lo, hi in ((0, 30), (30, 60), (60, 150))}
    print("Audit distance bands:", bands, flush=True)
    return thr, {**rep, **bands}

def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

def main():
    warmup()
    torch.manual_seed(472); random.seed(472); np.random.seed(472)
    OUT.mkdir(parents=True, exist_ok=True)

    fit = Frames(ROOT, "train", True)
    val = Frames(ROOT, "val")
    roles = partitions(fit.info, val.info)
    selected = loader(Subset(val, np.flatnonzero(roles == "select")))
    batches = loader(fit, True)

    raw = LSSv2(pretrained=True).cuda()
    net = nn.DataParallel(raw)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    evaluator = nn.DataParallel(ema)

    bb_params = [p for n, p in raw.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in raw.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb_params}, {"params": head_params}], lr=3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)

    best, opt_step, bad = -1.0, 0, 0
    start = 1
    last = OUT / "last.pt"
    if last.exists():
        st = torch.load(last, map_location="cpu", weights_only=False)
        raw.load_state_dict(st["raw"]); ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        start, opt_step, best = st["epoch"] + 1, st["opt_step"], st["best"]
        del st
        print("resume from epoch", start, flush=True)
    for epoch in range(start, EPOCHS + 1):
        t0 = time.monotonic()
        net.train()
        total = 0.0
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(batches):
            progress = epoch - 1 + i / len(batches)
            if progress < 0.5:
                scale = 0.1 + 1.8 * progress
            else:
                scale = 0.05 + 0.95 * (1 + math.cos(math.pi * (progress - 0.5) / max(0.5, EPOCHS - 0.5))) / 2
            for group, lr in zip(opt.param_groups, (7e-5, 2.8e-4)):
                group["lr"] = scale * lr

            b = move(b)
            loss = objective(forward(net, b), b["grid"])
            if not torch.isfinite(loss):
                bad += 1
                print(f"non-finite loss: epoch {epoch} step {i}, skipped ({bad})", flush=True)
                if bad > 20:
                    raise FloatingPointError("Too many non-finite losses")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / ACCUM).backward()
            total += loss.item()

            if (i + 1) % ACCUM == 0 or (i + 1) == len(batches):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(raw.parameters(), 5.0)
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= prev:
                    opt_step += 1
                    update_ema(ema, raw, opt_step)

        p, g = evaluate(evaluator, selected)
        score = iou(p, g, ANCHOR)
        print(f"epoch {epoch}/{EPOCHS} | loss={total/len(batches):.4f} | select@{ANCHOR}={score:.4f} | {round(time.monotonic()-t0)}s", flush=True)
        if score > best:
            best = score
            save(dict(ema=ema.state_dict(), epoch=epoch, horizon=EPOCHS, best=best), OUT / "best.pt")
        save(dict(raw=raw.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                  scaler=scaler.state_dict(), epoch=epoch, opt_step=opt_step, best=best), OUT / "last.pt")

    best_state = torch.load(OUT / "best.pt", map_location="cpu", weights_only=False)
    ema.load_state_dict(best_state["ema"])
    p, g = evaluate(evaluator, loader(val))
    thr, rep = calibrate(p, g, roles)
    np.savez_compressed(OUT / "val_probabilities.npz", prob=p.astype(np.float16), grid=g,
                        role=roles, frame=val.info["header_ts"].to_numpy(), epoch=best_state["epoch"])
    save(dict(best_state, threshold=thr, metrics=rep), OUT / "best.pt")
    print("Training complete. Outputs saved to", OUT, flush=True)

if __name__ == "__main__":
    main()
