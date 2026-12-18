"""One torchrun job. Configuration and data provenance are supplied by run.py."""

import argparse
import contextlib
import csv
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import psutil
import torch
import torch.distributed as dist
import torch.utils.checkpoint
from torch.utils.data import DataLoader, DistributedSampler, Subset

from cache import Cache, Cached
from common import OUT, ROOT, data, evaluation, read, roles, write
from scoring import score
from student import Student, losses


def restore(path):
    s = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if (
        "model" not in s
        and s.get("stage") == "validate"
        and isinstance(s.get("ema"), dict)
    ):
        s["model"] = s["ema"]
    return s


def init_weights(net, state):
    weights = state["model"]
    if not torch.allclose(net.depths.cpu(), weights["depths"], atol=1e-5, rtol=1e-6):
        raise ValueError("depth lattice mismatch")
    missing, extra = net.load_state_dict(weights, strict=False)
    if extra or any(not k.startswith(("refine.", "auxiliary.")) for k in missing):
        raise ValueError((missing, extra))


def save(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def loader(ds, cfg, sampler=None):
    w = cfg["workers"]
    return DataLoader(
        ds,
        batch_size=cfg["batch"],
        sampler=sampler,
        num_workers=w,
        prefetch_factor=1 if w else None,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(42),
    )


def run(folder, limit, seconds, cpu=False):
    cfg = read(folder / "config.yaml")
    smoke = cfg.get("smoke")
    if not smoke:
        if (
            not read(OUT / "preflight.json")["passed"]
            or not read(OUT / "profile.json")["passed"]
        ):
            raise RuntimeError("preflight required")
    rank = int(os.environ["LOCAL_RANK"])
    if cpu and not smoke:
        raise ValueError("CPU only for smoke")
    if not cpu:
        torch.cuda.set_device(rank)
    device = torch.device("cpu") if cpu else torch.device("cuda", rank)
    if cpu:
        dist.init_process_group(
            "gloo",
            init_method=(folder / f"init{limit}").as_uri(),
            world_size=2,
            rank=rank,
            timeout=timedelta(seconds=40),
        )
    else:
        dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    world = dist.get_world_size()
    if world != 2:
        raise RuntimeError("two ranks required")
    torch.manual_seed(cfg["seed"])
    start = time.monotonic()
    last = folder / "last.pt"
    if smoke and not cpu:
        tmp = Path("/kaggle/temp") / OUT.name / "smoke"
        tmp.mkdir(parents=True, exist_ok=True)
        last = tmp / "last.pt"
    resume = last.exists()
    raw = Student(cfg, pretrained=not resume and not cfg["source"])
    if not resume and cfg["source"]:
        init_weights(raw, restore(cfg["source"]))
    raw.backbone.checkpoint = True
    raw.to(device)
    net = torch.nn.parallel.DistributedDataParallel(
        raw, device_ids=None if cpu else [rank], gradient_as_bucket_view=True
    )
    train = data.Frames(ROOT, "train")
    val = data.Frames(ROOT, "val")
    selected = (roles(train.info, val.info) == "select").nonzero()[0].tolist()
    cached = Cached(
        train,
        Cache(folder.parent / cfg["cache"])
        if cfg["weight"] or cfg.get("aux") or cfg.get("geometry")
        else None,
        yaw=cfg.get("bda", False),
    )
    ds = Subset(cached, list(range(12))) if smoke else cached
    sampler = DistributedSampler(ds, seed=cfg["seed"])
    valid = loader(Subset(val, selected[:2] if smoke else selected), cfg)
    steps = math.ceil(len(sampler) / cfg["batch"])
    accum = cfg["accum"]
    horizon = cfg["epochs"] * math.ceil(steps / accum)
    opt = torch.optim.AdamW(
        [
            dict(params=raw.backbone.parameters(), lr=cfg["lr"]),
            dict(params=raw.head_parameters(), lr=cfg["head_lr"]),
        ],
        weight_decay=1e-4,
    )

    def factor(i):
        f = i / horizon
        return min(1, 0.1 + f / 0.08) * (0.1 + 0.9 * (1 + math.cos(math.pi * f)) / 2)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=not cpu)
    epoch = offset = step = skips = streak = 0
    best = -1.0
    elapsed = 0.0
    torch.manual_seed(cfg["seed"] + rank)
    history = []
    if resume:
        s = restore(last)
        if s["config"] != cfg:
            raise ValueError("resume configuration differs")
        for obj, key in [
            (raw, "model"),
            (opt, "optimizer"),
            (sched, "scheduler"),
            (scaler, "scaler"),
        ]:
            obj.load_state_dict(s[key])
        epoch, offset, step, skips, streak, best, elapsed, history = [
            s[k]
            for k in (
                "epoch",
                "offset",
                "step",
                "skips",
                "streak",
                "best",
                "elapsed",
                "history",
            )
        ]
        cpu_rng, gpu = s["rng"][rank]
        torch.set_rng_state(cpu_rng)
        if not cpu:
            torch.cuda.set_rng_state(gpu)
        del s

    def checkpoint():
        states = [None] * world
        dist.all_gather_object(
            states, (torch.get_rng_state(), None if cpu else torch.cuda.get_rng_state())
        )
        if not rank:
            save(
                last,
                dict(
                    config=cfg,
                    epoch=epoch,
                    offset=offset,
                    step=step,
                    skips=skips,
                    streak=streak,
                    best=best,
                    elapsed=elapsed + time.monotonic() - start,
                    history=history,
                    rng=states,
                    model=raw.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    scaler=scaler.state_dict(),
                ),
            )
            write(
                folder / "metrics.json",
                dict(history=history, best=best, epoch=epoch, step=step, offset=offset),
            )
        dist.barrier()

    def norm(module):
        return torch.stack(
            [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
        ).norm()

    process = psutil.Process()

    def report(extra):
        values = torch.tensor(
            [
                0 if cpu else torch.cuda.max_memory_allocated(),
                process.memory_info().rss,
            ],
            device=device,
        )
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        if not rank:
            write(
                folder / "resource_profile.json",
                dict(
                    peak_gpu=int(values[0]),
                    rss=int(values[1]),
                    duration=elapsed + time.monotonic() - start,
                    skipped=skips,
                    scale=scaler.get_scale(),
                    **extra,
                ),
            )

    while epoch < limit:
        sampler.set_epoch(epoch)
        cached.epoch = epoch
        indices = list(sampler)[offset * cfg["batch"] :]
        net.train()
        opt.zero_grad(set_to_none=True)
        tick = time.monotonic()
        first = offset
        for i, b in enumerate(loader(ds, cfg, indices), start=offset):
            b = evaluation.move(b, device)
            sync = (i + 1) % accum == 0 or i + 1 == steps
            with contextlib.nullcontext() if sync else net.no_sync():
                with torch.autocast("cuda", dtype=torch.float16, enabled=not cpu):
                    pred = net(
                        *(b[k] for k in ("image", "k", "t", "keep")),
                        training_outputs=True,
                    )
                total, stats = losses(pred, b, cfg, (step + 1) / horizon)
                bad = (~torch.isfinite(total)).int()
                dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                if bad.item():
                    report(dict(error="nonfinite loss", step=step))
                    raise FloatingPointError("loss")
                scaler.scale(total / min(accum, steps - i // accum * accum)).backward()
            if not sync:
                continue
            scaler.unscale_(opt)
            scale = scaler.get_scale()
            log = step % 25 == 0 or smoke or i == steps - 1
            if log:
                stats.update(
                    head_norm=norm(raw.depth_ctx),
                    backbone_norm=norm(raw.backbone),
                    total=total.detach(),
                )
            if step < cfg["freeze_steps"]:
                for p in raw.backbone.parameters():
                    p.grad = None
            gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() < scale:
                skips += 1
                streak += 1
                if streak >= 4:
                    report(dict(error="AMP overflow", step=step))
                    raise FloatingPointError("consecutive AMP overflow")
            else:
                if not torch.isfinite(gn):
                    raise FloatingPointError("gradient norm")
                streak = 0
                sched.step()
                step += 1
            offset = i + 1
            if log:
                values = torch.stack([x.float() for x in stats.values()])
                dist.all_reduce(values)
                if not rank:
                    row = dict(
                        epoch=epoch + 1,
                        offset=offset,
                        step=step,
                        skips=skips,
                        scale=scaler.get_scale(),
                        lr=sched.get_last_lr()[0],
                        **dict(zip(stats, (values / world).tolist())),
                    )
                    p = folder / "training_log.csv"
                    with p.open("a") as f:
                        writer = csv.DictWriter(f, fieldnames=row)
                        if f.tell() == 0:
                            writer.writeheader()
                        writer.writerow(row)
            if (offset // accum) % 100 == 0 or offset == steps:
                duration = (time.monotonic() - tick) / (offset - first)
                report(
                    dict(
                        seconds_per_iteration=duration,
                        estimated_epoch_train=duration * steps,
                        estimated_train=duration * steps * cfg["epochs"],
                    )
                )
                if not rank:
                    print(
                        folder.name,
                        epoch + 1,
                        offset,
                        step,
                        round(duration, 3),
                        flush=True,
                    )
                stop = torch.tensor(
                    int(time.monotonic() - start >= seconds), device=device
                )
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if stop.item() or (offset // accum) % 500 == 0 and offset != steps:
                    checkpoint()
                if stop.item():
                    dist.destroy_process_group()
                    return
        epoch += 1
        offset = 0
        if not rank:
            metrics = score(raw, valid, device)
            value = metrics["global_stats"]["iou"]
            history.append(metrics)
            if value > best:
                best = value
                save(
                    folder / "best.pt",
                    dict(
                        model=raw.state_dict(),
                        config=cfg,
                        epoch=epoch,
                        stage="select",
                        metrics=metrics,
                    ),
                )
            print(folder.name, epoch, value, flush=True)
        checkpoint()
        if not rank:
            resources = read(folder / "resource_profile.json")
            resources.update(
                duration=elapsed + time.monotonic() - start,
                epoch_seconds=time.monotonic() - tick,
            )
            write(folder / "resource_profile.json", resources)
    if smoke:
        if step < 2:
            raise RuntimeError("insufficient successful AMP steps")
        if not rank:
            raw.load_state_dict(restore(folder / "best.pt")["model"])
            test = data.Frames(ROOT, "test")
            test.info = test.info.iloc[:2]
            evaluation.submit(
                raw,
                loader(test, cfg),
                device,
                0.365,
                folder / "smoke.zip",
                test.info.to_csv().encode(),
                2,
            )
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("limit", type=int)
    p.add_argument("seconds", type=int)
    args = p.parse_args()
    run(OUT / args.name, args.limit, args.seconds)
