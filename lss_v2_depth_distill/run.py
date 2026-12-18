import argparse
import subprocess
import sys
import time

import numpy as np
import torch

from cache import Cache, manifest
from common import CACHE, HERE, OUT, ROOT, data, digest, read, roles, write
from prepare import G, discover, install, space
from scoring import score
from student import Student
from teacher import REV, spec
from train_ud import loader, restore

matrix = read(HERE / "experiments.json")
discovery = OUT / "discovery.json"
pre = OUT / "preflight.json"
choice = OUT / "choice.json"
profile = OUT / "profile.json"
defaults = matrix["defaults"]


def torchrun(script, *args):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(HERE / script),
            *map(str, args),
        ],
        check=True,
    )


def lock(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"configuration changed: {path}")
    write(path, obj)


def config(name, cache, override=None):
    info = read(discovery)
    cfg = defaults | matrix.get(name, {}) | (override or {})
    cfg.update(
        source=info["source"],
        datasets=info["datasets"],
        cache=str(cache),
        manifest=read(cache / "manifest.json"),
        git=None,
        code=digest(b"".join(p.read_bytes() for p in sorted(HERE.glob("*.py")))),
        protocol="train-only-v1",
    )
    if info["source"]:
        cfg["source_meta"] = info["inventory"][info["source"]]
    else:
        cfg.update(lr=0.0001, head_lr=0.0005, epochs=10)
    return cfg


def job(name, cfg, limit, seconds, force=False):
    folder = OUT / name
    path = folder / "config.yaml"
    if folder.exists() and not path.exists():
        raise FileExistsError(folder)
    lock(path, cfg)
    metric = folder / "metrics.json"
    if not force and metric.exists() and read(metric)["epoch"] >= limit:
        return
    space(OUT, int((0.9 if (folder / "last.pt").exists() else 1.35) * G))
    if not cfg["source"] and not (folder / "last.pt").exists():
        from torchvision.models import ConvNeXt_Base_Weights

        ConvNeXt_Base_Weights.IMAGENET1K_V1.get_state_dict(
            progress=True, check_hash=True
        )
    torchrun("train_ud.py", name, limit, seconds)
    if read(metric)["epoch"] < limit:
        raise SystemExit("Time limit reached. Resume with the same cell.")


def workers(path, n, batch, pilot=False):
    torchrun("worker.py", path, n, batch, "pilot" if pilot else "cache")
    return [read(path / f"worker{r}.json") for r in range(2)]


def teacher_meta(name, args):
    install(name)
    return spec(name, (args.height, args.width)) | dict(flip=args.flip)


def smoke(args):
    if (OUT / ".ud-v1").exists():
        write(pre, dict(passed=False))
    info = discover()
    write(pre, dict(passed=False))
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(HERE / "test_distill.py")],
        check=True,
    )
    root = OUT / "smoke_cache_v2"
    meta = teacher_meta(args.teachers[0], args)
    manifest(root, meta)
    workers(root, 12, args.teacher_batch)
    cache = Cache(root)
    ds = data.Frames(ROOT, "train")
    for i in range(12):
        d = cache.get(cache.key(ds, i, ds[i]))["depth"]
        if ((d > 0).float().mean((1, 2)) < 0.02).any():
            raise ValueError("teacher coverage")
    cfg = config("E3", root, dict(smoke=True))
    cfg.update(epochs=1, batch=1, accum=1)
    job("smoke", cfg, 1, 3600, True)
    job("smoke", cfg, 1, 3600, True)
    report = read(OUT / "smoke/resource_profile.json")
    write(
        pre,
        dict(
            passed=True,
            smoke=report,
            source=info["source"],
            teacher=meta,
            datasets=info["datasets"],
        ),
    )
    print(read(pre))


def pilot(args):
    results = []
    for name in args.teachers:
        meta = teacher_meta(name, args)
        folder = OUT / ("pilot_" + name.split("/")[-1])
        manifest(folder, meta)
        if not (folder / "pilot.json").exists():
            workers_out = workers(folder, 64, args.teacher_batch, True)
            records = sum([w["records"] for w in workers_out], [])
            summary = {
                k: np.mean([r[k] for r in records], axis=0).tolist()
                for k in records[0]
                if k != "index"
            }
            summary.update(
                meta=meta,
                peak=max(w["peak"] for w in workers_out),
                images_s=4 / summary["seconds"],
                wall_images_s=256 / max(w["seconds"] for w in workers_out),
            )
            # Heuristic screen only, never interpret proxy consistency as depth accuracy.
            summary["score"] = float(
                0.30 * summary["agreement"]
                + 0.2 * summary["resolution"]
                + 0.15 * summary["flip"]
                + 0.1 * summary["far_stability"]
                + 0.1 * summary["bev_precision"]
                + 0.1 * np.mean(summary["coverage"])
                + 0.05 / (1 + summary["road_abs_z"])
                + 0.01 * np.log(summary["images_s"])
            )
            write(folder / "pilot.json", dict(summary=summary, records=records))
        item = read(folder / "pilot.json")["summary"]
        print(item)
        if (
            min(item["coverage"]) > 0.1
            and item["peak"] < 14 * G
            and item["overlap"] > 0.01
            and item["road_points"] > 0
        ):
            results.append(item)
    if not results:
        raise RuntimeError("No viable teacher")
    lock(choice, max(results, key=lambda r: r["score"]))
    print("selected", read(choice)["meta"])


def create(args):
    write(profile, dict(passed=False))
    selected = read(choice)
    meta = selected["meta"]
    if teacher_meta(meta["name"], args) != meta:
        raise ValueError("pilot preprocessing changed")
    manifest(CACHE, meta)
    estimated = int(selected["bytes"] * 4000 * 1.15)
    existing = sum(p.stat().st_size for p in CACHE.glob("*/*.npz"))
    if estimated > args.cache_gib * G:
        raise OSError(f"cache estimate {estimated / G:.2f} GiB")
    free = space(CACHE, max(0, estimated - existing) + args.reserve * G)
    write(
        OUT / "disk.json",
        dict(
            estimated=estimated, existing=existing, free_gib=free, reserve=args.reserve
        ),
    )
    print(read(OUT / "disk.json"), flush=True)
    workers(CACHE, 4000, args.teacher_batch)


def verify():
    write(profile, dict(passed=False))
    manifest(CACHE, read(choice)["meta"])
    cache = Cache(CACHE)
    ds = data.Frames(ROOT, "train")
    total = 0
    bad = []
    coverage = np.zeros(4)
    for i in range(len(ds)):
        row = ds.info.iloc[i]
        a = dict(k=[], t=[])
        from PIL import Image

        for c in data.CAMERAS:
            with Image.open(ds._file(row, c)) as src:
                k = torch.from_numpy(
                    np.load(ds._file(row, c + "/intrinsic_params"))
                ).float()
                a["k"].append(data.resize_k(k, src.width, src.height))
            a["t"].append(
                torch.from_numpy(np.load(ds._file(row, c + "/car_to_cam"))).float()
            )
        key = cache.key(ds, i, {k: torch.stack(v) for k, v in a.items()})
        try:
            d = cache.get(key)["depth"]
            coverage += (d.numpy() > 0).mean((1, 2))
            total += key[0].stat().st_size
        except Exception:
            bad.append(i)
    coverage /= len(ds)
    smoke = read(pre)["smoke"]
    t = smoke["seconds_per_iteration"]
    report = dict(
        passed=not bad and min(coverage.tolist()) > 0.1,
        missing_or_invalid=bad,
        coverage=coverage.tolist(),
        cache_bytes=total,
        manifest=cache.m,
        seconds_per_iteration=t,
        train_seconds_per_epoch=t * 2000,
        estimated_5_epochs=t * 10000,
        recommended_batch_per_gpu=1,
        epochs_in_10h=int(36000 / (t * 2300)),
        peak_memory=smoke["peak_gpu"],
        rss=smoke["rss"],
    )
    write(profile, report)
    print(report)
    if not report["passed"]:
        raise RuntimeError("cache verification")


def best(names):
    return max(names, key=lambda n: read(OUT / n / "metrics.json")["best"])


def experiments(args):
    if not read(profile)["passed"] or read(profile)["manifest"] != manifest(
        CACHE, read(choice)["meta"]
    ):
        raise ValueError("profile")
    start = time.monotonic()

    def launch(name, limit, custom=None):
        seconds = int(args.hours * 3600 - (time.monotonic() - start))
        if seconds < 120:
            raise SystemExit("Session budget exhausted")
        cfg = config(name, CACHE, custom)
        job(name, cfg, min(limit, cfg["epochs"]), seconds)

    if args.action in ("followup", "final"):
        minimum = 2 if read(discovery)["source"] else 3
        for n in ("E0", "E1", "E2", "E3"):
            if read(OUT / n / "metrics.json")["epoch"] < minimum:
                raise RuntimeError("initial incomplete")
    if args.action == "initial":
        for n in ["E0", "E2", "E1", "E3"]:
            launch(n, 2 if read(discovery)["source"] else 3)
    elif args.action == "variant":
        n = args.variant
        if n in ("E6", "E7", "E8", "E9", "E10", "low", "high"):
            source = read(OUT / "shortlist.json")["depth"]
            launch(n, 3, matrix[source] | matrix[n])
        else:
            launch(n, 3)
    elif args.action == "followup":
        if not (OUT / "shortlist.json").exists():

            def rank(n):
                v = [
                    s["global_stats"]["iou"]
                    for s in read(OUT / n / "metrics.json")["history"]
                ]
                return max(v) + 0.25 * max(0, v[-1] - v[-2])

            lock(OUT / "shortlist.json", dict(depth=max(["E1", "E2", "E3"], key=rank)))
        n = read(OUT / "shortlist.json")["depth"]
        for m in ["E0", n]:
            launch(m, 4)
        if (
            n == "E3"
            and read(OUT / n / "metrics.json")["best"]
            >= read(OUT / "E0/metrics.json")["best"]
        ):
            launch("E4", 4)
    elif args.action == "final":
        for n in ("E0", read(OUT / "shortlist.json")["depth"]):
            if read(OUT / n / "metrics.json")["epoch"] < 4:
                raise RuntimeError("followup incomplete")
        if not (OUT / "finalists.json").exists():
            names = [read(OUT / "shortlist.json")["depth"]]
            names.extend(
                n
                for n in ("E4", "E5", "E6", "E7", "E8", "E9", "E10", "low", "high")
                if (OUT / n / "metrics.json").exists()
                and read(OUT / n / "metrics.json")["epoch"] >= 3
            )
            lock(OUT / "finalists.json", ["E0", best(names)])
        for n in read(OUT / "finalists.json"):
            cfg = read(OUT / n / "config.yaml")
            if args.hours * 3600 - (time.monotonic() - start) < 120:
                raise SystemExit("Resume final cell")
            job(
                n,
                cfg,
                cfg["epochs"],
                max(1, int(args.hours * 3600 - (time.monotonic() - start))),
            )


def export():
    ds = data.Frames(ROOT, "val")
    selected = np.flatnonzero(
        roles(data.Frames(ROOT, "train").info, ds.info) == "select"
    ).tolist()
    for name in matrix:
        p = OUT / name / "best.pt"
        if not p.exists():
            continue
        s = restore(p)
        net = Student(s["config"])
        net.load_state_dict(s["model"])
        path = p.parent / "validation_probabilities/select.npy"
        metrics = score(
            net.cuda(),
            loader(torch.utils.data.Subset(ds, selected), defaults),
            torch.device("cuda"),
            path,
            True,
        )
        write(
            path.with_suffix(".json"),
            dict(epoch=s["epoch"], indices=selected, metrics=metrics),
        )
        print(name, metrics)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "preflight",
            "pilot",
            "cache",
            "profile",
            "initial",
            "export",
            "followup",
            "variant",
            "final",
            "ensemble",
            "submit",
        ],
    )
    p.add_argument(
        "--teachers",
        nargs="+",
        choices=list(REV)[:-1],
        default=["metric3d_vit_large", "metric3d_vit_small"],
    )
    p.add_argument("--teacher-batch", type=int, default=1)
    p.add_argument("--height", type=int, default=616)
    p.add_argument("--width", type=int, default=1064)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--hours", type=float, default=10)
    p.add_argument("--cache-gib", type=float, default=2.0)
    p.add_argument("--reserve", type=float, default=5.0)
    p.add_argument("--variant", choices=list(matrix)[5:], default="E5")
    args = p.parse_args()
    if (
        args.teacher_batch < 1
        or args.height % 28
        or args.width % 28
        or min(args.height, args.width) < 112
        or args.hours <= 0
        or args.reserve < 0
    ):
        p.error("invalid batch, resolution (multiple of 28), hours or reserve")
    for name in matrix:
        c = defaults | matrix[name]
        if (
            min(c["batch"], c["accum"], c["epochs"], c["sigma"], c["minimum"]) <= 0
            or c["weight"] < 0
            or c["warm"] + c["decay"] > 1
            or c["patch"] not in ("min", "nearest", "median", "mixture")
        ):
            p.error(f"invalid config {name}")
    torch.set_num_threads(2)
    if args.action == "preflight":
        return smoke(args)
    if not read(pre)["passed"]:
        raise RuntimeError("preflight failed")
    if args.action == "pilot":
        pilot(args)
    elif args.action == "cache":
        create(args)
    elif args.action == "profile":
        verify()
    elif args.action == "export":
        export()
    elif args.action in ("ensemble", "submit"):
        from ensemble import finish

        finish(args.action)
    else:
        experiments(args)


if __name__ == "__main__":
    main()
