"""Frozen CPU pipeline: cross-fitted predictions for overlap, calibrate once, report audit."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .align import propose, load_candidates, amend, pick
from .correct import context, boost
from .data import adjacent, rows, roles, gt, proxy, ensemble
from .geometry import register, Pose, fuse
from .run import measure, uncertainty
from .search import OUT


def folds(fit, info, n=4):
    groups = [(info[i]["rover"], info[i]["ride_date"]) for i in fit]
    ids = np.array(fit)
    group_ids = np.unique(groups, axis=0, return_inverse=True)[1]
    for left, right in GroupKFold(n).split(ids, groups=group_ids):
        yield ids[left].tolist(), ids[right].tolist()


def temporal(p, logs, mode):
    edges = defaultdict(list)
    for r in logs:
        i, j = r["i"], r["j"]
        if r["pose"] is None:
            continue
        h = Pose(**r["pose"])
        if mode == "broad":
            if h.score < 0.65:
                continue
            # Retain a minimum weight for flat correlation peaks.
            h = replace(h, margin=max(0.045, h.margin))
        edges[i].append((p[j], h, True))
        edges[j].append((p[i], h.inverse(), True))
    return {i: fuse(q, edges[i]) if edges[i] else q for i, q in p.items()}


def registered(p, info, ids):
    logs = []
    for dt, i, j in adjacent(info, ids, 10):
        h = register(p[i], p[j], dt=dt)
        logs.append(dict(i=i, j=j, dt=dt, pose=vars(h) if h else None))
    return logs


def compose(p, h, t, tr, choices, weight=0.5):
    q = {
        i: np.clip((1 - weight) * p[i] + weight * h[i] + (t[i] - p[i]), 0, 1) for i in h
    }
    return amend(q, tr, choices, 0.28)


def calibrate(p, truth, ids):
    values = [i / 1000 for i in range(315, 416, 5)]
    return max(
        values, key=lambda t: (measure(p, truth, ids, t)["iou"], -abs(t - 0.365))
    )


def evaluate(p, q, truth, parts, info):
    cal = parts["calibrate"]
    t = calibrate(q, truth, cal)
    control = calibrate(p, truth, cal)
    stats = {"threshold": t, "baseline_recalibrated_threshold": control}
    for name, idx in parts.items():
        b = measure(p, truth, idx, 0.365)
        bc = measure(p, truth, idx, control)
        fixed = measure(q, truth, idx, 0.365)
        s = measure(q, truth, idx, t)
        stats[name] = dict(
            base=b,
            calibrated_base=bc,
            candidate=s,
            fixed=fixed,
            delta_fixed=fixed["iou"] - b["iou"],
            delta=s["iou"] - b["iou"],
            beyond_calibration=s["iou"] - bc["iou"],
            groups=uncertainty(info, p, q, truth, idx, t),
        )
    stats["clears_minimum"] = stats["all_val"]["delta"] >= 0.003
    return stats


def validation(folder, archive, kind, mode, select_only, wait_seconds=0):
    tr, v = rows("train"), rows("val")
    r = roles(tr, v)
    parts = {
        k: [i for i, s in enumerate(r) if s == k]
        for k in ["select", "overlap", "calibrate", "audit"]
    }
    fit = parts["overlap"]
    ids = sorted(fit + parts["select"]) if select_only else list(range(len(v)))
    raw = proxy(folder, v, ids) if folder else ensemble(archive, v, "val", ids)
    meta = np.load(OUT / "val_meta.npy")
    priors = context(ids)
    truth = {i: gt(v[i]) for i in fit}
    queries = [i for i in ids if i not in fit]
    h = boost(fit, queries, raw, truth, priors, v, meta, kind)
    if not select_only:
        for learn, held in folds(fit, v):
            h.update(
                boost(
                    learn,
                    held,
                    raw,
                    {i: truth[i] for i in learn},
                    priors,
                    v,
                    meta,
                    kind,
                )
            )
    print("Corrector done", len(h), flush=True)
    target = sorted(h)
    neighbors = registered(raw, v, target)
    t = temporal(raw, neighbors, mode)
    cache = load_candidates()
    if not select_only:
        import time

        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                other = json.loads((OUT / "candidates_remaining.json").read_text())
                break
            except (FileNotFoundError, json.JSONDecodeError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        print("Retrieved candidates ready", flush=True)
        cache.update({int(k): v for k, v in other.items()})
    assert sorted(cache) == target
    logs = propose(tr, v, raw, cache)
    selected = pick(logs)
    q = compose(raw, h, t, tr, selected)
    report = dict(
        control="65/35 proxy" if folder else "45/25/30",
        kind=kind,
        mode=mode,
        placed=len(selected),
        temporal=sum(np.any(t[i] != raw[i]) for i in target).item(),
        overlap_oof=not select_only,
    )
    truth.update({i: gt(v[i]) for i in queries})
    if select_only:
        from .compare import summary

        report["select"] = summary(v, raw, q, truth, queries)
        return report
    parts["all_val"] = ids
    parts["fresh"] = queries
    report.update(evaluate(raw, q, truth, parts, v))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--proxy-dir", type=Path)
    src.add_argument("--archive", type=Path)
    parser.add_argument("--kind", choices=["context", "texture"], default="context")
    parser.add_argument("--mode", choices=["strict", "broad"], default="broad")
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        report = validation(
            args.proxy_dir,
            args.archive,
            args.kind,
            args.mode,
            args.select_only,
            args.wait_seconds,
        )
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
