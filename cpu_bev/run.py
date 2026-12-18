"""CPU-only evaluation. Default is a small, fixed select preview, never a full run."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .data import ROOT, adjacent, ensemble, gt, preview_v2, proxy, roles, rows
from .geometry import acceptable, fuse, register
from .places import build_index, retrieve


def counts(p, g, t):
    occupied = p >= t
    return np.array(
        [
            np.sum(occupied & (g == 1)),
            np.sum(occupied & (g == 0)),
            np.sum(~occupied & (g == 1)),
        ],
        dtype=np.int64,
    )


def iou(c):
    return float(c[0] / max(1, c.sum()))


def measure(pred, truth, ids, threshold):
    c = sum(
        (counts(pred[i], truth[i], threshold) for i in ids), np.zeros(3, dtype="i8")
    )
    return dict(tp=int(c[0]), fp=int(c[1]), fn=int(c[2]), iou=iou(c))


def compare(raw, result, truth, ids, threshold):
    a = measure(raw, truth, ids, threshold)
    b = measure(result, truth, ids, threshold)
    changed = [i for i in ids if np.any(result[i] != raw[i])]
    # Oracle: fixing every error on every touched frame, keeping all others frozen.
    perfect = dict(raw)
    for i in changed:
        perfect[i] = truth[i] == 1
    best = measure(perfect, truth, ids, threshold)
    # Tighter bound: arbitrary corrections only within the actual fusion footprint.
    for i in changed:
        perfect[i] = np.where(result[i] != raw[i], truth[i] == 1, raw[i])
    localized = measure(perfect, truth, ids, threshold)
    return dict(
        frames=len(ids),
        changed_maps=len(changed),
        changed_valid_cells=int(
            sum(
                np.sum(
                    ((raw[i] >= threshold) != (result[i] >= threshold))
                    & (truth[i] != 255)
                )
                for i in changed
            )
        ),
        base=a,
        candidate=b,
        delta=b["iou"] - a["iou"],
        ceiling_within_footprint=localized["iou"] - a["iou"],
        ceiling_at_fixed_threshold=best["iou"] - a["iou"],
    )


def uncertainty(info, raw, result, truth, ids, t, base_threshold=0.365):
    """Paired bootstrap. Keep correlated frames from the same rover/day together."""
    by_day = defaultdict(lambda: np.zeros((2, 3), dtype="i8"))
    for i in ids:
        c = by_day[info[i]["rover"], info[i]["ride_date"]]
        c[0] += counts(raw[i], truth[i], base_threshold)
        c[1] += counts(result[i], truth[i], t)
    blocks = np.stack(list(by_day.values()))
    n = len(blocks)
    weights = np.random.default_rng(472).multinomial(n, np.full(n, 1 / n), size=1500)
    total = (weights @ blocks.reshape(n, -1)).reshape(-1, 2, 3)
    vals = total[:, :, 0] / total.sum(2).clip(min=1)
    delta = vals[:, 1] - vals[:, 0]
    changed = np.any(blocks[:, 0] != blocks[:, 1], axis=1)
    leave = blocks.sum(axis=0) - blocks
    values = leave[:, :, 0] / leave.sum(2).clip(min=1)
    return dict(
        groups=n,
        groups_with_count_changes=int(changed.sum()),
        paired_95=np.percentile(delta, [2.5, 97.5]).tolist(),
        worst_leave_one_day_out=float((values[:, 1] - values[:, 0]).min()),
    )


def predict(train, info, ids, p, method, seconds, keys=None):
    neighbors = defaultdict(list)
    logs = []
    if method in ("temporal", "both"):
        for dt, i, j in adjacent(info, ids, seconds):
            pose = register(p[i], p[j], dt=dt)
            ok = acceptable(pose, True)
            logs.append(
                dict(i=i, j=j, dt=dt, pose=asdict(pose) if pose else None, accepted=ok)
            )
            if ok:
                neighbors[i].append((p[j], pose, True))
                neighbors[j].append((p[i], pose.inverse(), True))
    if method in ("places", "both"):
        for i in ids:
            match = retrieve(train, keys, info[i], p[i])
            if match is not None:
                support, j, pose, source = match
                neighbors[i].append((source, pose, False))
                logs.append(dict(i=i, train=j, support=support, pose=asdict(pose)))
    return {i: fuse(p[i], neighbors[i]) if neighbors[i] else p[i] for i in ids}, logs


def preview(path, proxy_dir=None):
    train, info = rows("train"), rows("val")
    partition = roles(train, info)
    pool = [i for i, r in enumerate(partition) if r == "select"]
    ids = sorted({i for _, a, b in adjacent(info, pool, 2) for i in (a, b)})
    if proxy_dir:
        p = proxy(proxy_dir, info, ids)
        model, t = "0.65 v2 + 0.35 FB", 0.365
    else:
        p = preview_v2(path, info, ids)
        model, t = "v2 only", 0.325
    result, logs = predict(train, info, ids, p, "temporal", 2)
    truth = {i: gt(info[i]) for i in ids}
    return dict(
        scope="select only, adjacent <=2 s, " + model,
        threshold=t,
        empty=sum(not np.any(g != 255) for g in truth.values()),
        stats=compare(p, result, truth, ids, t),
        pairs=logs,
    )


def evaluate(path, method, seconds, final, proxy_dir=None):
    if final and proxy_dir:
        raise ValueError("Proxy is for select only")
    train, info = rows("train"), rows("val")
    partition = roles(train, info)
    groups = ["select", "calibrate", "audit", "overlap"] if final else ["select"]
    ids = [i for i, r in enumerate(partition) if r in groups]
    raw = proxy(proxy_dir, info, ids) if proxy_dir else ensemble(path, info, "val", ids)
    keys = build_index(train) if method != "temporal" else None
    result, logs = predict(train, info, ids, raw, method, seconds, keys)
    truth = {i: gt(info[i]) for i in ids}
    by_role = {role: [i for i in ids if partition[i] == role] for role in groups}
    report = dict(
        model="proxy 65/35" if proxy_dir else "45/25/30",
        method=method,
        seconds=seconds,
        baseline_threshold=0.365,
        fixed={k: compare(raw, result, truth, v, 0.365) for k, v in by_role.items()},
        registrations=logs,
    )
    report["select_uncertainty"] = uncertainty(
        info, raw, result, truth, by_role["select"], 0.365
    )
    if final:
        # Commit to one method before opening audit. Tune only on calibrate.
        thresholds = [i / 1000 for i in range(315, 416, 5)]

        def choose(pred):
            return max(
                thresholds,
                key=lambda t: (
                    measure(pred, truth, by_role["calibrate"], t)["iou"],
                    -abs(t - 0.365),
                ),
            )

        t, control = choose(result), choose(raw)
        by_role["all_val"] = ids
        report["fixed"]["all_val"] = compare(raw, result, truth, ids, 0.365)
        report["threshold"] = t
        report["recalibrated_control_threshold"] = control
        report["final"] = {}
        for role, idx in by_role.items():
            base = measure(raw, truth, idx, 0.365)
            calibrated = measure(raw, truth, idx, control)
            candidate = measure(result, truth, idx, t)
            report["final"][role] = dict(
                base=base,
                calibrated_base=calibrated,
                candidate=candidate,
                delta=candidate["iou"] - base["iou"],
                vs_calibrated=candidate["iou"] - calibrated["iou"],
            )
        report["all_val_uncertainty"] = uncertainty(info, raw, result, truth, ids, t)
        report["clears_minimum"] = report["final"]["all_val"]["delta"] >= 0.003
        report["gain_beyond_recalibration"] = (
            report["final"]["all_val"]["vs_calibrated"] > 0
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["preview", "select", "final"], nargs="?", default="preview"
    )
    parser.add_argument("--path", type=Path, default=ROOT / "export_probs.zip")
    parser.add_argument(
        "--method", choices=["temporal", "places", "both"], default="temporal"
    )
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--proxy-dir", type=Path)
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    if opt.stage == "preview":
        if opt.method != "temporal" or opt.seconds != 10:
            parser.error("preview uses fixed temporal settings")
        data = preview(opt.path, opt.proxy_dir)
    else:
        data = evaluate(
            opt.path, opt.method, opt.seconds, opt.stage == "final", opt.proxy_dir
        )
    if opt.out:
        with opt.out.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    print(
        json.dumps(
            {k: v for k, v in data.items() if k not in ("registrations", "pairs")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
