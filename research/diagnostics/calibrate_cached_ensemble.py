"""Reproduce the two-model blend and fit low-complexity alternatives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from calibrate_cached_occupancy import (
    ROOT,
    counts,
    cutoff,
    roles,
    summary,
)

THRESHOLDS = np.arange(100, 751, 5) / 1000
WEIGHTS = np.arange(21) / 20
BANDS = np.array([-1, 0, 1])


def load(v2, fb):
    train = pd.read_csv(ROOT / "autonomy_yandex_dataset_train/info.csv")
    val_root = ROOT / "autonomy_yandex_dataset_val"
    val = pd.read_csv(val_root / "info.csv")
    split = roles(train, val)
    with np.load(v2, allow_pickle=False) as a, np.load(fb, allow_pickle=False) as b:
        p, q = a["prob"], b["probs"][:, None].astype(np.float32)
        g = a["grid"]
        if not np.array_equal(a["frame"], val.header_ts.to_numpy()):
            raise ValueError("LSS frame timestamps differ from CSV")
        if not np.array_equal(a["role"], split):
            raise ValueError("LSS validation roles differ")
        if not np.array_equal(g, b["targets"]):
            raise ValueError("FB target order differs from LSS")
    if p.shape != q.shape or p.shape != g.shape or p.shape != (len(val), 1, 188, 126):
        raise ValueError("Unexpected tensor shape")
    for x in (p, q):
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Invalid probabilities")
    seen = set()
    duplicates = 0
    for target, path in zip(g, val.gt_occupancy_grid, strict=True):
        local = np.load(val_root / "static_grids" / Path(path).name, allow_pickle=False)
        if not np.array_equal(local.reshape(target.shape), target):
            raise ValueError(f"Local target differs for {path}")
        fingerprint = hashlib.sha256(target.tobytes()).digest()
        duplicates += fingerprint in seen
        seen.add(fingerprint)
    return p, q, g, val, split, duplicates


def logit(a):
    x = a.clip(1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def mix(p, q, plan):
    w = plan["lss_weight"]
    if plan["mode"] == "logit":
        return 1 / (1 + np.exp(-(w * logit(p) + (1 - w) * logit(q))))
    return w * p + (1 - w) * q


def fit(p, q, g):
    valid = (g == 0) | (g == 1)
    occupied = g[valid] == 1
    rows = np.broadcast_to(np.arange(188)[None, None, :, None], g.shape)[valid]
    band = np.searchsorted([30, 60], (rows + 0.5) * 150 / 188)
    p, q = p[valid], q[valid]
    total_pos = occupied.sum()
    best = {}
    for mode in ("probability", "logit"):
        xp, xq = (p, q) if mode == "probability" else (logit(p), logit(q))
        for weight in WEIGHTS:
            w = float(weight)
            y = w * xp + (1 - w) * xq
            if mode == "logit":
                y = 1 / (1 + np.exp(-y))
            for slope in (0.0, -0.025, 0.025):
                # Search exact per-zone thresholds in float32, including ties.
                tp = np.zeros(THRESHOLDS.size, dtype=np.int64)
                fp = tp.copy()
                for b in range(3):
                    mask = band == b
                    thresholds = (THRESHOLDS + BANDS[b] * slope).astype(np.float32)
                    bins = np.searchsorted(thresholds, y[mask], side="right")
                    labels = occupied[mask]
                    for labels_mask, dest in ((labels, tp), (~labels, fp)):
                        hist = np.bincount(
                            bins[labels_mask], minlength=len(thresholds) + 1
                        )
                        dest += hist[::-1].cumsum()[::-1][1:]
                scores = tp / (total_pos + fp).clip(min=1)
                j = scores.argmax()
                candidate = dict(
                    lss_weight=float(w),
                    mode=mode,
                    slope=slope,
                    threshold=round(float(THRESHOLDS[j]), 3),
                    calibration_iou=float(scores[j]),
                )
                if mode == "probability" and slope == 0:
                    kinds = ["probability_global"]
                    if np.isclose(w, 0.65):
                        kinds.append("threshold_only")
                else:
                    kinds = []
                kinds.append("regularized")
                for name in kinds:
                    penalty = (
                        (0.0005 * (slope != 0) + 0.0005 * (mode != "probability"))
                        if name == "regularized"
                        else 0
                    )
                    criterion = float(scores[j] - penalty)
                    if name not in best or criterion > best[name]["selection_score"]:
                        best[name] = dict(candidate, selection_score=criterion)
    return best


def paired_delta(candidate, reference, target, threshold, val):
    groups = pd.MultiIndex.from_frame(val[["rover", "ride_date"]]).factorize()[0]
    aggregate = np.zeros((2, groups.max() + 1, 3), dtype=np.int64)
    for i, group in enumerate(groups):
        labels = target[i : i + 1]
        aggregate[0, group] += counts(candidate[i : i + 1], labels, threshold).sum(0)
        aggregate[1, group] += counts(
            reference[i : i + 1], labels, np.float32(0.365)
        ).sum(0)
    picks = np.random.default_rng(42).integers(
        aggregate.shape[1], size=(4000, aggregate.shape[1])
    )
    totals = aggregate[:, picks].sum(2)
    scores = totals[:, :, 0] / totals.sum(2).clip(min=1)
    return np.quantile(scores[0] - scores[1], [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2", type=Path)
    parser.add_argument("fb", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p, q, g, val, split, duplicates = load(args.v2, args.fb)
    cal = split == "calibrate"
    baseline = dict(lss_weight=0.65, mode="probability", slope=0.0, threshold=0.365)
    plans = {"baseline": baseline, **fit(p[cal], q[cal], g[cal])}
    plans.update(
        single_lss=dict(baseline, lss_weight=1.0),
        single_fb=dict(baseline, lss_weight=0.0),
    )
    fixed = mix(p, q, baseline)
    report = dict(
        frames=len(g),
        repeated_target_masks=duplicates,
        fb_has_frame_ids=False,
        plans={},
    )
    for name, plan in plans.items():
        pred = mix(p, q, plan)
        threshold = cutoff(plan).astype(np.float32)
        result = dict(plan=plan)
        for role in ("calibrate", "select", "audit"):
            mask = split == role
            result[role] = summary(counts(pred[mask], g[mask], threshold))
            if (
                name in ("threshold_only", "probability_global", "regularized")
                and role != "calibrate"
            ):
                result[role]["delta_ci95_vs_baseline"] = paired_delta(
                    pred[mask], fixed[mask], g[mask], threshold, val[mask]
                )
        if "calibration_iou" in plan and not np.isclose(
            plan["calibration_iou"],
            result["calibrate"]["global_stats"]["iou"],
            atol=1e-12,
            rtol=0,
        ):
            raise RuntimeError(f"Sweep and direct validation disagree for {name}")
        report["plans"][name] = result
        print(
            name,
            plan,
            [
                round(100 * result[r]["global_stats"]["iou"], 4)
                for r in ("calibrate", "select", "audit")
            ],
            flush=True,
        )
    for name, path in (("lss_sha256", args.v2), ("fb_sha256", args.fb)):
        with path.open("rb") as stream:
            report[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
