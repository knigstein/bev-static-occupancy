"""Validate a legacy occupancy export and compare fixed calibration rules."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lss_v2_depth_distill"))
from common import roles  # noqa: E402
from scoring import calibrate, counts, cutoff, summary  # noqa: E402


def global_sweep(p, g, thresholds):
    positives = np.sort(p[g == 1])
    negatives = np.sort(p[g == 0])
    tp = positives.size - positives.searchsorted(thresholds)
    fp = negatives.size - negatives.searchsorted(thresholds)
    return tp / (positives.size + fp).clip(min=1)


def paired_interval(p, g, thresholds, reference, val):
    keys = list(zip(val.rover, val.ride_date))
    mapping = {key: i for i, key in enumerate(sorted(set(keys)))}
    diffs = np.zeros((2, len(mapping), 3), dtype=np.int64)
    for i, key in enumerate(keys):
        for j, t in enumerate((reference, thresholds)):
            diffs[j, mapping[key]] += counts(p[i : i + 1], g[i : i + 1], t).sum(0)
    picks = np.random.default_rng(42).integers(len(mapping), size=(4000, len(mapping)))
    totals = diffs[:, picks].sum(axis=2)
    scores = totals[:, :, 0] / totals.sum(axis=2).clip(min=1)
    return np.quantile(scores[1] - scores[0], [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train = pd.read_csv(ROOT / "autonomy_yandex_dataset_train" / "info.csv")
    val_root = ROOT / "autonomy_yandex_dataset_val"
    val = pd.read_csv(val_root / "info.csv")
    expected = roles(train, val)
    with np.load(args.archive, allow_pickle=False) as archive:
        p = archive["prob"]
        g = archive["grid"]
        epoch = int(archive["epoch"])
        frames = archive["frame"]
        if not np.array_equal(frames, val.header_ts.to_numpy()) or len(
            np.unique(frames)
        ) != len(val):
            raise ValueError("Frame IDs differ from validation CSV")
        if not np.array_equal(archive["role"], expected):
            raise ValueError("Validation partition differs")
    if p.shape != (len(val), 1, 188, 126) or g.shape != p.shape:
        raise ValueError("Unexpected tensor shape")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid probabilities")
    for idx, path in enumerate(val.gt_occupancy_grid):
        local = np.load(val_root / "static_grids" / Path(path).name, allow_pickle=False)
        if not np.array_equal(local.reshape(1, 188, 126), g[idx]):
            raise ValueError(f"Ground truth differs at index {idx}")
    cal = expected == "calibrate"
    original_grid = np.arange(8, 19, dtype=np.float32) / 40
    original_scores = global_sweep(p[cal], g[cal], original_grid)
    plateau = original_grid[original_scores >= original_scores.max() - 0.001]
    original = float(min(plateau, key=lambda threshold: abs(threshold - 0.30)))
    fine_grid = (np.arange(100, 751, 5) / 1000).astype(p.dtype)
    fine_scores = global_sweep(p[cal], g[cal], fine_grid)
    fine = float(fine_grid[fine_scores.argmax()])
    regularized = calibrate(p[cal], g[cal])
    plans = {
        "reference_0365": dict(threshold=0.365, slope=0.0),
        "notebook_plateau": dict(threshold=original, slope=0.0),
        "fine_global": dict(threshold=fine, slope=0.0),
        "regularized_distance": regularized,
    }
    output = {"epoch": epoch, "frames_verified": len(val), "plans": {}}
    with args.archive.open("rb") as stream:
        output["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for name, plan in plans.items():
        threshold = cutoff(plan).astype(p.dtype)
        result = dict(plan=plan)
        for role in ("calibrate", "select", "audit"):
            mask = expected == role
            result[role] = summary(counts(p[mask], g[mask], threshold))
            if role != "calibrate" and name != "notebook_plateau":
                result[role]["delta_ci95_vs_notebook"] = paired_interval(
                    p[mask], g[mask], threshold, np.float32(original), val[mask]
                )
        output["plans"][name] = result
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for name, res in output["plans"].items():
        print(
            name,
            res["plan"],
            [
                round(100 * res[r]["global_stats"]["iou"], 4)
                for r in ("calibrate", "select", "audit")
            ],
        )


if __name__ == "__main__":
    main()
