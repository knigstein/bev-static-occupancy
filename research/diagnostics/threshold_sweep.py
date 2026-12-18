"""Sweep decision thresholds on cached probabilities.

Example:
  python research/diagnostics/threshold_sweep.py \
    --probabilities runs/cache/val_tta_probs.npy \
    --grids-from val \
    --output research/diagnostics/threshold_curve.json

The probability array is (N, 1, 188, 126) or (N, 188, 126), in info.csv order.
No forward pass is run here, and the test split is never read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import sweep


def grids_for(root, split):
    import pandas as pd

    folder = Path(root) / f"autonomy_yandex_dataset_{split}"
    if not folder.is_dir():
        folder = Path(root) / split
    info = pd.read_csv(folder / "info.csv", index_col=0)
    maps = []
    for relative in info.gt_occupancy_grid:
        path = Path(relative)
        maps.append(np.load(folder / path.parent.name / path.name))
    return np.stack(maps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probabilities", type=Path, required=True)
    parser.add_argument("--grids", type=Path, help="Optional .npy stack of ground-truth grids")
    parser.add_argument("--grids-from", choices=["train", "val"], help="Read a labelled split from the project")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.05)
    parser.add_argument("--stop", type=float, default=0.75)
    parser.add_argument("--step", type=float, default=0.025)
    args = parser.parse_args()
    probabilities = np.load(args.probabilities)
    if args.grids is not None:
        target = np.load(args.grids)
    elif args.grids_from is not None:
        target = grids_for(args.data_root, args.grids_from)
    else:
        raise SystemExit("Pass --grids or --grids-from")
    thresholds = np.arange(args.start, args.stop + 1e-9, args.step)
    report = sweep(probabilities, target, thresholds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    best = report["best_global_occupied"]
    print(json.dumps({
        "best_threshold": best["threshold"],
        "global_occupied_iou": best["global_occupied_iou"],
        "global_miou": best["global_miou"],
        "mean_frame_occupied_iou": best["mean_frame_occupied_iou"],
        "n_thresholds": len(report["curve"]),
    }, indent=2))


if __name__ == "__main__":
    main()
