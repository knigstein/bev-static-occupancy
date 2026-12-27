"""Measure how far the training-set cell frequencies get without any images."""

import argparse
import csv
from pathlib import Path

import numpy as np
from .replay import HEIGHT, WIDTH, counts, metrics


def grids(root, split):
    path = root / f"autonomy_yandex_dataset_{split}/info.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            y = np.load(root / row["gt_occupancy_grid"], allow_pickle=False)
            if y.shape != (1, HEIGHT, WIDTH):
                raise ValueError("Expected (1, 188, 126)")
            yield np.where((y[0] == 0) | (y[0] == 1), y[0], 255).astype("u1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    positives = np.zeros((HEIGHT, WIDTH), np.int64)
    known = np.zeros_like(positives)
    for y in grids(args.root, "train"):
        positives += y == 1
        known += y < 2
    if known.sum() == 0:
        raise ValueError("No labelled training cells")
    prior = (positives + 16 * positives.sum() / known.sum()) / (known + 16)
    val = np.stack(list(grids(args.root, "val")))
    print(f"Labelled validation cells {(val < 2).sum()} of {val.size}")
    print("predictor    frame mIoU    IoU+")
    for name, mask in [
        ("all occupied", np.ones_like(known, bool)),
        ("prior 0.33", prior >= 0.33),
        ("prior 0.50", prior >= 0.5),
    ]:
        a, b = metrics(counts(np.broadcast_to(mask, val.shape), val))
        print(f"{name:12s}  {a:9.5f}  {b:9.5f}")


if __name__ == "__main__":
    main()
