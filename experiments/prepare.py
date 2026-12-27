"""Generate the IPM training subset from car-day and timestamp overlaps."""

import argparse
from pathlib import Path
import numpy as np

from train_bev import read_rows

GAP = 30 * 60 * 10**9


def selection(train, val):
    rows = train + val
    groups = list(range(len(rows)))

    def root(i):
        while i != groups[i]:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i

    def join(i, j):
        groups[root(i)] = root(j)

    days = {}
    previous = {}
    for i in sorted(range(len(rows)), key=lambda j: int(rows[j]["header_ts"])):
        row = rows[i]
        car = row["rover"]
        ts = int(row["header_ts"])
        join(i, days.setdefault((car, row["ride_date"]), i))
        if car in previous:
            j, old_ts = previous[car]
            if ts - old_ts <= GAP:
                join(i, j)
        previous[car] = i, ts
    excluded = {root(i) for i in range(len(train), len(rows))}
    return np.array([root(i) not in excluded for i in range(len(train))], bool)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/keep.npy"))
    args = parser.parse_args()
    keep = selection(read_rows(args.root, "train"), read_rows(args.root, "val"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.save(args.output, keep, allow_pickle=False)
    print(f"Selected {keep.sum()} of {len(keep)} training frames")
