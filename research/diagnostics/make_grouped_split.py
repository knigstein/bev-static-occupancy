"""Freeze a rover+date development split inside the official train set.

Official val and test are not assigned to either side. The output is a list
of row positions, not a new copy of the images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    train = pd.read_csv(args.train_csv, index_col=0)
    groups = train.groupby(["rover", "ride_date"], sort=False).indices
    names = np.array(list(groups), dtype=object)
    order = np.random.default_rng(args.seed).permutation(len(names))
    target = args.dev_fraction * len(train)
    dev_groups, dev_rows, seen = [], [], 0
    for index in order:
        if seen >= target:
            break
        key = tuple(names[index])
        rows = groups[key]
        dev_groups.append([str(key[0]), str(key[1])])
        dev_rows.extend(int(v) for v in rows)
        seen += len(rows)
    dev_set = set(dev_rows)
    fit_rows = [i for i in range(len(train)) if i not in dev_set]
    report = {
        "seed": args.seed,
        "key": ["rover", "ride_date"],
        "train_frames": len(train),
        "fit_frames": len(fit_rows),
        "dev_frames": len(dev_rows),
        "fit_groups": int(train.iloc[fit_rows].groupby(["rover", "ride_date"]).ngroups),
        "dev_groups": len(dev_groups),
        "fit_indices": fit_rows,
        "dev_indices": sorted(dev_rows),
        "dev_groups_key": dev_groups,
    }
    if args.val_csv is not None:
        val = pd.read_csv(args.val_csv, index_col=0)
        train_keys = set(map(tuple, train[["rover", "ride_date"]].astype(str).to_numpy()))
        val_keys = set(map(tuple, val[["rover", "ride_date"]].astype(str).to_numpy()))
        report["official_val_groups_also_in_train"] = len(train_keys & val_keys)
        report["official_val_groups"] = len(val_keys)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report) + "\n")
    print({k: report[k] for k in report if "indices" not in k and k != "dev_groups_key"})


if __name__ == "__main__":
    main()
