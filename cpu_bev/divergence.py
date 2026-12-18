"""Unlabelled comparison of auxiliary prediction differences on uncertain cells."""

import json
import numpy as np
from .data import rows
from .third_view import auxiliary
from .reconstruct import v2_test
from .followup import OUT, inputs


def compare(v2, other, ids):
    zones = {}
    for name, lo, hi in [
        ("all", 0, 188),
        ("near", 0, 38),
        ("mid", 38, 75),
        ("far", 75, 188),
    ]:
        blocks = []
        for i in ids:
            a = v2[i][lo:hi]
            b = other[i][lo:hi]
            m = (a >= 0.2) & (a <= 0.55)
            if not m.any():
                continue
            z = b[m].astype("f4") - a[m]
            blocks.append(
                [
                    len(z),
                    abs(z).sum(),
                    z.sum(),
                    ((a[m] >= 0.365) != (b[m] >= 0.365)).sum(),
                ]
            )
        n, absolute, bias, flips = np.sum(blocks, axis=0)
        zones[name] = dict(
            cells=int(n), mae=absolute / n, bias=bias / n, flip=flips / n
        )
    return zones


def main():
    _, v, _, ids, *_ = inputs()
    with np.load(OUT / "stack_select.npz") as z:
        a = dict(zip(z["keys"].tolist(), z["v2"]))
    report = {"linear_select": compare(a, auxiliary(v, ids), ids)}
    e = np.load(OUT / "partial_e2_unverified.npy", mmap_mode="r")
    report["partial_e2_test"] = compare(v2_test(rows("test")), e, range(len(e)))
    print(report)
    (OUT / "divergence.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
