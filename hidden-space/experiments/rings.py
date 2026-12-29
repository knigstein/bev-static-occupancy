"""Cross-ring and static-in-box checks of the fixed sector and cell policies."""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import W, OUT, get, part, cells, bundle, T
from score import choose, weights
from features import project
from labels import static
from sector import angles, index, inputs, N


def inside(p, box):
    if not len(box) or not len(p):
        return np.zeros(len(p), bool)
    d = p[None] - box[:, None, 3:6]
    c, s = np.cos(box[:, 9:10]), np.sin(box[:, 9:10])
    x = d[:, :, 0] * c + d[:, :, 1] * s
    y = d[:, :, 1] * c - d[:, :, 0] * s
    return (
        (abs(x) <= box[:, 6:7] / 2)
        & (abs(y) <= box[:, 7:8] / 2)
        & (abs(d[:, :, 2]) <= box[:, 8:9] / 2)
    ).any(0)


def extract():
    z = get("ground")
    s, g, j, qi = bundle()
    with np.load(Path(os.environ["NUSC_WORK"]) / "nested_raw.npz") as archive:
        extra = {k: archive[k] for k in ["time", "laser", "laser_idx"]}
    lookup = {int(a): b for b, a in enumerate(extra["time"])}
    samples = []
    covered = np.zeros(len(qi), bool)
    for f, i in enumerate(qi):
        if z["tau"][f] > 1.5:
            continue
        t = i + 1
        k = j[t]
        key = lookup.get(int(s["time"][t]))
        covered[f] = key is not None
        if not z["pool"][f].any():
            continue
        original = part(s, "laser", t)
        a = original
        if key is not None:
            a = part(extra, "laser", key)
            np.testing.assert_array_equal(
                a[np.isin(a[:, 3], [15, 19, 21, 23])], original
            )
        m = np.linalg.inv(g["pose"][j[i]]) @ g["pose"][k]
        p = a[:, :3].astype(float) / 100
        h = p[:, 2]
        high = (h >= 0.3) & (h <= 2.5) & ((p[:, :2] ** 2).sum(1) > 9)
        low = (h >= -0.5) & (h < 0.3)
        xy = project(p, m)
        tile = cells(xy)
        sel = (tile >= 0) & z["pool"][f, tile] & (low | high)
        if not sel.any():
            continue
        b = part(g, "boxes", k).astype(float)
        fixed = inside(p[sel], b[static(b)]) & high[sel]
        src = project(g["origin"][k : k + 1], m)
        sector = index(angles(xy[sel] - src), 0)
        new = np.isin(a[sel, 3], [14, 18, 20, 22])
        samples.append(
            np.column_stack(
                [np.full(sel.sum(), f), tile[sel], sector, new, high[sel], fixed]
            )
        )
    assert np.array_equal(covered, np.isin(s["step"][qi], [5, 13, 21]))
    assert covered.sum() == 2550
    sample = np.concatenate(samples).astype(int)
    f, q, sec, other, high, fixed = sample.T
    for label, event in [("low", high == 0), ("high", high == 1)]:
        v = np.zeros_like(z[label])
        use = event & (other == 0)
        np.add.at(v, (f[use], q[use]), 1)
        np.testing.assert_array_equal(
            v, z[label] * z["pool"] * (z["tau"][:, None] <= 1.5)
        )
    np.savez(W / "channels.npz", samples=sample, covered=covered)
    print(
        "coverage",
        covered.sum(),
        "points",
        len(sample),
        "inside static",
        fixed.sum(),
        flush=True,
    )


def evaluate(kind, goals):
    z = get("ground")
    d = get("frames")
    a = get("channels")
    ids, idx, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][idx] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    bearing = angles(inputs(d, z)[0][:, :, 4:6])
    wish = index(bearing, 0)
    ties = np.random.default_rng(107).random((len(d["q"]), N))
    f, q, sec, other, high, fixed = a["samples"].T
    rows = []
    logs = []
    names = ["history", "speed", "frozen", "accel"]

    def output(sel):
        v = np.zeros((len(z["pool"]), T, 3), int)
        np.add.at(v, (f[sel], q[sel], high[sel]), 1)
        j = sel & (fixed > 0)
        v[f[j], q[j], 2] = 1
        return dict(
            low1=v[:, :, 0] >= 1,
            low3=v[:, :, 0] >= 3,
            high1=v[:, :, 1] > 0,
            static=v[:, :, 2] > 0,
        )

    def count(x):
        return np.bincount(code, weights=x.sum(1), minlength=len(ids)).astype(int)

    for goal in goals:
        scores = get(f"acq_{kind}_{goal}", *names)
        for group, take, frames in [
            ("full", other == 0, z["tau"] <= 1.5),
            ("same", other == 0, a["covered"]),
            ("other", other == 1, a["covered"]),
        ]:
            pool = z["pool"] & frames[:, None]
            take = take & frames[f]
            y = output(take)
            x = choose(scores, 10, pool)
            ia, ib = np.nonzero(pool)
            r = {}
            for key, v in scores.items():
                region = np.zeros_like(ties)
                np.add.at(region, (ia, wish[ia, ib]), v[ia, ib])
                r[key] = np.lexsort((ties, -region), axis=1).argsort(1)
            for policy, k in [("cells", 10), ("sector", 1), ("sector", 3)]:
                hits = {
                    key: output(
                        take
                        & (x[key][f, q] if policy == "cells" else (r[key][f, sec] < k))
                    )
                    for key in names
                }
                for label, truth in y.items():
                    if goal != "low1" and label not in ["static", goal]:
                        continue
                    n = count(truth)
                    for left, right in [
                        ("speed", "history"),
                        ("speed", "frozen"),
                        ("accel", "speed"),
                    ]:
                        lft, rgt = hits[left][label], hits[right][label]
                        assert np.all(lft <= truth) and np.all(rgt <= truth)
                        a1, b1 = count(lft), count(rgt)
                        info = dict(
                            split=kind,
                            goal=goal,
                            group=group,
                            policy=policy,
                            k=k,
                            endpoint=label,
                            model=left,
                            ref=right,
                        )
                        denom = w @ n
                        ok = denom > 0
                        qlo, qhi = np.percentile(
                            100 * (w @ (a1 - b1))[ok] / denom[ok], [2.5, 97.5]
                        )
                        rows.append(
                            dict(
                                **info,
                                frames=frames.sum(),
                                active=pool.any(1).sum(),
                                contributing=(n > 0).sum(),
                                n=n.sum(),
                                left=a1.sum(),
                                right=b1.sum(),
                                gain=(lft & ~rgt).sum(),
                                loss=(rgt & ~lft).sum(),
                                delta=100 * (a1 - b1).sum() / n.sum(),
                                lo=qlo,
                                hi=qhi,
                            )
                        )
                        for i, c in enumerate(city):
                            logs.append(
                                dict(
                                    **info,
                                    unit=i,
                                    city=c,
                                    n=n[i],
                                    left=a1[i],
                                    right=b1[i],
                                )
                            )
    pd.DataFrame(rows).to_csv(
        OUT / f"channels_{kind}.csv", index=False, float_format="%.7f"
    )
    pd.DataFrame(logs).to_csv(OUT / f"channels_{kind}_logs.csv", index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "extract":
            extract()
        else:
            evaluate(arg, ["low1", "high1", "first"])
