"""Real sparse-shadow selection. All labelled boxes restricted to forming and scoring outcomes."""

import sys
from time import monotonic
import numpy as np
import pandas as pd
from common import W, OUT, get, part, bundle, cells, T
from fit import arr, estimate
from features import project
from labels import static
from rings import inside
from sector import angles, index, N
from acquisition import observed_inputs
from score import choose, weights


def pool():
    s = arr("S")
    return (
        arr("available")
        & (s[:, :, 12] == 0)
        & (s[:, :, -1] >= 2)
        & (get("ground", "tau")["tau"][:, None] <= 1.5)
    )


def extract():
    z = get("ground")
    s, g, j, qi = bundle()
    eligible = pool()
    assert eligible.sum() == 773558
    records = []
    first = {}
    for k in range(len(g["time"])):
        for uid in part(g, "boxes", k)[:, 0]:
            first.setdefault(uid, k)
    for f, i in enumerate(qi):
        if not eligible[f].any():
            continue
        k, u = j[i], j[i + 1]
        b = part(g, "boxes", u).astype(float)
        b = b[static(b)]
        never = np.array([first[v] > k for v in b[:, 0]], bool)
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        p = part(s, "laser", i + 1)[:, :3].astype(float) / 100
        xy = project(p, m)
        tile = cells(xy)
        high = (p[:, 2] >= 0.3) & (p[:, 2] <= 2.5) & ((p[:, :2] ** 2).sum(1) > 9)
        low = (p[:, 2] >= -0.5) & (p[:, 2] < 0.3)
        use = (tile >= 0) & eligible[f, tile] & (low | high)
        if not use.any():
            continue
        fixed = high[use] & inside(p[use], b)
        new = high[use] & inside(p[use], b[never])
        marker = high[use] & inside(p[use], b[np.isin(b[:, 1], (8, 11))])
        src = project(g["origin"][u : u + 1], m)
        sec = index(angles(xy[use] - src), 0)
        records.append(
            np.column_stack(
                [np.full(use.sum(), f), tile[use], sec, low[use], fixed, new, marker]
            )
        )
    v = np.concatenate(records).astype(int)
    y = outcomes(v)
    np.testing.assert_array_equal(y["low1"], eligible & (z["low"] > 0))
    check = get("static", "target")["target"]
    np.testing.assert_array_equal(y["fixed"] & z["pool"], check & eligible)
    np.save(W / "sensor_points.npy", v)
    print("observed", len(v), {k: v.sum() for k, v in y.items()}, flush=True)


def outcomes(v):
    f, q, sec, low, fixed, new, marker = v.T
    y = {}
    for key, r in [("low1", low), ("fixed", fixed), ("first", new), ("marker", marker)]:
        a = np.zeros((6800, T), bool)
        ix = r > 0
        a[f[ix], q[ix]] = True
        y[key] = a
    return y


def train(goals=("fixed", "low1"), cross=False, extra=None, full=False):
    d = get("frames")
    z = get("ground", "tau")
    use = pool()
    # Only location and ego extrapolation, map, current and past measurements.
    features = observed_inputs(d, z)
    y = outcomes(arr("sensor_points"))
    t = monotonic()
    if extra is not None:
        y.update(extra)
    fold = (d["city"] == "boston-seaport").astype(int) if cross else d["fold"]
    subsample = np.random.default_rng(3121).integers(6, size=use.shape) == 0
    if full:
        subsample[:] = True
    for goal in goals:
        out = {
            k: np.full(use.shape, -np.inf, "f")
            for k in ["location", "current", "history"]
        }
        for k in np.unique(fold):
            valid = (fold == k)[:, None] & use
            fit = (fold != k)[:, None] & use & (y[goal] | subsample)
            for key, dim in [("location", 1), ("current", 3), ("history", 4)]:
                x = np.column_stack([a[fit] for a in features[:dim]]).astype("f")
                test = np.column_stack([a[valid] for a in features[:dim]]).astype("f")
                model = estimate().fit(x, y[goal][fit])
                v = model.predict_proba(test)[:, 1]
                out[key][valid] = v if full else v / (6 - 5 * v)
                print(goal, k, key, round(monotonic() - t, 2), flush=True)
        prefix = "full" if full else ("transfer" if cross else "observed")
        np.savez(W / f"{prefix}_{goal}.npz", **out)


def score():
    z = get("ground")
    d = get("frames")
    v = arr("sensor_points")
    f, q, angle = v[:, :3].T
    ids, ix, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][ix] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    y = outcomes(v)
    bearing = index(angles(observed_inputs(d, z)[0][:, :, 4:6]), 0)
    tie = np.random.default_rng(107).random((len(d["q"]), N))
    rows = []
    logs = []

    def count(x):
        return np.bincount(code, weights=x.sum(1), minlength=len(ids)).astype(int)

    for goal in ["fixed", "low1"]:
        scores = get(f"observed_{goal}")
        for mask, here in [("all", pool()), ("unseen", pool() & z["unseen"])]:
            a, b = np.nonzero(here)
            cells10 = choose(scores, 10, here)
            sector = {}
            for key, probs in scores.items():
                area = np.zeros_like(tie)
                np.add.at(area, (a, bearing[a, b]), probs[a, b])
                sec = np.lexsort((tie, -area), axis=1)[:, 0]
                sector[key] = outcomes(v[here[f, q] & (sec[f] == angle)])
            for label, truth in y.items():
                n = count(truth & here)
                for policy in ("cells", "sector"):
                    hits = {
                        key: (
                            sector[key][label]
                            if policy == "sector"
                            else cells10[key] & truth
                        )
                        for key in scores
                    }
                    for lhs, rhs in [
                        ("current", "location"),
                        ("history", "current"),
                        ("history", "location"),
                    ]:
                        meta = dict(
                            goal=goal,
                            group=mask,
                            endpoint=label,
                            policy=policy,
                            model=lhs,
                            ref=rhs,
                        )
                        lft, rgt = hits[lhs], hits[rhs]
                        u, r = count(lft), count(rgt)
                        den = w @ n
                        good = den > 0
                        lo, hi = np.percentile(
                            100 * (w @ (u - r))[good] / den[good], [2.5, 97.5]
                        )
                        rows.append(
                            dict(
                                **meta,
                                active=here.any(1).sum(),
                                checks=cells10[lhs].sum()
                                if policy == "cells"
                                else int((z["tau"] <= 1.5).sum()),
                                eligible=here.sum(),
                                contributing=(n > 0).sum(),
                                n=n.sum(),
                                left=u.sum(),
                                right=r.sum(),
                                gain=(lft & ~rgt).sum(),
                                loss=(rgt & ~lft).sum(),
                                delta=100 * (u - r).sum() / n.sum(),
                                lo=lo,
                                hi=hi,
                            )
                        )
                        for i, c in enumerate(city):
                            logs.append(
                                dict(
                                    **meta,
                                    unit=i,
                                    city=c,
                                    n=n[i],
                                    left=u[i],
                                    right=r[i],
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "sensor.csv", index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(OUT / "sensor_logs.csv", index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {
            "extract": extract,
            "train": train,
            "score": score,
            "new": lambda: train(["first"]),
        }[arg]()
