"""Exact tie-averaged coverage when selecting near known markers, including no-anchor frames."""

import sys
import numpy as np
from scipy.spatial.distance import cdist
import pandas as pd
from common import get, OUT, part, CENTRES
from external import table
from visibility import cars, blocked
from score import weights


def probabilities(values, target):
    value = values[target]
    before = (values < value).sum()
    equal = (values == value).sum()
    return float(np.clip((3 - before) / equal, 0, 1))


def run(name):
    g = table(name)
    d = get("ext_" + name)
    z = get("behind_" + name)
    frames = np.flatnonzero((g["step"][:-4] >= 4) & (g["scene"][:-4] == g["scene"][4:]))
    log, code = np.unique(d["logs"], return_inverse=True)
    city = np.zeros(len(log), int)
    if name == "nu":
        m = dict(zip(g["logs"], g["city"]))
        city = np.array([int(m[k] == "boston-seaport") for k in log])
    v = d["events"][z["occluded"]]
    f, q, uid = v[:, :3].astype(int).T
    ids, idx, inv = np.unique(uid, return_index=True, return_inverse=True)
    assert len(np.unique(np.column_stack([f, uid]), axis=0)) == len(v)
    log_id = code[f[idx]]
    assert (log_id[inv] == code[f]).all()
    single = {}
    distance = np.full(len(v), np.inf)
    for t in np.unique(f):
        k = frames[t]
        b = part(g, "boxes", k)
        xy = b[np.isin(b[:, 1], (8, 11)) & (b[:, 10] >= 3), 3:5].astype(float)
        clear = ~blocked(np.zeros(2), xy, cars(g, k)).any(0)
        ids_here = np.flatnonzero(z["pool"][t])
        here = np.flatnonzero(f == t)
        pos = np.searchsorted(ids_here, q[here])
        assert (ids_here[pos] == q[here]).all()
        distance[here] = cdist(v[here, 6:8], xy).min(1, initial=np.inf)
        for key, a in [("random", xy[:0]), ("nearest", xy), ("clear", xy[clear])]:
            costs = (
                cdist(CENTRES[ids_here], a).min(1)
                if len(a)
                else np.full(len(ids_here), 100.0)
            ).astype("f")
            if key == "nearest":
                np.testing.assert_allclose(costs, -z["nearest"][t, ids_here], atol=1e-5)
            p = single.setdefault(key, np.zeros(len(v)))
            p[here] = [probabilities(costs, i) for i in pos]
    expected = {}
    for key, x in single.items():
        miss = np.ones(len(ids))
        np.multiply.at(miss, inv, 1 - x)
        expected[key] = 1 - miss
    nearest = np.full(len(ids), np.inf)
    np.minimum.at(nearest, inv, distance)
    w = weights(tuple(city))
    stats = []
    logs = []
    for group, mask in [
        ("both", np.ones(len(ids), bool)),
        ("within12", nearest <= 12),
        ("beyond12", nearest > 12),
        ("no_anchor", np.isinf(nearest)),
    ]:
        if not mask.any():
            continue

        def by(x):
            return np.bincount(log_id[mask], weights=x[mask], minlength=len(log))

        n = by(np.ones(len(ids)))
        for a, b in [("nearest", "random"), ("clear", "random"), ("nearest", "clear")]:
            left, right = by(expected[a]), by(expected[b])
            den = w @ n
            ok = den > 0
            lo, hi = np.percentile(
                100 * (w @ (left - right))[ok] / den[ok], [2.5, 97.5]
            )
            meta = dict(data=name, group=group, model=a, ref=b)
            stats.append(
                dict(
                    **meta,
                    n=n.sum(),
                    left=left.sum(),
                    right=right.sum(),
                    delta=100 * (left - right).sum() / n.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
            for i, c in enumerate(city):
                logs.append(
                    dict(
                        **meta,
                        unit=i,
                        city_group=c,
                        n=n[i],
                        left=left[i],
                        right=right[i],
                    )
                )
    pd.DataFrame(stats).to_csv(
        OUT / f"anchors_{name}.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(logs).to_csv(
        OUT / f"anchors_{name}_logs.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
