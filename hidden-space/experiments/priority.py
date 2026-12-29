"""Change only the learning objective under identical sensor-only search and cost."""

import sys
import numpy as np
import pandas as pd
from common import W, OUT, get, bundle, part, cells
from fit import arr
from labels import static, in_box, crop_ok
from features import project, scan
from rings import inside
from sector import angles, index, N
from acquisition import observed_inputs
from sensor import pool, outcomes
from score import weights, choose


def extract():
    s, g, j, qi = bundle()
    eligible = pool()
    first = {}
    for k in range(len(g["time"])):
        for uid in part(g, "boxes", k)[:, 0]:
            first.setdefault(uid, k)
    records = []
    valid = arr("crop") & ~arr("past")
    for f, i in enumerate(qi):
        if not eligible[f].any():
            continue
        k, u = j[i], j[i + 1]
        b = part(g, "boxes", u).astype(float)
        b = b[static(b) & np.array([first[v] > k for v in b[:, 0]], bool)]
        if not len(b):
            continue
        p = scan(s, i + 1)[0]
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        xy = project(p, m)
        tile = cells(xy)
        good = (tile >= 0) & eligible[f, tile]
        if not good.any():
            continue
        origin = project(g["origin"][u : u + 1], m)
        sec = index(angles(xy[good] - origin), 0)
        guard = np.ones(len(b), bool)
        for r in range(3):
            hi, _, rad = scan(s, i - r)
            trans = np.linalg.inv(g["pose"][u]) @ g["pose"][j[i - r]]
            pts = np.vstack([project(hi, trans), project(rad, trans)])
            guard &= crop_ok(b, trans) & ~in_box(b, pts, 0.5)
        for t, row in enumerate(b):
            match = inside(p[good], row[None])
            for cell, sector in np.unique(
                np.column_stack([tile[good][match], sec[match]]), axis=0
            ):
                records.append(
                    (
                        f,
                        cell,
                        sector,
                        row[0],
                        guard[t] & valid[f, cell],
                        row[1] in [8, 11],
                    )
                )
    rec = np.array(records, int)
    f, q, sec = rec[:, :3].T
    ref = arr("sensor_points")
    first_rows = np.unique(ref[ref[:, 5] == 1, :3], axis=0)
    np.testing.assert_array_equal(np.unique(rec[:, :3], axis=0), first_rows)
    np.save(W / "first_returns.npy", rec)
    print("new stationary returns", len(rec), len(np.unique(rec[:, 3])), flush=True)


def timing(d, obj):
    g = get("tracks", "time", "boxes", "boxes_idx")
    uid, ii = np.unique(g["boxes"][:, 0].astype(int), return_index=True)
    f = obj[:, 0]
    where = np.searchsorted(uid, obj[:, 3])
    assert (uid[where] == obj[:, 3]).all()
    start = np.searchsorted(g["boxes_idx"], ii[where], side="right") - 1
    end = d["j"][f] + np.rint(get("ground", "tau")["tau"][f] * 2).astype(int)
    assert ((d["j"][f] < start) & (start <= end)).all()
    lag = (g["time"][start] - d["decision"][f]) * 1e-6
    assert (lag > 0).all()
    return start == end, lag >= 1.0


def evaluate(tag="priority", cross=False, subset="all", controls=False):
    d, z = get("frames"), get("ground", "tau")
    p = pool()
    v = arr("sensor_points")
    obj = arr("first_returns")
    frames = z["tau"] <= 1.5
    if subset != "all":
        frames = np.isin(d["step"], [5, 13, 21])
        p = p & frames[:, None]
        if subset == "other":
            v = arr("extra_points")
            obj = arr("extra_returns")
        else:
            v = v[frames[v[:, 0]]]
            obj = obj[frames[obj[:, 0]]]
    prefix = "transfer" if cross else "observed"
    f, q, sec, uid, guard, small = obj.T
    y = outcomes(v)
    exact, lead = timing(d, obj)
    scores = {}
    for name in ["fixed", "first", "low1"] + (
        ["centre", "footprint"] if controls else []
    ):
        g = get(f"{prefix}_{name}")
        scores[name] = g["history"]
        scores[name + "_xy"] = g["location"]
        scores[name + "_cur"] = g["current"]
    scores["one"] = scores["fixed"] + scores["first"]
    scores["two"] = scores["fixed"] + 2 * scores["first"]
    take = choose(scores, 10, p)
    pos = observed_inputs(d, z)[0][:, :, 4:6]
    pred = index(angles(pos), 0)
    tie = np.random.default_rng(107).random((len(p), N))
    ia, ib = np.nonzero(p)
    sector = {}
    area_hits = {}
    for name, prob in scores.items():
        area = np.zeros_like(tie)
        np.add.at(area, (ia, pred[ia, ib]), prob[ia, ib])
        sector[name] = np.lexsort((tie, -area), axis=1)[:, 0]
        area_hits[name] = outcomes(v[sector[name][v[:, 0]] == v[:, 2]])
    units, where, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][where] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    results = []
    logs = []
    pairs = [
        ("fixed", "low1"),
        ("first", "fixed"),
        ("first", "low1"),
        ("first", "first_xy"),
        ("fixed", "fixed_xy"),
        ("first", "first_cur"),
        ("fixed", "fixed_cur"),
        ("first_cur", "fixed_cur"),
        ("one", "fixed"),
        ("two", "fixed"),
        ("first_xy", "fixed_xy"),
        ("first_cur", "first_xy"),
    ]
    if controls:
        pairs.extend(
            [("first", "centre"), ("first", "footprint"), ("footprint", "fixed")]
        )
    total_checks = int(np.minimum(p.sum(1), 10).sum())

    def tally(h, units_for_rows, policy, group):
        def count(mask):
            return np.bincount(units_for_rows[mask], minlength=len(units))

        n = count(np.ones(len(units_for_rows), bool))
        den = w @ n
        keep = den > 0
        for a, b in pairs:
            x, r = h[a], h[b]
            left, right = count(x), count(r)
            plus, minus = count(x & ~r), count(~x & r)
            info = dict(policy=policy, group=group, model=a, ref=b)
            lo, hi = np.percentile(
                100 * (w @ (left - right))[keep] / den[keep], [2.5, 97.5]
            )
            results.append(
                dict(
                    **info,
                    checks=total_checks if policy == "cells" else int(frames.sum()),
                    n=n.sum(),
                    contributing=(n > 0).sum(),
                    left=left.sum(),
                    right=right.sum(),
                    gain=plus.sum(),
                    loss=minus.sum(),
                    delta=100 * (left - right).sum() / n.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
            for i, c in enumerate(city):
                logs.append(
                    dict(
                        **info,
                        unit=i,
                        city=c,
                        n=n[i],
                        left=left[i],
                        right=right[i],
                        gain=plus[i],
                        loss=minus[i],
                    )
                )

    for policy in ["cells", "sector"]:
        for label, target in y.items():
            picks = {
                name: (
                    take[name][target]
                    if policy == "cells"
                    else area_hits[name][label][target]
                )
                for name in scores
            }
            tally(picks, code[np.nonzero(target)[0]], policy, label)
        for label, mask in [
            ("objects", uid >= 0),
            ("first_at_scan", exact),
            ("guard_at_scan", exact & (guard > 0)),
            ("one_second", lead),
            ("guard_one_second", lead & (guard > 0)),
            ("guarded", guard > 0),
            ("markers", small > 0),
            ("guarded_markers", (guard > 0) & (small > 0)),
        ]:
            ids, ix, inv = np.unique(uid[mask], return_index=True, return_inverse=True)
            if not len(ids):
                continue
            key = code[f[mask][ix]]
            assert (key[inv] == code[f[mask]]).all()
            picks = {}
            for name in scores:
                yes = take[name][f, q] if policy == "cells" else sector[name][f] == sec
                picks[name] = np.bincount(inv[yes[mask]], minlength=len(ids)) > 0
            tally(picks, key, policy, label)
    pd.DataFrame(results).to_csv(OUT / (tag + ".csv"), index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(OUT / (tag + "_logs.csv"), index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"extract": extract, "score": evaluate}[arg]()
