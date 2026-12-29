"""Predict the arrival of a real stationary-box return. Keep later labels out of the inputs."""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from common import get, W, OUT, bundle, cells, part, CENTRES
from visibility import motion
from uncover import vehicles, POINT
from rays import intersect
from labels import static
from rings import inside
from sector import index, angles, N
from features import project
from acquisition import train, inputs
from score import choose, weights


def extract():
    z = get("ground")
    s, g, j, qi = bundle()
    with np.load(Path(os.environ["NUSC_WORK"]) / "nested_raw.npz") as x:
        extra = {n: x[n] for n in ["time", "laser", "laser_idx"]}
    lookup = {int(t): i for i, t in enumerate(extra["time"])}
    born = {}
    for k in range(len(g["time"])):
        for uid in part(g, "boxes", k)[:, 0]:
            born.setdefault(int(uid), k)
    pool = z["pool"] & (z["tau"][:, None] <= 1.5)
    gap = np.zeros_like(pool)
    moving = gap.copy()
    records = []
    for f, i in enumerate(qi):
        if not pool[f].any():
            continue
        k = j[i]
        b, _, v, _ = motion(g, k, select=vehicles)
        hit = intersect(g["origin"][k], POINT, b)
        assert hit.any(0)[pool[f]].all()
        dif = CENTRES[None] - b[:, None, 3:5]
        c, sn = np.cos(b[:, 9:10]), np.sin(b[:, 9:10])
        x = np.maximum(0, abs(dif[:, :, 0] * c + dif[:, :, 1] * sn) - b[:, 6:7] / 2)
        y = np.maximum(0, abs(dif[:, :, 1] * c - dif[:, :, 0] * sn) - b[:, 7:8] / 2)
        gap[f] = pool[f] & ~(((x**2 + y**2 < 4) & hit).any(0))
        moving[f] = gap[f] & hit[np.linalg.norm(v, axis=1) >= 1].any(0) & z["unseen"][f]
        # The following loop uses future data to form outcome labels only.
        u = j[i + 1]
        box = part(g, "boxes", u).astype(float)
        box = box[static(box)]
        if not len(box):
            continue
        initial = np.array([born[int(id_)] > k for id_ in box[:, 0]])
        key = lookup.get(int(s["time"][i + 1]))
        a = part(s, "laser", i + 1) if key is None else part(extra, "laser", key)
        p = a[:, :3].astype(float) / 100
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        xy = project(p, m)
        tile = cells(xy)
        mask = (
            (p[:, 2] >= 0.3)
            & (p[:, 2] <= 2.5)
            & ((p[:, :2] ** 2).sum(1) > 9)
            & (tile >= 0)
            & pool[f, tile]
        )
        ok = np.flatnonzero(mask)
        sel = ok[inside(p[ok], box)]
        if not len(sel):
            continue
        src = project(g["origin"][u : u + 1], m)
        ang = index(angles(xy[sel] - src), 0)
        new = np.isin(a[sel, 3], [14, 18, 20, 22])
        mark = inside(p[sel], box[np.isin(box[:, 1], (8, 11))])
        first = inside(p[sel], box[initial])
        records.append(
            np.column_stack([np.full(len(sel), f), tile[sel], ang, new, mark, first])
        )
    rec = np.concatenate(records).astype(int)
    chan = get("channels")["samples"]
    ref = chan[chan[:, 5] == 1, :4]
    np.testing.assert_array_equal(rec[:, :4], ref)
    target = np.zeros_like(pool)
    sub = rec[rec[:, 3] == 0]
    target[sub[:, 0], sub[:, 1]] = True
    np.savez(W / "static.npz", gap=gap, moving=moving, rec=rec, target=target)
    print("targets", target.sum(), gap.sum(), moving.sum(), flush=True)


def evaluate():
    z, d, data = get("ground"), get("frames"), get("static")
    scores = get("acq_fold_fixed")
    scores["low"] = get("acq_fold_low1", "speed")["speed"]
    scores["elevated"] = get("acq_fold_high1", "speed")["speed"]
    scores["early"] = get("acq_fold_first", "speed")["speed"]
    wish = index(angles(inputs(d, z)[0][:, :, 4:6]), 0)
    tie = np.random.default_rng(107).random((len(d["q"]), N))
    ids, ix, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][ix] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    f, q, sec, other, mark, first = data["rec"].T
    pairs = [
        ("history", "location"),
        ("speed", "history"),
        ("speed", "frozen"),
        ("speed", "low"),
        ("speed", "elevated"),
        ("speed", "early"),
    ]
    rows = []
    logs = []

    def count(v):
        return np.bincount(code, weights=v.sum(1), minlength=len(ids)).astype(int)

    for group, pool in [
        ("pool", z["pool"] & (z["tau"][:, None] <= 1.5)),
        ("gap", data["gap"]),
        ("moving", data["moving"]),
    ]:
        cells10 = choose(scores, 10, pool)
        ix, jx = np.nonzero(pool)
        sectors = {}
        for key, v in scores.items():
            area = np.zeros_like(tie)
            np.add.at(area, (ix, wish[ix, jx]), v[ix, jx])
            choice = np.lexsort((tie, -area), axis=1)[:, 0]
            sectors[key] = choice[f] == sec
        for sample, base in [("main", other == 0), ("extra", other == 1)]:
            frames = (
                (z["tau"] <= 1.5)
                if sample == "main"
                else get("channels", "covered")["covered"]
            )
            for endpoint, y in [
                ("fixed", base),
                ("marker", base & (mark == 1)),
                ("first", base & (first == 1)),
            ]:
                valid = y & pool[f, q]
                target = np.zeros_like(pool)
                target[f[valid], q[valid]] = True
                n = count(target)
                if not n.sum():
                    continue
                for policy in ["cells", "sector"]:
                    hits = {}
                    for name in scores:
                        sel = valid & (
                            cells10[name][f, q] if policy == "cells" else sectors[name]
                        )
                        hit = np.zeros_like(pool)
                        hit[f[sel], q[sel]] = True
                        hits[name] = hit
                    for a, b in pairs:
                        meta = dict(
                            group=group,
                            sample=sample,
                            endpoint=endpoint,
                            policy=policy,
                            model=a,
                            ref=b,
                        )
                        lft, rgt = count(hits[a]), count(hits[b])
                        den = w @ n
                        use = den > 0
                        lo, hi = np.percentile(
                            100 * (w @ (lft - rgt))[use] / den[use], [2.5, 97.5]
                        )
                        rows.append(
                            dict(
                                **meta,
                                active=(pool.any(1) & frames).sum(),
                                checks=np.minimum(pool[frames].sum(1), 10).sum()
                                if policy == "cells"
                                else frames.sum(),
                                eligible=pool[frames].sum(),
                                contributing=(n > 0).sum(),
                                n=n.sum(),
                                left=lft.sum(),
                                right=rgt.sum(),
                                gain=(hits[a] & ~hits[b]).sum(),
                                loss=(hits[b] & ~hits[a]).sum(),
                                delta=100 * (lft - rgt).sum() / n.sum(),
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
                                    left=lft[i],
                                    right=rgt[i],
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "stationary.csv", index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(OUT / "stationary_logs.csv", index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "extract":
            extract()
        elif arg == "train":
            train("fold", static_only=True)
        elif arg == "score":
            evaluate()
