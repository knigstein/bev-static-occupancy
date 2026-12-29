"""Count actual point support per ID rather than per cell for the single-sector policy."""

import numpy as np
import pandas as pd
from labels import static
from common import OUT, get, bundle, part, cells
from features import scan, project
from rings import inside
from fit import arr
from priority import timing
from sector import index, angles, N
from sensor import pool
from acquisition import observed_inputs
from score import weights


def run(include_full=True):
    d, z = get("frames"), get("ground", "tau")
    s, g, j, qi = bundle()
    p = pool()
    obj = arr("first_returns")
    f, q, sec, uid, guard, mark = obj.T
    exact, lead = timing(d, obj)
    counts = np.zeros(len(obj), int)
    for a in np.unique(f):
        i = qi[a]
        k, u = j[i], j[i + 1]
        b = part(g, "boxes", u).astype(float)
        raw = scan(s, i + 1)[0]
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        xy = project(raw, m)
        tile = cells(xy)
        actual = index(angles(xy - project(g["origin"][u : u + 1], m)), 0)
        for r in np.flatnonzero(f == a):
            box = b[b[:, 0] == uid[r]]
            assert len(box) == 1
            counts[r] = inside(raw[(tile == q[r]) & (actual == sec[r])], box).sum()
    assert counts.min() >= 1
    units, ix, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][ix] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    ia, ib = np.nonzero(p)
    pred = index(angles(observed_inputs(d, z)[0][:, :, 4:6]), 0)
    tie = np.random.default_rng(107).random((len(d["q"]), N))
    rows = []
    logs = []
    all_ids, first_ix = np.unique(g["boxes"][:, 0].astype(int), return_index=True)
    starts = np.searchsorted(g["boxes_idx"], first_ix, side="right") - 1
    centred = []
    for ff in np.flatnonzero(p.any(1)):
        i = qi[ff]
        k, u = j[i], j[i + 1]
        b = part(g, "boxes", u).astype(float)
        born = starts[np.searchsorted(all_ids, b[:, 0])]
        c = cells(project(b[:, 3:6], np.linalg.inv(g["pose"][k]) @ g["pose"][u]))
        keep = static(b) & (c >= 0) & p[ff, c] & (born > k)
        centred.extend(
            (ff, int(a), int(r == u)) for a, r in zip(b[keep, 0], born[keep])
        )
    at, all_uid, when = np.array(centred).T
    assert len(np.unique(all_uid)) == len(all_uid)
    for kind in ["observed", "transfer"] + (["full"] if include_full else []):
        first = get(kind + "_first")
        scores = dict(
            first=first["history"],
            current=first["current"],
            location=first["location"],
            fixed=get(kind + "_fixed", "history")["history"],
            volume=p,
        )
        hits = {}
        for name, v in scores.items():
            area = np.zeros_like(tie)
            np.add.at(area, (ia, pred[ia, ib]), v[ia, ib])
            choice = np.lexsort((tie, -area), axis=1)[:, 0]
            hits[name] = (choice[f] == sec) * counts
        for group, select in [("centre", when >= 0), ("centre_exact", when > 0)]:
            unit = code[at[select]]

            def by_unit(mask):
                return np.bincount(unit[mask], minlength=len(units))

            n = by_unit(np.ones(len(unit), bool))
            den = w @ n
            valid = den > 0
            reached = {
                key: np.isin(all_uid[select], uid[v > 0]) for key, v in hits.items()
            }
            for ref in ["fixed", "location", "current", "volume"]:
                left, right = by_unit(reached["first"]), by_unit(reached[ref])
                info = dict(
                    split=kind, group=group, threshold=1, model="first", ref=ref
                )
                lo, hi = np.percentile(
                    100 * (w @ (left - right))[valid] / den[valid], [2.5, 97.5]
                )
                rows.append(
                    dict(
                        **info,
                        n=n.sum(),
                        sufficient=np.isin(all_uid[select], uid).sum(),
                        left=left.sum(),
                        right=right.sum(),
                        delta=100 * (left - right).sum() / n.sum(),
                        lo=lo,
                        hi=hi,
                    )
                )
                for k, c in enumerate(city):
                    logs.append(
                        dict(
                            **info, unit=k, city=c, n=n[k], left=left[k], right=right[k]
                        )
                    )
        for label, eligible in [
            ("objects", uid >= 0),
            ("first_at_scan", exact),
            ("guarded", guard > 0),
            ("guard_at_scan", exact & (guard > 0)),
            ("markers", mark > 0),
            ("one_second", lead),
        ]:
            ids, h, inv = np.unique(
                uid[eligible], return_index=True, return_inverse=True
            )
            unit = code[f[eligible][h]]

            def by(y):
                return np.bincount(unit[y], minlength=len(units))

            n = by(np.ones(len(ids), bool))
            den = w @ n
            ok = den > 0
            for threshold in [1, 3]:
                support = np.bincount(inv, weights=counts[eligible]) >= threshold
                seen = {
                    a: np.bincount(inv, weights=value[eligible]) >= threshold
                    for a, value in hits.items()
                }
                for b in ["fixed", "location", "current", "volume"]:
                    x, y = seen["first"], seen[b]
                    left, right = by(x), by(y)
                    a1, a2 = np.percentile(
                        100 * (w @ (left - right))[ok] / den[ok], [2.5, 97.5]
                    )
                    meta = dict(
                        split=kind,
                        group=label,
                        threshold=threshold,
                        model="first",
                        ref=b,
                    )
                    rows.append(
                        dict(
                            **meta,
                            n=n.sum(),
                            sufficient=support.sum(),
                            left=left.sum(),
                            right=right.sum(),
                            delta=100 * (left - right).sum() / n.sum(),
                            lo=a1,
                            hi=a2,
                        )
                    )
                    for k, c in enumerate(city):
                        logs.append(
                            dict(
                                **meta,
                                unit=k,
                                city=c,
                                n=n[k],
                                left=left[k],
                                right=right[k],
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "witness.csv", index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(OUT / "witness_logs.csv", index=False)


if __name__ == "__main__":
    run()
