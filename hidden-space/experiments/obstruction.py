"""Within one-sector decisions, decompose later static returns by the current blocker ID."""

import numpy as np
import pandas as pd
from common import OUT, bundle, get, part, cells
from features import scan, project
from labels import static
from rays import intersect
from uncover import vehicles, POINT
from acquisition import observed_inputs
from sector import angles, index, N
from rings import inside
from score import weights


def run():
    s, g, j, qi = bundle()
    d, z = get("frames"), get("ground")
    a = get("static")
    any_fixed = a["target"]
    self_hit = np.zeros_like(any_fixed)
    known = np.zeros_like(any_fixed)
    for f in np.flatnonzero(any_fixed.any(1)):
        i = qi[f]
        k, u = j[i], j[i + 1]
        b = vehicles(g, k)
        hit = intersect(g["origin"][k], POINT, b)
        later = part(g, "boxes", u).astype(float)
        later = later[static(later) & np.isin(later[:, 0], b[:, 0])]
        p = scan(s, i + 1)[0]
        tile = cells(project(p, np.linalg.inv(g["pose"][k]) @ g["pose"][u]))
        valid = (tile >= 0) & any_fixed[f, tile]
        for row in later:
            found = inside(p[valid], row[None])
            c = tile[valid][found]
            known[f, c] = True
            ray = hit[b[:, 0] == row[0]][0]
            self_hit[f, c[ray[c]]] = True
    assert (self_hit <= known).all() and (known <= any_fixed).all()
    ids, ix, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][ix] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    pool = z["pool"] & (z["tau"][:, None] <= 1.5)
    f, q, sec, other, mark, new = a["rec"].T
    wish = index(angles(observed_inputs(d, z)[0][:, :, 4:6]), 0)
    tie = np.random.default_rng(107).random((len(pool), N))
    ia, ib = np.nonzero(pool)
    hits = {}
    for name in ["fixed", "low1"]:
        score = get(f"acq_fold_{name}", "speed")["speed"]
        grid = np.zeros_like(tie)
        np.add.at(grid, (ia, wish[ia, ib]), score[ia, ib])
        take = np.lexsort((tie, -grid), axis=1)[:, 0]
        sel = (other == 0) & (take[f] == sec)
        mat = np.zeros_like(pool)
        mat[f[sel], q[sel]] = True
        hits[name] = mat
    rows = []
    logs = []

    def count(x):
        return np.bincount(code, weights=x.sum(1), minlength=len(ids)).astype(int)

    for label, mask in dict(
        all=any_fixed,
        blocker=self_hit,
        other=any_fixed & ~self_hit,
        known=known,
        unknown=any_fixed & ~known,
    ).items():
        n = count(mask)
        a, b = [count(hits[key] & mask) for key in ["fixed", "low1"]]
        lo, hi = np.percentile(100 * (w @ (a - b)) / (w @ n), [2.5, 97.5])
        rows.append(
            dict(
                group=label,
                n=n.sum(),
                left=a.sum(),
                right=b.sum(),
                net=(a - b).sum(),
                delta=100 * (a - b).sum() / n.sum(),
                lo=lo,
                hi=hi,
            )
        )
        for i, c in enumerate(city):
            logs.append(
                dict(group=label, unit=i, city=c, n=n[i], left=a[i], right=b[i])
            )
    pd.DataFrame(rows).to_csv(OUT / "obstruction.csv", index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(OUT / "obstruction_logs.csv", index=False)


if __name__ == "__main__":
    run()
