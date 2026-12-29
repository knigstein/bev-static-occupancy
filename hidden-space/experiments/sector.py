"""Angular budget test using real archived returns in a stabilized reference."""

import sys
import numpy as np
import pandas as pd
from common import get, W, OUT, bundle, cells, part, T
from features import project
from acquisition import inputs
from score import weights

N = 24


def angles(v):
    return np.rad2deg(np.arctan2(v[..., 1], v[..., 0]))


def index(a, offset):
    return np.floor((a + 7.5 - offset) / 15).astype(int) % N


def extract():
    s, g, j, qi = bundle()
    z = get("ground")
    pool = z["pool"] & (z["tau"][:, None] <= 1.5)
    data = []
    for f, i in enumerate(qi):
        if not pool[f].any():
            continue
        k, u = j[i], j[i + 1]
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        b = part(s, "laser", i + 1)
        p = b[:, :3].astype(float) / 100
        h = p[:, 2]
        high = (h >= 0.3) & (h <= 2.5) & (np.sum(p[:, :2] ** 2, axis=1) > 9.0)
        low = (h >= -0.5) & (h < 0.3)
        xy = project(p, m)
        tile = cells(xy)
        sel = (tile >= 0) & pool[f, tile] & (low | high)
        if not sel.any():
            continue
        origin = project(g["origin"][u : u + 1], m)
        data.append(
            np.column_stack(
                [np.full(sel.sum(), f), tile[sel], angles(xy[sel] - origin), high[sel]]
            )
        )
    f, q, a, high = np.concatenate(data).T
    f, q, high = f.astype(int), q.astype(int), high.astype(bool)
    for label, mask in (("low", ~high), ("high", high)):
        count = np.zeros_like(pool, int)
        np.add.at(count, (f[mask], q[mask]), 1)
        np.testing.assert_array_equal(count, z[label] * pool)
    np.savez(W / "angular.npz", f=f, q=q, azimuth=a, high=high)


def run(kind):
    d = get("frames")
    z = get("ground")
    points = get("angular")
    frames = z["tau"] <= 1.5
    pool = z["pool"] & frames[:, None]
    ids, idx, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][idx] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    feat = inputs(d, z)[0]
    bearing = angles(feat[:, :, 4:6])
    scores = get(f"acq_{kind}_low1")
    scores.update(volume=pool, ego=z["take"][:, 0], move=z["take"][:, 1])
    pairs = [
        ("ego", "volume"),
        ("move", "ego"),
        ("move", "volume"),
        ("move_fallback", "ego_fallback"),
        ("speed", "move_fallback"),
        ("location", "volume"),
        ("history", "location"),
        ("speed", "history"),
        ("speed", "frozen"),
        ("speed", "move"),
        ("accel", "speed"),
    ]
    f, q, high = points["f"], points["q"], points["high"]
    t = np.random.default_rng(107).random((len(pool), N))

    def count(x):
        return np.bincount(code, weights=x, minlength=len(ids)).astype(int)

    rows = []
    logs = []
    for delta in [0.0, 7.5]:
        actual = index(points["azimuth"], delta)
        wish = index(bearing, delta)
        a, b = np.nonzero(pool)
        ranks = {}
        for key, v in scores.items():
            area = np.zeros_like(t)
            assert np.isfinite(v[pool]).all()
            np.add.at(area, (a, wish[a, b]), v[a, b])
            ranks[key] = np.lexsort((t, -area), axis=1).argsort(1)
            if key in ("move", "ego"):
                # Exploratory reviewer control. Do not choose an arbitrary sector
                # when every forecast is zero in this scan.
                ranks[key + "_fallback"] = np.where(
                    (area.max(axis=1) == 0)[:, None], ranks["volume"], ranks[key]
                )
        for k in [1, 3]:
            hits = {}
            for key, r in ranks.items():
                take = r[f, actual] < k
                observed = np.zeros((len(pool), T, 2), int)
                np.add.at(observed, (f[take], q[take], high[take].astype(int)), 1)
                hits[key] = dict(
                    low1=observed[:, :, 0] >= 1,
                    low3=observed[:, :, 0] >= 3,
                    high1=observed[:, :, 1] >= 1,
                )
            for end, y in dict(
                low1=z["low"] >= 1, low3=z["low"] >= 3, high1=z["high"] >= 1
            ).items():
                n = count((y & pool).sum(1))
                for x, r in pairs:
                    a1, b1 = hits[x][end], hits[r][end]
                    assert np.all(a1 <= (y & pool)) and np.all(b1 <= (y & pool))
                    lft, rgt = count(a1.sum(1)), count(b1.sum(1))
                    diff = lft - rgt
                    meta = dict(
                        split=kind, offset=delta, k=k, endpoint=end, model=x, ref=r
                    )
                    nf = count(frames)
                    u = 100 * (w @ diff) / (w @ n)
                    lo, hi = np.percentile(u, [2.5, 97.5])
                    rows.append(
                        dict(
                            **meta,
                            frames=nf.sum(),
                            active=pool.any(1).sum(),
                            n=n.sum(),
                            left=lft.sum(),
                            right=rgt.sum(),
                            pct=100 * lft.sum() / n.sum(),
                            ref_pct=100 * rgt.sum() / n.sum(),
                            delta=100 * diff.sum() / n.sum(),
                            lo=lo,
                            hi=hi,
                            extra_per100=100 * diff.sum() / nf.sum(),
                            different=((ranks[x] < k) != (ranks[r] < k))
                            .any(1)[frames]
                            .sum(),
                        )
                    )
                    for j, c in enumerate(city):
                        logs.append(
                            dict(
                                **meta,
                                unit=j,
                                city=c,
                                frames=nf[j],
                                n=n[j],
                                left=lft[j],
                                right=rgt[j],
                            )
                        )
    pd.DataFrame(rows).to_csv(
        OUT / f"sector_{kind}.csv", index=False, float_format="%.7f"
    )
    pd.DataFrame(logs).to_csv(OUT / f"sector_{kind}_logs.csv", index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "extract":
            extract()
        else:
            run(arg)
