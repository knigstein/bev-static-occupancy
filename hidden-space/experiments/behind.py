"""Restricted search behind vehicles. Geometric test, no physical invisibility claim."""

import sys
import numpy as np
from scipy.spatial.distance import cdist
import pandas as pd
from common import get, W, OUT, part, CENTRES as Q
from visibility import cars, blocked
from external import table
from features import project
from score import choose, compare


def hidden(b, q):
    seg = blocked(np.zeros(2), q, b)
    d = q[None] - b[:, None, 3:5]
    c, s = np.cos(b[:, 9:10]), np.sin(b[:, 9:10])
    dx = np.maximum(0, abs(d[:, :, 0] * c + d[:, :, 1] * s) - b[:, 6:7] / 2)
    dy = np.maximum(0, abs(d[:, :, 1] * c - d[:, :, 0] * s) - b[:, 7:8] / 2)
    return seg.any(0) & ~((dx**2 + dy**2 < 4) & seg).any(0)


def line_scores(points, q):
    if not len(points):
        return np.full(len(q), -100.0), np.full(len(q), -103.0)
    dist = cdist(q, points)
    closest = -dist.min(1)
    lengths = cdist(points, points)
    i, j = np.nonzero(np.triu((lengths >= 1) & (lengths <= 12), k=1))
    if not len(i):
        return closest, closest - 3
    keep = (dist[:, i].min(0) <= 12) | (dist[:, j].min(0) <= 12)
    i, j = i[keep], j[keep]
    v = (points[i] - points[j]) / lengths[i, j, None]
    diff = q[:, None] - points[None, i]
    proj = abs(diff[:, :, 0] * v[:, 1] - diff[:, :, 1] * v[:, 0])
    good = (dist[:, i] <= 12) | (dist[:, j] <= 12)
    pen = np.where(good, proj, 3.0).min(axis=1, initial=3.0)
    return closest, closest - pen


def build(name):
    g = table(name)
    data = get("ext_" + name)
    frames = np.flatnonzero((g["step"][:-4] >= 4) & (g["scene"][:-4] == g["scene"][4:]))
    assert np.array_equal(g["time"][frames], data["time"])
    valid = data["available"]
    pool = np.zeros_like(valid)
    nearest = np.zeros(valid.shape, "f")
    line = nearest.copy()
    ev = data["events"]
    f, q = ev[:, :2].astype(int).T
    occluded = np.zeros(len(f), bool)
    opens = np.zeros_like(occluded)
    ind = np.r_[0, np.bincount(f, minlength=len(frames)).cumsum()]
    assert (f[1:] >= f[:-1]).all()
    for i, k in enumerate(frames):
        b = cars(g, k)
        if not len(b):
            continue
        pool[i] = valid[i] & hidden(b, Q)
        if not pool[i].any():
            continue
        z = part(g, "boxes", k)
        occupied = z[np.isin(z[:, 1], (8, 11)) & (z[:, 10] >= 3), 3:5].astype(float)
        nearest[i, pool[i]], line[i, pool[i]] = line_scores(occupied, Q[pool[i]])
        idx = np.arange(ind[i], ind[i + 1])
        use = idx[pool[i, q[idx]]]
        if not len(use):
            continue
        occluded[use] = hidden(b, ev[use, 6:8])
        for r in use[occluded[use]]:
            u = (
                k
                + 1
                + np.argmin(
                    np.abs((g["time"][k + 1 : k + 5] - g["time"][k]) * 1e-6 - ev[r, 5])
                )
            )
            assert abs((g["time"][u] - g["time"][k]) * 1e-6 - ev[r, 5]) < 1e-5
            m = np.linalg.inv(g["pose"][u]) @ g["pose"][k]
            pos = project(ev[r : r + 1, 6:8], m)
            opens[r] = not blocked(np.zeros(2), pos, cars(g, u)).any()
    assert (occluded <= pool[f, q]).all()
    np.savez(
        W / f"behind_{name}.npz",
        pool=pool,
        nearest=nearest,
        line=line,
        occluded=occluded,
        opens=opens,
    )
    print(name, pool.sum(), occluded.sum(), opens.sum(), flush=True)


def evaluate(name):
    data = get("ext_" + name)
    z = get("behind_" + name)
    pool = z["pool"]
    scores = {
        **get("ext_scores_" + name),
        **get("extra_" + name),
        "nearest": z["nearest"],
        "line": z["line"],
    }
    group, code = np.unique(
        data["logs" if name == "nu" else "scene"], return_inverse=True
    )
    city = np.zeros(len(group), int)
    if name == "nu":
        d = get("tracks", "city", "logs")
        lookup = dict(zip(d["logs"], d["city"]))
        city = np.array([int(lookup[k] == "boston-seaport") for k in group])
    ev = data["events"]
    f, q, uid = ev[:, :3].astype(int).T
    rows = []
    counts = []
    logs = []
    pairs = [
        ("neighbour", "position"),
        ("neighbour", "distance"),
        ("distance", "position"),
        ("nearest", "position"),
        ("line", "nearest"),
        ("neighbour", "nearest"),
        ("neighbour", "any"),
        ("any", "any_dist"),
        ("velocity", "neighbour"),
        ("motion", "velocity"),
    ]
    for k in (1, 3, 10):
        picks = choose(scores, k, pool)
        h = {m: v[f, q] for m, v in picks.items()}
        for label, mask in {
            "cell": pool[f, q],
            "both": z["occluded"],
            "first": z["occluded"] & (ev[:, 3] == 1),
            "opens": z["opens"],
            "first_opens": z["opens"] & (ev[:, 3] == 1),
        }.items():
            ids, idx, inv = np.unique(uid[mask], return_index=True, return_inverse=True)
            if not len(ids):
                continue
            codes = code[f[mask][idx]]
            scenes = data["scene"][f[mask][idx]]

            def total(x):
                return np.bincount(codes[x], minlength=len(group))

            n = total(np.ones(len(ids), bool))
            s = {
                m: np.bincount(inv[v[mask]], minlength=len(ids)) > 0
                for m, v in h.items()
            }
            info = dict(data=name, group=label, k=k)
            goal = np.zeros_like(pool)
            goal[f[mask], q[mask]] = True
            for m, a in s.items():
                counts.append(
                    dict(
                        **info,
                        model=m,
                        frames=len(pool),
                        active=pool.any(1).sum(),
                        eligible=pool.sum(),
                        checks=picks[m].sum(),
                        positive_cells=goal.sum(),
                        hit_cells=(picks[m] & goal).sum(),
                        n=len(ids),
                        found=a.sum(),
                        scenes=len(np.unique(scenes)),
                        hit_scenes=len(np.unique(scenes[a])),
                    )
                )
            for a, b in pairs:
                args = [
                    n,
                    total(s[a]),
                    total(s[b]),
                    total(s[a] & ~s[b]),
                    total(s[b] & ~s[a]),
                ]
                meta = dict(**info, model=a, ref=b)
                rows.append(dict(**meta, **compare(city, *args)))
                for u, nums in enumerate(zip(*args)):
                    logs.append(
                        dict(
                            **meta,
                            unit=u,
                            city_group=city[u],
                            **dict(zip(["n", "left", "right", "gain", "loss"], nums)),
                        )
                    )
    pd.DataFrame(counts).to_csv(OUT / f"behind_{name}_counts.csv", index=False)
    pd.DataFrame(rows).to_csv(
        OUT / f"behind_{name}.csv", index=False, float_format="%.7f"
    )
    pd.DataFrame(logs).to_csv(OUT / f"behind_{name}_logs.csv", index=False)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        build(split)
        evaluate(split)
