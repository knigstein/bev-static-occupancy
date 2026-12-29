"""Comparable marker-centre task using privileged tracks on nuScenes and Argoverse 2."""

from collections import defaultdict
import sys
import numpy as np
import joblib
from common import W, T, get, part, counts, cells, CENTRES as Q
from features import project, nearest
from fit import estimate


def table(name):
    return get("tracks" if name == "nu" else "av_" + name)


def compute(name, bollard=False):
    g = table(name)
    if bollard:
        name += "_bollard"
    marker = (8, 11, 99) if bollard else (8, 11)
    n = len(g["step"])
    all_frames = np.arange(n - 4)
    times = all_frames[(g["step"][:-4] >= 4) & (g["scene"][:-4] == g["scene"][4:])]
    first = {}
    first_hit = {}
    static = []
    act = []
    for i in range(n):
        b = part(g, "boxes", i).astype(float)
        z = b[np.isin(b[:, 1], marker)]
        for obj in z:
            first.setdefault(obj[0], i)
            if obj[10] > 0:
                first_hit.setdefault(obj[0], i)
        static.append(z)
        # Use only supported motor vehicles and speed, not a dataset-specific parked label.
        a = b[np.isin(b[:, 1], (14, 15, 16, 22)) & (b[:, 10] >= 5)]
        act.append({v[0]: v for v in a})
    fixed = np.column_stack([Q[:, 0], Q[:, 1], abs(Q[:, 1]), np.linalg.norm(Q, axis=1)])
    X = np.empty((len(times), T, 20), "f")
    available = np.empty((len(times), T), bool)
    all_y = np.zeros_like(available)
    y = np.zeros_like(available)
    records = []
    for f, i in enumerate(times):
        inv = np.linalg.inv(g["pose"][i])
        marks = static[i]
        marks = marks[marks[:, 10] >= 3]
        xy = marks[:, 3:5]
        available[f] = counts(xy) == 0
        feat = nearest(xy, None)
        if len(xy):
            dist = np.linalg.norm(Q[:, None, :] - xy, axis=2)
            feat.extend([(dist <= r).sum(axis=1) for r in (5, 12)])
        else:
            feat.extend([np.zeros(T), np.zeros(T)])
        actors = sorted(act[i].keys() & act[i - 2].keys() & act[i - 4].keys())
        movement = np.zeros((T, 10))
        if actors:
            loc = [
                project(np.stack([act[u][v][3:6] for v in actors]), inv @ g["pose"][u])
                for u in (i, i - 2, i - 4)
            ]
            a, b = (
                (g["time"][i] - g["time"][i - 2]) * 1.0e-6,
                (g["time"][i - 2] - g["time"][i - 4]) * 1.0e-6,
            )
            v = (loc[0] - loc[1]) / a
            s = np.linalg.norm(v, axis=1)
            use = (s >= 1) & (s <= 35) & (np.linalg.norm(loc[0], axis=1) < 50)
            if use.any():
                accel = (v - (loc[1] - loc[2]) / b) * 2 / (a + b)
                delta = Q[:, None, :] - loc[0][use]
                speed = s[use]
                unit = v[use] / speed[:, None]
                d = np.linalg.norm(delta, axis=2)
                near = d.argmin(1)
                r = np.arange(T)
                along = (delta * unit).sum(2)
                perp = delta[:, :, 1] * unit[:, 0] - delta[:, :, 0] * unit[:, 1]
                lon = (accel[use] * unit).sum(1)
                lat = accel[use, 1] * unit[:, 0] - accel[use, 0] * unit[:, 1]
                movement = np.column_stack(
                    [
                        d.min(1),
                        delta[r, near],
                        speed[near],
                        along[r, near],
                        perp[r, near],
                        lon[near],
                        lat[near],
                        np.abs(lat[near]),
                        np.abs(lon[near]),
                    ]
                )
        X[f] = np.column_stack([fixed, *feat, movement])
        previous = {a[0] for u in range(i - 4, i + 1) for a in static[u] if a[10] > 0}
        upcoming = defaultdict(list)
        for u in range(i + 1, i + 5):
            z = static[u]
            if not len(z):
                continue
            moved = project(z[:, 3:6], inv @ g["pose"][u])
            for obs, p in zip(z, moved):
                upcoming[obs[0]].append((u, obs[10], p))
        for idx, seq in upcoming.items():
            support = [z for z in seq if z[1] >= 3]
            if not support:
                continue
            u, _, p = support[0]
            if max(np.linalg.norm(z[2] - p) for z in seq) > 0.75:
                continue
            q = cells(p[None])[0]
            if q < 0 or not available[f, q]:
                continue
            all_y[f, q] = True
            if idx in previous:
                continue
            y[f, q] = True
            records.append(
                (
                    f,
                    q,
                    idx,
                    int(first[idx] > i),
                    int(first_hit[idx] > i),
                    (g["time"][u] - g["time"][i]) * 1.0e-6,
                    *p,
                )
            )
    assert np.isfinite(X).all() and np.all(y <= all_y) and np.all(y <= available)
    np.save(W / ("ext_" + name + "_x.npy"), X)
    np.savez(
        W / ("ext_" + name + ".npz"),
        time=g["time"][times],
        logs=g["logs"][times],
        scene=g["scene"][times],
        available=available,
        y=y,
        all_y=all_y,
        events=np.asarray(records).reshape(-1, 8),
    )
    print(name, len(times), len(records), y.sum(), all_y.sum(), flush=True)


DIMS = {
    "position": 4,
    "distance": 5,
    "neighbour": 10,
    "velocity": 16,
    "motion": 20,
    "any": 10,
}


def fit():
    d = get("ext_nu")
    x = np.load(W / "ext_nu_x.npy", mmap_mode="r")
    negative = np.random.default_rng(3121).integers(12, size=d["y"].shape) == 0
    for key, col in DIMS.items():
        y = d["all_y" if key == "any" else "y"]
        use = d["available"] & (y | negative)
        model = estimate().fit(x[:, :, :col][use], y[use])
        joblib.dump(model, W / ("external_" + key + ".joblib"))
        print(key, y[use].sum(), use.sum(), flush=True)


def predict(name):
    d = get("ext_" + name)
    x = np.load(W / ("ext_" + name + "_x.npy"), mmap_mode="r")
    scores = {}
    for key, col in DIMS.items():
        model = joblib.load(W / ("external_" + key + ".joblib"))
        for cf in [False, True] if key == "motion" else [False]:
            a = np.full(d["y"].shape, -np.inf, "f")
            for i in range(0, len(a), 800):
                ix = slice(i, i + 800)
                valid = d["available"][ix]
                z = x[ix, :, :col][valid]
                if cf:
                    z[:, -4:] = 0
                a[ix][valid] = model.predict_proba(z)[:, 1]
            scores["neutral" if cf else key] = a
    np.savez(W / ("ext_scores_" + name + ".npz"), **scores)
    print(name, "predicted", flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job.startswith("predict_"):
            predict(job[8:])
        else:
            compute(job.removesuffix("_bollard"), job.endswith("_bollard"))
