"""Predict line-of-sight change from past ego and vehicle motion. No future model input."""

import sys
from time import monotonic
import numpy as np
import pandas as pd
from common import get, W, OUT, T, CENTRES as Q, part
from features import project
from rays import intersect
from fit import arr, estimate
from summary import sweep
from score import Evaluation, choose
from anticipate import select_cases

POINT = np.column_stack([Q, np.full(T, 0.6)])


def vehicles(g, k):
    b = part(g, "boxes", k)
    return b[
        np.isin(b[:, 1], (14, 15, 16, 17, 18, 19, 21, 22)) & (b[:, 10] >= 5)
    ].astype(float)


def features(g, k):
    b = vehicles(g, k)
    h = vehicles(g, k - 2)
    assert g["scene"][k] == g["scene"][k - 2]
    transform = np.linalg.inv(g["pose"][k]) @ g["pose"][k - 2]
    src = g["origin"][k]
    dt = (g["time"][k] - g["time"][k - 2]) * 1.0e-6
    old_origin = g["origin"][k - 2] @ transform[:3, :3].T + transform[:3, 3]
    ego = (src - old_origin) / dt
    ego[2] = 0
    _, new, old = np.intersect1d(b[:, 0], h[:, 0], return_indices=True)
    speed = np.zeros((len(b), 2))
    speed[new] = (b[new, 3:5] - project(h[old, 3:6], transform)) / dt
    speed[np.linalg.norm(speed, axis=1) > 35] = 0
    now = intersect(src, POINT, b)
    dist = np.linalg.norm(Q[None, :, :] - b[:, None, 3:5], axis=2)
    shortest = np.where(now, dist, 100).min(axis=0, initial=100)
    output = [now.any(axis=0), now.sum(axis=0), shortest, dist.min(axis=0, initial=100)]
    for dynamic in (False, True):
        for tau in (1, 2):
            moved = b.copy()
            if dynamic:
                moved[:, 3:5] += speed * tau
            target = intersect(src + ego * tau, POINT, moved)
            output.append(target.any(axis=0))
    return np.column_stack(output)


def compute():
    d = get("frames")
    g = get("tracks")
    start = monotonic()
    z = np.empty((len(d["j"]), T, 8), "f")
    future = np.empty((len(d["j"]), T, 2), bool)
    # This block is exclusively an evaluation target, in current-cell coordinates.
    for f, k in enumerate(d["j"]):
        z[f] = features(g, k)
        for r, u in enumerate([k + 2, k + 4]):
            assert g["scene"][k] == g["scene"][u]
            transform = np.linalg.inv(g["pose"][u]) @ g["pose"][k]
            pt = POINT @ transform[:3, :3].T + transform[:3, 3]
            future[f, :, r] = intersect(g["origin"][u], pt, vehicles(g, u)).any(axis=0)
        if f % 500 == 0:
            print(f, round(monotonic() - start, 1), flush=True)
    np.save(W / "sight.npy", z)
    np.save(W / "next_sight.npy", future)
    # Reveal is a geometric event here, irrespective of the existence of a target.
    rows = []
    for r in range(2):
        hidden = (z[:, :, 0] > 0) & arr("available")
        is_open = (~future[:, :, r]) & hidden
        for name, offset in [("ego", 4), ("motion", 6)]:
            predicted = (z[:, :, offset + r] == 0) & hidden
            common = (predicted & is_open).sum()
            rows.append(
                dict(
                    seconds=r + 1,
                    source=name,
                    hidden=hidden.sum(),
                    open=is_open.sum(),
                    predicted=predicted.sum(),
                    hits=common,
                    precision=common / predicted.sum(),
                    recall=common / is_open.sum(),
                    iou=common / (predicted | is_open).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "opening.csv", index=False, float_format="%.7f")


def train():
    d = get("frames")
    y = get("future", "y")["y"]
    use = arr("available")
    random = np.random.default_rng(3121).integers(6, size=y.shape) == 0
    z = arr("sight")
    scores = {}
    for model, channels in [("CBlock", 4), ("Block", 4), ("Ego", 6), ("Move", 8)]:
        keys = "C" if model == "CBlock" else "CDS"
        result = np.full(y.shape, -np.inf, "f")
        steady = result.copy()
        for k in range(5):
            tr = (d["fold"][:, None] != k) & use & (y | random)
            te = (d["fold"][:, None] == k) & use

            def input_matrix(idx):
                return np.column_stack(
                    [*(arr(key)[idx] for key in keys), z[:, :, :channels][idx]]
                )

            fit = estimate().fit(input_matrix(tr), y[tr])
            x = input_matrix(te)
            result[te] = fit.predict_proba(x)[:, 1]
            if model == "Move":
                x[:, -2:] = x[:, -4:-2]
                steady[te] = fit.predict_proba(x)[:, 1]
            print(model, k, flush=True)
        scores[model] = result
        if model == "Move":
            scores["Static"] = steady
    np.savez(W / "uncover.npz", **scores)


def evaluate():
    scores = get("uncover")
    g = sweep("future")
    scores.update(G=g["G"], C=g["C"], Simple=g["Simple"])
    e = Evaluation("oof")
    o, f, groups = select_cases(e)
    rays = arr("rays")
    base = get("future")
    r = rays[e.available[base["f"], base["tile"]]]
    groups.update(
        opens=groups["guard"] & (r[:, 1] > 0) & (r[:, 2] > 0),
        occluded=groups["guard"] & (r[:, 1] > 0),
        supported=groups["guard"] & (o["seen"] >= 2) & (o["seconds"] >= 1),
    )
    pairs = [
        ("CBlock", "C"),
        ("Block", "G"),
        ("Ego", "Block"),
        ("Move", "Ego"),
        ("Move", "Static"),
        ("Move", "G"),
        ("Move", "Simple"),
    ]
    results = []
    for k in (1, 5, 10, 20):
        take = choose(scores, k, e.available)
        hits = {name: p[f, o["tile"]] for name, p in take.items()}
        for group in ("all", "guard", "guard_small", "opens", "occluded", "supported"):
            mask = groups[group]
            ids, idx, inv = np.unique(
                o["id"][mask], return_index=True, return_inverse=True
            )
            sel = {
                name: np.bincount(inv[v[mask]], minlength=len(ids)) > 0
                for name, v in hits.items()
            }
            e.measure(f[mask][idx], sel, pairs, group, k, regions=k == 10)
            results.append(
                dict(
                    k=k, group=group, n=len(ids), **{a: b.sum() for a, b in sel.items()}
                )
            )
    e.save("uncover")
    df = pd.DataFrame(results)
    df.to_csv(OUT / "uncover_counts.csv", index=False)
    print(df.query("k==10").to_string(index=False))


if __name__ == "__main__":
    for task in sys.argv[1:]:
        {"compute": compute, "train": train, "evaluate": evaluate}[task]()
