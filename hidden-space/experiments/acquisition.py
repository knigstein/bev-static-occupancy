"""Select a second look at the same budget after location, map and measurement controls."""

import sys
from time import monotonic
import numpy as np
import pandas as pd
from common import W, OUT, get, CENTRES
from fit import estimate, arr
from score import choose, compare


def observed_inputs(d, z):
    g = get("tracks", "pose", "origin", "time", "scene")
    k = d["j"]
    past = k - 2
    assert (g["scene"][k] == g["scene"][past]).all()
    m = np.linalg.inv(g["pose"][k]) @ g["pose"][past]
    src = g["origin"][k]
    old = np.einsum("nij,nj->ni", m[:, :3, :3], g["origin"][past]) + m[:, :3, 3]
    dt = (g["time"][k] - g["time"][past]) * 1e-6
    speed = (src - old) / dt[:, None]
    next_src = src + speed * z["tau"][:, None]
    q = CENTRES[None] - next_src[:, None, :2]
    frame = np.column_stack([z["tau"], speed[:, :2]])
    extra = np.broadcast_to(frame[:, None, :], q.shape[:2] + (frame.shape[1],))
    base = np.concatenate(
        [arr("C"), q, np.linalg.norm(q, axis=2)[:, :, None], extra], axis=2
    )
    return [base, arr("D"), arr("S"), arr("H")]


def inputs(d, z):
    stationary = arr("sight")[:, :, :4]
    flags = z["take"].transpose(0, 2, 1)
    return [
        *observed_inputs(d, z),
        stationary,
        flags[:, :, :1],
        flags[:, :, 1:2],
        flags[:, :, 2:],
    ]


def train(kind, static_only=False):
    d = get("frames")
    z = get("ground")
    eligible = z["pool"] & (z["tau"][:, None] <= 1.5)
    assert eligible.sum() == 290704
    features = inputs(d, z)
    y = dict(low1=z["low"] > 0, high1=z["high"] > 0, first=get("future", "y")["y"])
    fold = d["fold"] if kind == "fold" else (d["city"] == "boston-seaport").astype(int)
    model_cols = dict(location=1, history=6, speed=7, accel=8)
    if static_only:
        y = {"fixed": get("static", "target")["target"]}
        del model_cols["accel"]
    empty = np.full(eligible.shape, -np.inf, "f")
    t = monotonic()
    for label, target in y.items():
        out = {key: empty.copy() for key in [*model_cols, "frozen"]}
        for k in np.unique(fold):
            a = (fold != k)[:, None] & eligible
            b = (fold == k)[:, None] & eligible
            assert set(d["logs"][fold == k]).isdisjoint(d["logs"][fold != k])
            for name, col in model_cols.items():
                train_x = np.concatenate([u[a] for u in features[:col]], axis=1).astype(
                    "f"
                )
                test_x = np.concatenate([u[b] for u in features[:col]], axis=1).astype(
                    "f"
                )
                model = estimate().fit(train_x, target[a])
                out[name][b] = model.predict_proba(test_x)[:, 1]
                if name == "speed":
                    test_x[:, -1] = test_x[:, -2]
                    out["frozen"][b] = model.predict_proba(test_x)[:, 1]
                print(kind, label, k, name, round(monotonic() - t, 2), flush=True)
        np.savez(W / f"acq_{kind}_{label}.npz", **out)


def evaluate(kind):
    d = get("frames")
    z = get("ground")
    eligible = z["pool"] & (z["tau"][:, None] <= 1.5)
    targets = dict(
        low1=z["low"] > 0,
        low3=z["low"] >= 3,
        high1=z["high"] > 0,
        first=get("future", "y")["y"],
    )
    units, idx, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][idx] == "boston-seaport", "boston", "singapore")

    def count(x):
        return np.bincount(code, weights=x.sum(1), minlength=len(units)).astype(int)

    pairs = [
        ("location", "closest"),
        ("history", "location"),
        ("speed", "history"),
        ("speed", "frozen"),
        ("accel", "speed"),
        ("speed", "closest"),
    ]
    rows = []
    logs = []
    for goal in ("low1", "high1", "first"):
        scores = get(f"acq_{kind}_{goal}")
        scores["closest"] = -arr("C")[:, :, 3]
        for group, pool, k in [
            ("short", eligible, 10),
            ("unseen", eligible & z["unseen"], 10),
            ("short", eligible, 1),
        ]:
            take = choose(scores, k, pool)
            for endpoint, y in targets.items():
                if goal != endpoint and goal != "low1":
                    continue
                for a, b in pairs:
                    x, r = take[a], take[b]
                    assert (x.sum(1) == r.sum(1)).all()
                    meta = dict(
                        split=kind,
                        goal=goal,
                        group=group,
                        k=k,
                        endpoint=endpoint,
                        model=a,
                        ref=b,
                    )
                    args = [
                        count(x),
                        count(x & y),
                        count(r & y),
                        count(x & ~r & y),
                        count(r & ~x & y),
                    ]
                    rows.append(
                        dict(
                            **meta,
                            frames=pool.any(1).sum(),
                            positives=(pool & y).sum(),
                            eligible=pool.sum(),
                            changed=(x & ~r).sum(),
                            **compare(city, *args),
                        )
                    )
                    for u, nums in enumerate(zip(*args)):
                        logs.append(
                            dict(
                                **meta,
                                unit=u,
                                city=city[u],
                                **dict(
                                    zip(["n", "left", "right", "gain", "loss"], nums)
                                ),
                            )
                        )
    pd.DataFrame(rows).to_csv(
        OUT / f"acquisition_{kind}.csv", index=False, float_format="%.7f"
    )
    pd.DataFrame(logs).to_csv(OUT / f"acquisition_{kind}_logs.csv", index=False)


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        train(kind)
        evaluate(kind)
