"""Exploratory 2 x 3 training-goal/feature comparison with unchanged external queries."""

import numpy as np
import pandas as pd
from common import W, OUT, get, folds
from fit import estimate
from score import compare, choose


def train():
    d = get("ext_nu")
    g = get("tracks", "city", "logs")
    lookup = dict(zip(g["logs"], g["city"]))
    fold = folds(d["logs"], np.array([lookup[v] for v in d["logs"]]))
    x = np.load(W / "ext_nu_x.npy", mmap_mode="r")
    negative = np.random.default_rng(3121).integers(12, size=d["y"].shape) == 0
    y = d["all_y"]
    outputs = {name: {} for name in ["nu", "val", "train"]}
    for key, dim in [("any_xy", 4), ("any_dist", 5)]:
        for k in range(6):
            use = (fold != k)[:, None] & d["available"] & (y | negative)
            m = estimate().fit(x[:, :, :dim][use], y[use])
            for name in ["nu"] if k < 5 else ["val", "train"]:
                if name == "nu":
                    use = (fold == k)[:, None] & d["available"]
                    u = x
                else:
                    use = get("ext_" + name, "available")["available"]
                    u = np.load(W / ("ext_" + name + "_x.npy"), mmap_mode="r")
                if key not in outputs[name]:
                    outputs[name][key] = np.full(use.shape, -np.inf, "f")
                outputs[name][key][use] = m.predict_proba(u[:, :, :dim][use])[:, 1]
                print(name, key, k, flush=True)
    for name, data in outputs.items():
        np.savez(W / ("extra_" + name + ".npz"), **data)


def evaluate():
    rows = []
    logs = []
    for name in ["nu", "val", "train"]:
        data = get("ext_" + name)
        s = {**get("ext_scores_" + name), **get("extra_" + name)}
        picked = choose(s, 10, data["available"])
        v = data["events"]
        f, q, uid = v[:, :3].astype(int).T
        units, code = np.unique(
            data["logs" if name == "nu" else "scene"], return_inverse=True
        )
        city = np.zeros(len(units), int)
        if name == "nu":
            d = get("tracks", "city", "logs")
            cmap = dict(zip(d["logs"], d["city"]))
            city = np.array([int(cmap[k] == "boston-seaport") for k in units])
        for group, mask in [
            ("all", np.ones(len(f), bool)),
            ("within30", np.linalg.norm(v[:, 6:8], axis=1) <= 30),
        ]:
            ids, ix, inv = np.unique(uid[mask], return_index=True, return_inverse=True)
            bins = code[f[mask][ix]]

            def count(x):
                return np.bincount(bins[x], minlength=len(units))

            n = count(np.ones(len(ids), bool))
            z = {
                k: np.bincount(inv[r[f[mask], q[mask]]], minlength=len(ids)) > 0
                for k, r in picked.items()
            }
            for a, b in [
                ("any_dist", "any_xy"),
                ("any", "any_dist"),
                ("distance", "position"),
                ("neighbour", "distance"),
                ("position", "any_xy"),
                ("distance", "any_dist"),
                ("neighbour", "any"),
            ]:
                detail = dict(data=name, group=group, model=a, ref=b)
                args = [
                    n,
                    count(z[a]),
                    count(z[b]),
                    count(z[a] & ~z[b]),
                    count(z[b] & ~z[a]),
                ]
                rows.append(dict(**detail, **compare(city, *args)))
                for u, nums in enumerate(zip(*args)):
                    logs.append(
                        dict(
                            **detail,
                            unit=u,
                            city_group=city[u],
                            **dict(zip(["n", "left", "right", "gain", "loss"], nums)),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "factor.csv", index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(OUT / "factor_logs.csv", index=False)


if __name__ == "__main__":
    train()
    evaluate()
