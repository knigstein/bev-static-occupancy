"""Group-cross-fitted auxiliary labels for the local CPU corrector."""

import json
from collections import Counter
import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .followup import (
    inputs,
    BASE,
    SEEDS,
    OUT,
    compose,
    places,
    gt,
    measure,
    uncertainty,
)
from .priority import features, ray_features, polar, boundary, camera
from .error_regions import regions
from .refine import folds


def components(a, m):
    cols = []
    for b in (a >= 0.365, a < 0.365, a >= 0.65):
        n, labels, s, _ = cv2.connectedComponentsWithStats(
            b.astype("u1"), connectivity=8
        )
        idx = labels[m]
        w, h, size = s[idx, 2:].astype("f4").T
        mean = np.bincount(labels.ravel(), weights=a.ravel(), minlength=n) / np.maximum(
            s[:, 4], 1
        )
        for val in [
            np.log1p(size),
            size / np.maximum(w * h, 1),
            mean[idx],
            w / np.maximum(h, 1),
        ]:
            cols.append(np.where(idx, val, 0))
    return np.column_stack(cols).astype("f4")


def model(aux=False):
    return HistGradientBoostingClassifier(
        max_iter=35 if aux else 60,
        max_leaf_nodes=9,
        learning_rate=0.09,
        min_samples_leaf=500,
        l2_regularization=15,
        random_state=23,
        early_stopping=False,
    )


def batches(clf, X, extra=None, step=65536):
    result = np.empty(len(X), dtype="f8")
    for start in range(0, len(X), step):
        part = slice(start, start + step)
        data = X[part] if extra is None else np.column_stack([X[part], extra[part]])
        result[part] = clf.predict_proba(data)[:, 1]
    return result


def run():
    tr, v, fit, ids, d, raw, prior, _, t = inputs()
    p = {i: d[i] for i in ids}
    meta = np.load(OUT / "val_meta.npy")
    logs = [
        r
        for r in json.loads((OUT / "revisit_poses.json").read_text())
        if r["views"] >= 2 and r["far"] >= 6
    ]
    truth = {i: gt(v[i]) for i in fit + ids}

    def finish(h):
        return places(compose(p, h, t, tr, {}), tr, logs, "relax")[0]

    def original(s):
        return np.load(OUT / f"priority_{BASE}_{s}.npy")

    ref = finish(dict(zip(ids, np.mean([original(s) for s in SEEDS], axis=0))))
    report = {"ref": measure(ref, truth, ids, 0.385)}
    print(report)
    assert abs(report["ref"]["iou"] - 0.632100496) < 1e-8

    def collect(i, a, m):
        f = np.column_stack(
            [
                features(a, prior[i], meta[i], v[i]["ride_date"], m, "context"),
                *[b[m] for b in ray_features(a)],
                polar(a, m),
                boundary(a, m),
                camera(v[i], m, True),
            ]
        )
        return f, components(a, m)

    masks = {i: (p[i] >= 0.1) & (p[i] <= 0.7) for i in ids}
    test = [collect(i, p[i], masks[i]) for i in ids]
    U, C = [np.concatenate(z) for z in zip(*test)]
    del test
    results = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        xs = []
        cs = []
        ys = []
        groups = []
        for i in fit:
            a = raw[i]
            m = (truth[i] != 255) & (rng.random(a.shape) < 0.2)
            if not m.any():
                continue
            f, c = collect(i, a, m)
            xs.append(f)
            cs.append(c)
            r = regions(truth[i])
            ys.append(
                np.column_stack(
                    [
                        truth[i][m],
                        r["boundary"][m],
                        r["homogeneous"][m] & (truth[i][m] == 0),
                    ]
                )
            )
            groups.extend([i] * int(m.sum()))
        X, B, Y = map(np.concatenate, (xs, cs, ys))
        G = np.array(groups)
        keys = [(v[i]["rover"], v[i]["ride_date"]) for i in groups]
        count = Counter(keys)
        w = np.array([1 / count[k] for k in keys])
        w /= w.mean()
        A = np.zeros((len(X), 2), "f4")
        D = np.zeros((len(U), 2), "f4")
        for j in range(2):
            for train, held in folds(fit, v):
                k = np.isin(G, train)
                assert np.array_equal(~k, np.isin(G, held))
                clf = model(True).fit(X[k], Y[k, j + 1], sample_weight=w[k])
                A[~k, j] = clf.predict_proba(X[~k])[:, 1]
            D[:, j] = batches(model(True).fit(X, Y[:, j + 1], sample_weight=w), U)
        ctrl = finish(dict(zip(ids, original(seed))))
        for name, x, u in [
            ("boundary", A[:, :1], D[:, :1]),
            ("free", A[:, 1:], D[:, 1:]),
            ("components", B, C),
            ("joint", np.column_stack([B, A]), np.column_stack([C, D])),
        ]:
            clf = model().fit(np.column_stack([X, x]), Y[:, 0], sample_weight=w)
            pred = batches(clf, U, u)
            h = {i: p[i].copy() for i in ids}
            pos = 0
            for i, m in masks.items():
                n = m.sum()
                h[i][m] = pred[pos : pos + n]
                pos += n
            q = finish(h)
            gain = (
                measure(q, truth, ids, 0.385)["iou"]
                - measure(ctrl, truth, ids, 0.385)["iou"]
            )
            print(seed, name, gain, flush=True)
            report[f"{seed}_{name}"] = gain
            results.setdefault(name, []).append(pred.astype("f4"))
        (OUT / "specialists.json").write_text(json.dumps(report, indent=2))
        if seed == 7 and all(
            max(report[f"{s}_{k}"] for s in SEEDS[:2]) < 0 for k in results
        ):
            break
    for name, arr in results.items():
        pred = np.mean(arr, axis=0)
        h = {i: p[i].copy() for i in ids}
        pos = 0
        for i, m in masks.items():
            n = m.sum()
            h[i][m] = pred[pos : pos + n]
            pos += n
        q = finish(h)
        control = finish(
            dict(zip(ids, np.mean([original(s) for s in SEEDS[: len(arr)]], axis=0)))
        )
        report[name] = dict(
            seeds=len(arr),
            **measure(q, truth, ids, 0.385),
            gain=measure(q, truth, ids, 0.385)["iou"]
            - measure(control, truth, ids, 0.385)["iou"],
            **uncertainty(v, control, q, truth, ids, 0.385, 0.385),
        )
        print(name, report[name])
    (OUT / "specialists.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        run()
