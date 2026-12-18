"""Paired select-only ablations for the local hard-mask pipeline."""

import json
from collections import Counter
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from .local_run import val_inputs, correct
from .data import rows, roles, gt
from .correct import features, context
from .reconstruct import decode
from .align import pick, propose, load_candidates
from .refine import registered, temporal, compose
from .run import measure, uncertainty
from .search import OUT


def prepare():
    tr, v = rows("train"), rows("val")
    r = roles(tr, v)
    fit, ids = ([i for i, k in enumerate(r) if k == s] for s in ["overlap", "select"])
    keys = fit + ids
    v2, raw = val_inputs(keys)
    decoded = decode(fit, keys, v2, raw, {i: raw[i] >= 0.365 for i in keys})
    p = {i: decoded[i] for i in ids}
    priors = context(keys)
    meta = np.load(OUT / "val_meta.npy")
    truth = {i: gt(v[i]) for i in keys}
    h = correct(fit, ids, {**raw, **p}, truth, priors, v, meta)
    t = temporal(p, registered(p, v, ids), "broad")
    refs = pick(propose(tr, v, p, load_candidates()))
    np.savez(
        OUT / "stack_select.npz",
        keys=keys,
        n=len(fit),
        refs=json.dumps(refs, default=lambda x: x.item()),
        **{
            name: np.stack(list(d[i] for i in order))
            for name, d, order in [
                ("v2", v2, keys),
                ("raw", raw, keys),
                ("decoded", decoded, keys),
                ("priors", priors, keys),
                ("h", h, ids),
                ("t", t, ids),
            ]
        },
    )
    print("cached", len(refs), measure(compose(p, h, t, tr, refs), truth, ids, 0.385))


def experiment():
    tr, v = rows("train"), rows("val")
    with np.load(OUT / "stack_select.npz") as z:
        keys = z["keys"].tolist()
        fit, ids = keys[: int(z["n"])], keys[int(z["n"]) :]
        split = roles(tr, v)
        if fit != [i for i, k in enumerate(split) if k == "overlap"] or ids != [
            i for i, k in enumerate(split) if k == "select"
        ]:
            raise ValueError("cached split mismatch")
        refs = {int(k): a for k, a in json.loads(str(z["refs"])).items()}
        v2, raw, d, priors = (
            dict(zip(keys, z[k])) for k in ("v2", "raw", "decoded", "priors")
        )
        h, t = (dict(zip(ids, z[k])) for k in ("h", "t"))
    meta = np.load(OUT / "val_meta.npy")
    truth = {i: gt(v[i]) for i in keys}
    p = {i: d[i] for i in ids}
    baseline = compose(p, h, t, tr, refs)
    threshold = 0.385
    start = measure(baseline, truth, ids, threshold)
    print("baseline", start)
    if abs(start["iou"] - 0.629666) > 1e-6:
        raise ValueError("local baseline mismatch")
    report = dict(threshold=threshold, baseline=start)

    def score(name, a, weight=0.5):
        q = compose(p, a, t, tr, refs, weight)
        result = measure(q, truth, ids, threshold)
        result["delta"] = result["iou"] - start["iou"]
        result.update(uncertainty(v, baseline, q, truth, ids, threshold, threshold))
        print(name, result)
        report[name] = result
        (OUT / "stack.json").write_text(json.dumps(report, indent=2))

    for w in [0, 0.25, 0.75, 1]:
        score(f"weight_{w}", h, w)

    def group(i):
        return v[i]["rover"], v[i]["ride_date"]

    def train(mode, seed):
        def collect(i, m):
            a = (
                d[i]
                if i in p or mode in ("decoded", "disagreement", "boundary")
                else raw[i]
            )
            f = features(a, priors[i], meta[i], v[i]["ride_date"], m, "context")
            if mode == "disagreement":
                diff = v2[i] - a
                hard = (a >= 0.365).astype("f4")
                extra = [v2[i], diff, abs(diff), hard]
                for size in [3, 11, 31]:
                    extra.extend(
                        cv2.blur(b, (size, size)) for b in (diff, abs(diff), hard)
                    )
                f = np.column_stack([f] + [b[m] for b in extra])
            return f

        rng = np.random.default_rng(seed)
        X, Y, G = [], [], []
        for i in fit:
            m = (truth[i] != 255) & (rng.random(d[i].shape) < 0.2)
            if mode == "boundary":
                m &= (d[i] >= 0.1) & (d[i] <= 0.7)
            if m.any():
                X.append(collect(i, m))
                Y.append(truth[i][m])
                G.extend([group(i)] * len(Y[-1]))
        weights = None
        if mode == "balanced":
            freq = Counter(G)
            weights = np.array([1 / freq[g] for g in G])
            weights /= weights.mean()
        reg = mode == "regularized"
        clf = HistGradientBoostingClassifier(
            max_iter=60,
            max_leaf_nodes=5 if reg else 9,
            learning_rate=0.09,
            min_samples_leaf=500,
            l2_regularization=80 if reg else 15,
            random_state=23,
            early_stopping=False,
        )
        clf.fit(np.concatenate(X), np.concatenate(Y), sample_weight=weights)
        out = {}
        for i in ids:
            m = (p[i] >= 0.1) & (p[i] <= 0.7)
            out[i] = p[i].copy()
            if m.any():
                out[i][m] = clf.predict_proba(collect(i, m))[:, 1]
        return out

    for mode in ["balanced", "regularized", "decoded", "disagreement", "boundary"]:
        score(mode, train(mode, 452530))
    for seed in [7, 97, 2026]:
        ctrl = train("standard", seed)
        alt = train("balanced", seed)
        score(f"standard_{seed}", ctrl)
        score(f"balanced_{seed}", alt)
        a, b = [compose(p, m, t, tr, refs) for m in (ctrl, alt)]
        report[f"paired_{seed}"] = dict(
            delta=measure(b, truth, ids, threshold)["iou"]
            - measure(a, truth, ids, threshold)["iou"],
            **uncertainty(v, a, b, truth, ids, threshold, threshold),
        )
    (OUT / "stack.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        if not parser.parse_args().reuse:
            prepare()
        experiment()
