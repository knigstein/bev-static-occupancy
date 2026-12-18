"""Paired select diagnostics with verified val probabilities."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .align import load_candidates, pick, propose
from .baseline_audit import verify_npz
from .correct import features, context
from .data import WEIGHTS, gt, roles, rows
from .error_regions import regions
from .local_run import correct, val_inputs
from .reconstruct import decode
from .refine import compose, registered, temporal
from .run import counts, measure, uncertainty
from .search import OUT


def model_diagnostics(arrays, blend, truth, ids):
    thresholds = {"v2": 0.325}
    collection = {name: (a, thresholds.get(name, 0.365)) for name, a in arrays.items()}
    collection["ensemble"] = blend, 0.365
    for excluded in arrays:
        if len(arrays) > 2:
            parts = [
                (a, w)
                for (name, a), w in zip(arrays.items(), WEIGHTS, strict=True)
                if name != excluded
            ]
            collection[f"without_{excluded}"] = (
                {
                    i: sum(w * a[i] for a, w in parts) / sum(w for _, w in parts)
                    for i in ids
                },
                0.365,
            )
    stats = {
        name: dict(threshold=t, **measure(a, truth, ids, t))
        for name, (a, t) in collection.items()
    }
    zones = {
        name: np.zeros(7, dtype="i8")
        for name in ["all", "near", "mid", "far", "boundary"]
    }
    for i in ids:
        a = truth[i]
        b = np.stack(
            [col[i] >= t for name, (col, t) in collection.items() if name in arrays]
        )
        occupied = b.all(0)
        possibly_occupied = b.any(0)
        predicates = [
            occupied & (a == 0),
            ~possibly_occupied & (a == 1),
            (occupied != possibly_occupied) & (a != 255),
        ]
        pred = blend[i]
        masks = {
            "all": np.ones_like(a, bool),
            "near": np.broadcast_to(np.arange(188)[:, None] < 38, a.shape),
            "mid": np.broadcast_to(
                ((np.arange(188) >= 38) & (np.arange(188) < 75))[:, None], a.shape
            ),
            "far": np.broadcast_to(np.arange(188)[:, None] >= 75, a.shape),
            "boundary": regions(a)["boundary"],
        }
        for name, m in masks.items():
            zones[name] += [
                np.count_nonzero(m & (a != 255)),
                *[np.count_nonzero(m & x) for x in predicates],
                *counts(pred[m], a[m], 0.365),
            ]
    return stats, {
        name: dict(
            zip(
                [
                    "known",
                    "common_fp",
                    "common_fn",
                    "disagree",
                    "ensemble_tp",
                    "ensemble_fp",
                    "ensemble_fn",
                ],
                a.tolist(),
                strict=True,
            )
        )
        for name, a in zones.items()
    }


def stack(fit, ids, full, truth, priors, info, meta, arrays):
    def collect(i, p, mask):
        x = features(p, priors[i], meta[i], info[i]["ride_date"], mask, "context")
        vals = np.stack([a[i][mask] for a in arrays.values()], axis=1)
        pairs = [
            vals[:, j] - vals[:, k] for j in range(vals.shape[1]) for k in range(j)
        ]
        return np.column_stack((x, vals, *pairs, np.ptp(vals, axis=1)))

    rng = np.random.default_rng(452530)
    X, Y = [], []
    for i in fit:
        mask = (truth[i] != 255) & (rng.random(truth[i].shape) < 0.2)
        if mask.any():
            X.append(collect(i, full[i], mask))
            Y.append(truth[i][mask])
    model = HistGradientBoostingClassifier(
        max_iter=60,
        max_leaf_nodes=9,
        learning_rate=0.09,
        min_samples_leaf=500,
        l2_regularization=15,
        random_state=23,
        early_stopping=False,
    ).fit(np.concatenate(X), np.concatenate(Y))
    result = {}
    for i in ids:
        p = full[i]
        result[i] = p.copy()
        mask = (p >= 0.1) & (p <= 0.7)
        if mask.any():
            result[i][mask] = model.predict_proba(collect(i, p, mask))[:, 1]
    return result


def load_blend(val, keys, e2_path, e2_key):
    v2, control = val_inputs(keys)
    with np.load(
        Path.home() / "Downloads/val_probabilities_v2_fb.npz", allow_pickle=False
    ) as z:
        fb = {i: p for i, p in zip(keys, z["probs"][keys].astype("f4"), strict=True)}
    arrays = {"v2": v2, "FB": fb}
    if e2_path:
        verify_npz(e2_path, e2_key, val, "val")
        with np.load(e2_path, allow_pickle=False) as z:
            e2 = z[e2_key].reshape(len(val), 188, 126)[keys].astype("f4")
        arrays["E2"] = dict(zip(keys, e2, strict=True))
    weights = WEIGHTS if e2_path else (0.65, 0.35)
    full = {
        i: sum(a[i] * w for a, w in zip(arrays.values(), weights, strict=True))
        for i in keys
    }
    if not e2_path:
        assert all(np.array_equal(control[i], full[i]) for i in keys)
    return arrays, weights, full, control


def run(e2_path, e2_key):
    tr, val = rows("train"), rows("val")
    split = roles(tr, val)
    fit = [i for i, role in enumerate(split) if role == "overlap"]
    ids = [i for i, role in enumerate(split) if role == "select"]
    keys = fit + ids
    arrays, weights, full, control = load_blend(val, keys, e2_path, e2_key)
    v2 = arrays["v2"]
    truth = {i: gt(val[i]) for i in keys}
    models, errors = model_diagnostics(arrays, full, truth, ids)
    decoded = decode(fit, ids, v2, control, {i: full[i] >= 0.365 for i in ids})
    assert all(np.array_equal(decoded[i] >= 0.365, full[i] >= 0.365) for i in ids)
    priors = context(keys)
    meta = np.load(OUT / "val_meta.npy")
    edges = registered(decoded, val, ids)
    refs = pick(propose(tr, val, decoded, load_candidates()))
    results = {}
    for name in ["reconstructed", "direct", "disagreement"]:
        p = decoded if name == "reconstructed" else {i: full[i] for i in ids}
        if name == "disagreement":
            h = stack(fit, ids, full, truth, priors, val, meta, arrays)
        else:
            train_maps = control if name == "reconstructed" else full
            h = correct(fit, ids, {**train_maps, **p}, truth, priors, val, meta)
        q = compose(p, h, temporal(p, edges, "broad"), tr, refs)
        if name == "reconstructed":
            ref = q
        results[name] = dict(
            **measure(q, truth, ids, 0.385),
            **uncertainty(val, ref, q, truth, ids, 0.385, 0.385),
        )
        print(name, results[name], flush=True)
    out = "baseline_ablation_452530.json" if e2_path else "baseline_ablation_proxy.json"
    (OUT / out).write_text(
        json.dumps(
            dict(
                weights=weights,
                e2_source=str(e2_path) if e2_path else None,
                stage="select",
                models=models,
                errors=errors,
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2-val", type=Path)
    parser.add_argument("--e2-key", default="prob")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=2):
        run(args.e2_val, args.e2_key)
