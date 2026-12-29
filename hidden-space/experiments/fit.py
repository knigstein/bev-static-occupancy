"""Frozen ranking families and one counterfactual on M. Scores are not calibrated risks."""

import sys
from time import monotonic
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
from common import W, get, T

FAMILIES = dict(
    C="C", Road="CD", Scan="CS", G="CDS", H="CDSH", P="CDSHP", V="CDSHPV", M="CDSHPVM"
)


def arr(key):
    return np.load(W / (key + ".npy"), mmap_mode="r")


def design(keys, mask):
    return np.column_stack([arr(k)[mask] for k in keys])


def split(mode):
    fold = get("frames", "fold")["fold"]
    if mode == "oof":
        return np.zeros_like(fold, dtype=bool), np.ones_like(fold, dtype=bool)
    if mode == "dev":
        return fold > 1, fold == 1
    if mode == "held":
        return fold != 0, fold == 0
    if mode.startswith("fold"):
        i = int(mode[4:])
        return fold != i, fold == i
    if mode.startswith("cross"):
        dst = mode[5:]
        boston = get("frames", "city")["city"] == "boston-seaport"
        test = boston if dst == "boston" else ~boston
        return ~test, test
    raise ValueError(mode)


def estimate(seed=3121):
    return HistGradientBoostingClassifier(
        max_iter=95,
        learning_rate=0.085,
        max_leaf_nodes=15,
        l2_regularization=2.0,
        min_samples_leaf=40,
        early_stopping=False,
        random_state=seed,
    )


def run(mode, variants=None, tag="", fraction=6, seed=3121, outcome="labels"):
    start = monotonic()
    train, test = split(mode)
    frame = get("frames", "logs")
    assert not set(frame["logs"][train]) & set(frame["logs"][test])
    y = get(outcome, "y")["y"]
    pool = arr("available")
    choose = np.random.default_rng(seed).integers(fraction, size=y.shape) == 0
    use = train[:, None] & pool & (y | choose)
    target = test[:, None] & pool
    prefix = tag + mode
    print(prefix, int(use.sum()), int(y[use].sum()), int(target.sum()), flush=True)
    scores = {}
    for key in variants or FAMILIES:
        keys = FAMILIES[key]
        x = design(keys, use)
        model = estimate(seed).fit(x, y[use])
        del x
        joblib.dump(model, W / (prefix + "_" + key + ".joblib"))
        sample = design(keys, target)
        pred = np.full((test.sum(), T), -np.inf, "f")
        p = pool[test]
        pred[p] = model.predict_proba(sample)[:, 1]
        scores[key] = pred
        if key == "M":
            sample[:, -6:] = 0
            alt = pred.copy()
            alt[p] = model.predict_proba(sample)[:, 1]
            scores["Mcv"] = alt
        del sample
        print(key, round(monotonic() - start, 2), flush=True)
    np.savez(W / (prefix + "_scores.npz"), **scores)


if __name__ == "__main__":
    for case in sys.argv[1:]:
        run(case)
