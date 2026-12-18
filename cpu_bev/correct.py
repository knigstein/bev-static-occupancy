"""Lightweight scene prior from train and calibration models fitted on overlap only."""

from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .data import gt, proxy, roles, rows
from .run import compare, uncertainty
from .search import OUT
from .geometry import H, W


# Downsample to 12 x 18 without interpreting 255 as free.
def coarse(mask):
    return cv2.resize(mask.astype("f4"), (18, 12), interpolation=cv2.INTER_AREA)


def kernel_features(a, b):
    for x, y in zip(np.split(a, [512, 1536], axis=1), np.split(b, [512, 1536], axis=1)):
        mean = x.mean(0)
        for m in [x, y]:
            m -= mean
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
    return a / np.sqrt(3.0), b / np.sqrt(3.0)


def scene(query, alpha=1.0):
    feats = np.load(OUT / "features_train.npy")
    y = np.load(OUT / "train_grids.npy", mmap_mode="r")
    valid = np.array([coarse(g != 255) for g in y])
    occ = np.array([coarse(g == 1) for g in y])
    x, q = kernel_features(feats, query.copy())
    target = np.stack([valid, occ], 1).reshape(len(x), -1)
    mean = target.mean(0)
    kernel = x @ x.T
    cross = q @ x.T
    # One small multi-output kernel ridge system, no fine-tuning of image features.
    K = kernel + 0.5 * kernel**2
    K.flat[:: len(K) + 1] += alpha
    import scipy.linalg as la

    weights = la.solve(K, target - mean, assume_a="pos")
    pred = ((cross + 0.5 * cross**2) @ weights + mean).reshape(len(q), 2, 12, 18)
    return pred.astype("f4")


def context(ids):
    x = {}
    for name in ["select", "remaining"]:
        with np.load(OUT / f"visual_{name}.npz") as z:
            x.update(zip(z["ids"], z["q"]))
    priors = scene(np.stack([x[i] for i in ids]))
    return dict(zip(ids, priors))


def from_prior(p, prior):
    valid, occ = prior
    v = np.clip(valid, 0.01, 1.0)
    o = np.clip(occ, 0, v)
    exp = coarse(p) * v

    def pooled(x):
        return cv2.GaussianBlur(x, (0, 0), 1.3)

    delta = pooled(o - exp) / (pooled(v) + 0.10)
    avg = (o - exp).sum() / v.sum()

    def up(a):
        return cv2.resize(a, (W, H))

    return up(delta), float(avg), up(o / (0.05 + v)), up(v)


def features(p, prior, meta, date, mask, kind):
    # Select only the sampled pixels after computing neighborhoods over the full map.
    x, y = np.where(mask)

    def blur(s):
        return cv2.GaussianBlur(p, (0, 0), s)

    a, b, c = blur(1.2), blur(4.0), blur(12.0)
    gy, gx = np.gradient(a)
    cross = cv2.blur(p, (11, 1))
    along = cv2.blur(p, (1, 11))
    values = [
        p,
        a - p,
        b - a,
        c - b,
        gx,
        gy,
        np.abs(gx),
        np.abs(gy),
        cross - a,
        along - a,
    ]
    cols = [u[mask] for u in values] + [x, y, np.abs(y - 62.5)]
    if kind != "local":
        delta, avg, base, valid = from_prior(p, prior)
        cols += [
            delta[mask],
            base[mask],
            valid[mask],
            np.broadcast_to(p.mean(1)[:, None], p.shape)[mask],
            np.broadcast_to(p.mean(0)[None, :], p.shape)[mask],
        ]
        for f in [
            p[:, 38:88].mean(),
            p[:, 38:88].std(),
            avg,
            *meta[:3],
            float(date[:4]),
        ]:
            cols.append(np.full(len(x), f))
    return np.stack(cols, 1).astype("f4")


def evaluate(ids, p, truth, info, pred):
    return {
        **compare(p, pred, truth, ids, 0.365),
        "groups": uncertainty(info, p, pred, truth, ids, 0.365),
    }


def boost(fit, queries, p, truth, priors, info, meta, kind):
    def collect(i, mask):
        f = features(p[i], priors[i], meta[i], info[i]["ride_date"], mask, kind)
        if kind == "texture":
            from .texture import projected_features

            f = np.column_stack([f, projected_features(info[i], mask)])
        return f

    rng = np.random.default_rng(452530)
    X = []
    Y = []
    for i in fit:
        mask = (truth[i] != 255) & (rng.random((H, W)) < 0.2)
        if not mask.any():
            continue
        X.append(collect(i, mask))
        Y.append(truth[i][mask])
    model = HistGradientBoostingClassifier(
        max_iter=60,
        max_leaf_nodes=9,
        learning_rate=0.09,
        min_samples_leaf=500,
        l2_regularization=15,
        random_state=23,
        early_stopping=False,
    )
    model.fit(np.concatenate(X), np.concatenate(Y))
    out = {}
    for i in queries:
        mask = (p[i] >= 0.1) & (p[i] <= 0.7)
        out[i] = p[i].copy()
        if mask.any():
            f = collect(i, mask)
            out[i][mask] = model.predict_proba(f)[:, 1]
    return out


def experiment(folder):
    train, v = rows("train"), rows("val")
    parts = roles(train, v)
    ids = [i for i, r in enumerate(parts) if r == "select"]
    fit = [i for i, r in enumerate(parts) if r == "overlap"]
    p = proxy(folder, v, fit + ids)
    truth = {i: gt(v[i]) for i in fit + ids}
    meta = np.load(OUT / "val_meta.npy")
    priors = context(fit + ids)
    report = {}
    for name in ["global", "regional", "local", "context"]:
        if name in ["local", "context"]:
            alt = boost(fit, ids, p, truth, priors, v, meta, name)
            q = {i: 0.5 * p[i] + 0.5 * alt[i] for i in ids}
        else:
            q = {}
            for i in ids:
                delta, avg, _, _ = from_prior(p[i], priors[i])
                offset = avg if name == "global" else delta
                q[i] = np.clip(p[i] + 0.4 * offset, 0, 1)
        report[name] = evaluate(ids, p, truth, v, q)
        print(name, report[name]["delta"], report[name]["groups"], flush=True)
    (OUT / "correctors.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-dir", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        experiment(args.proxy_dir)
