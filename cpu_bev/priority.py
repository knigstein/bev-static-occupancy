"""CPU follow-up with paired comparisons against rays_relax."""

import json
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .research import inputs, ray_features, places
from .geometry import DX, DY, Pose, warp
from .data import ROOT, gt
from .places import MIDDLE, SIDES
from .search import OUT
from .align import propose, pick
from .correct import features
from .refine import compose
from .run import measure, uncertainty


def train_refs():
    tr, v, fit, _, d, *_ = inputs()
    matches = json.loads((OUT / "candidates_remaining.json").read_text())
    logs = propose(tr, v, d, {i: matches[str(i)] for i in fit})
    (OUT / "trust_fit.json").write_text(json.dumps(logs, default=lambda x: x.item()))
    print(len(logs))


def polar(a, m):
    ang = np.linspace(-np.pi / 2, np.pi / 2, 513, dtype="f4")[:, None]
    rad = np.arange(202, dtype="f4")[None, :]
    q = cv2.remap(
        a, 62.5 + np.sin(ang) * rad, np.cos(ang) * rad - 0.5, cv2.INTER_LINEAR
    )
    x, y = np.where(m)
    theta = np.rint(256 + np.arctan2(y - 62.5, x + 0.5) * 512 / np.pi).astype(int)
    r = np.hypot(x + 0.5, y - 62.5)
    out = []
    for threshold in [0.25, 0.5, 0.75]:
        b = q > threshold
        first = np.argmax(
            np.column_stack([b[:, :-1] & b[:, 1:], np.ones(len(q), bool)]), axis=1
        )
        out.extend(
            [
                r - first[theta],
                np.ptp(first[(theta[:, None] + np.arange(-3, 4)).clip(0, 512)], axis=1),
            ]
        )
    return np.column_stack(out + [out[0] - out[4]]).astype("f4")


def boundary(a, m):
    b = (a > 0.365).astype("u1")
    dist = cv2.distanceTransform(b, 2, 3) - cv2.distanceTransform(1 - b, 2, 3)
    g = cv2.GaussianBlur(a, (5, 5), 1.0)
    dx, dy = np.gradient(g)
    norm = np.hypot(dx, dy)
    x, y = np.indices(a.shape, dtype="f4")
    vals = [dist, norm, cv2.Laplacian(g, cv2.CV_32F)]
    for f in [-3, -1, 1, 3]:
        vals.append(
            cv2.remap(
                a,
                y + f * dy / (norm + 0.001),
                x + f * dx / (norm + 0.001),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    return np.column_stack([z[m] for z in vals])


def camera(row, m, far=False):
    x, y = np.where(m)
    points = np.array(
        [(x + 0.5) * DX, (y + 0.5) * DY - 50, np.zeros(len(x)), np.ones(len(x))]
    )
    quality = []
    heights = []
    margins = []
    for cam in [MIDDLE, "/camera/inner/frontal/far", *SIDES]:
        with Image.open(ROOT / row[cam]) as im:
            w, h = im.size
        K = np.load(ROOT / row[cam + "/intrinsic_params"])
        T = np.load(ROOT / row[cam + "/car_to_cam"])
        M = K @ T
        a = M @ points
        b = a + 1.5 * M[:, 2:3]
        uv = np.stack([a, b])
        u, v = (uv[:, :2] / np.maximum(uv[:, 2:], 0.01)).transpose(1, 0, 2)
        margin = np.minimum.reduce([u / w, 1 - u / w, v / h, 1 - v / h]).min(0)
        height = np.hypot(u[0] - u[1], v[0] - v[1])
        valid = (margin > 0) & (uv[:, 2].min(0) > 1)
        quality.append(np.where(valid, height * np.clip(margin * 10, 0, 1), 0))
        heights.append(height)
        margins.append(margin)
    q = np.stack(quality)
    best = q.argmax(0)
    if far:
        best[q[1] > 0] = 1
    j = np.arange(len(x))
    n = (q > 0).sum(0)
    top = np.sort(q, axis=0)
    return np.column_stack(
        [
            np.where(n, best, -1),
            n,
            q[best, j],
            top[-1] - top[-2],
            np.where(n, np.stack(heights)[best, j], 0),
            np.where(n, np.stack(margins)[best, j], 0),
        ]
    ).astype("f4")


def run(modes, seeds):
    tr, v, fit, ids, d, raw, prior, h, t = inputs()
    logs, _ = json.loads((OUT / "research_cache.json").read_text())
    p = {i: d[i] for i in ids}
    source = {**raw, **p}
    meta = np.load(OUT / "val_meta.npy")
    truth = {i: gt(v[i]) for i in fit + ids}
    start = compose(p, h, t, tr, pick(logs))
    for seed in seeds:
        for mode in modes:

            def collect(i, m):
                a = source[i]
                f = [
                    features(a, prior[i], meta[i], v[i]["ride_date"], m, "context")
                ] + [b[m] for b in ray_features(a)]
                if "polar" in mode:
                    f.append(polar(a, m))
                if "edge" in mode:
                    f.append(boundary(a, m))
                if "cam" in mode:
                    f.append(camera(v[i], m, "far" in mode))
                if "photo" in mode or "origin" in mode:
                    from .views import cached

                    f.append(cached(i, m, mode))
                return np.column_stack(f)

            rng = np.random.default_rng(seed)
            X = []
            Y = []
            G = []
            for i in fit:
                m = (truth[i] != 255) & (rng.random(d[i].shape) < 0.2)
                if m.any():
                    X.append(collect(i, m))
                    Y.append(truth[i][m])
                    G.extend([(v[i]["rover"], v[i]["ride_date"])] * len(Y[-1]))
            counts = Counter(G)
            w = np.array([1 / counts[g] for g in G])
            clf = HistGradientBoostingClassifier(
                max_iter=60,
                max_leaf_nodes=9,
                learning_rate=0.09,
                min_samples_leaf=500,
                l2_regularization=15,
                random_state=23,
                early_stopping=False,
            )
            clf.fit(np.concatenate(X), np.concatenate(Y), sample_weight=w / w.mean())
            out = {}
            for i in ids:
                m = (p[i] >= 0.1) & (p[i] <= 0.7)
                out[i] = p[i].copy()
                if m.any():
                    out[i][m] = clf.predict_proba(collect(i, m))[:, 1]
            np.save(
                OUT / f"priority_{mode}_{seed}.npy",
                np.stack(list(out.values())).astype("f4"),
            )
            q = places(compose(p, out, t, tr, {}), tr, logs, "relax")[0]
            print(
                seed,
                mode,
                measure(q, truth, ids, 0.385)["iou"]
                - measure(start, truth, ids, 0.385)["iou"],
                flush=True,
            )


def trust(tr, d, truth, fitlogs, logs):
    from sklearn.linear_model import Ridge

    def pairs(records):
        for i, r in pick(records).items():
            a = gt(tr[r["j"]])
            pose = Pose(r["x"], r["y"], r["yaw"])
            valid = warp((a != 255).astype("f4"), pose)
            b = warp((a == 1).astype("f4"), pose) / np.maximum(valid, 1e-6)
            p = d[i]
            m = (valid > 0.99) & (p > 0.1) & (p < 0.7)
            if not m.any():
                continue
            z = b - p
            local = cv2.blur(abs(z) * valid, (11, 11)) / (
                cv2.blur(valid, (11, 11)) + 0.01
            )
            u = np.where(m)[0] / 188
            f = np.column_stack(
                [
                    np.ones(len(u)),
                    u,
                    abs(b[m] - 0.5),
                    local[m],
                    *[
                        np.full(len(u), k)
                        for k in [
                            r["photo"],
                            r["corr"],
                            min(1, r["support"] / 100),
                            abs(r["yaw"]) / 13,
                        ]
                    ],
                ]
            )
            yield i, m, z[m], f

    X = []
    Y = []
    for i, m, z, f in pairs(fitlogs):
        known = truth[i][m] != 255
        X.append((z[:, None] * f)[known])
        Y.append((truth[i][m] - d[i][m])[known])
    reg = Ridge(alpha=50, fit_intercept=False).fit(np.concatenate(X), np.concatenate(Y))

    def adjust(base):
        q = places(base, tr, logs, "relax")[0]
        for i, m, z, f in pairs(logs):
            q[i][m] = base[i][m] + np.clip(f @ reg.coef_, 0, 0.5) * (
                z + d[i][m] - base[i][m]
            )
        return q

    return adjust


def evaluate(modes, seeds):
    tr, v, fit, ids, d, _, _, h, t = inputs()
    logs, _ = json.loads((OUT / "research_cache.json").read_text())
    truth = {i: gt(v[i]) for i in fit + ids}
    p = {i: d[i] for i in ids}
    start = compose(p, h, t, tr, pick(logs))
    adjust = trust(
        tr,
        d,
        {i: truth[i] for i in fit},
        json.loads((OUT / "trust_fit.json").read_text()),
        logs,
    )
    report = {}

    def score(name, q, ref):
        r = measure(q, truth, ids, 0.385)
        r.update(
            delta=r["iou"] - measure(start, truth, ids, 0.385)["iou"],
            paired_delta=r["iou"] - measure(ref, truth, ids, 0.385)["iou"],
            **uncertainty(v, ref, q, truth, ids, 0.385, 0.385),
        )
        print(name, round(r["delta"], 6), round(r["paired_delta"], 6))
        report[name] = r

    for mode in ["ray", *modes]:
        a = np.mean([np.load(OUT / f"priority_{mode}_{s}.npy") for s in seeds], axis=0)
        base = compose(p, dict(zip(ids, a)), t, tr, {})
        q = places(base, tr, logs, "relax")[0]
        if mode == "ray":
            ref = q
        score(mode, q, ref)
        score(mode + "_trust", adjust(base), ref)
    (OUT / "priority.json").write_text(
        json.dumps(dict(seeds=seeds, results=report), indent=2)
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        if not (OUT / "trust_fit.json").exists():
            train_refs()
        modes = ["polar", "edge", "cam", "camfar", "polar_edge_camfar"]
        seeds = [452530, 7, 97, 2026]
        for s in seeds:
            for mode in ["ray", *modes]:
                if not (OUT / f"priority_{mode}_{s}.npy").exists():
                    run([mode], [s])
        evaluate(modes, seeds)
