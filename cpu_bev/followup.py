"""Select-only comparisons against the previous four-seed winner."""

import json
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from .priority import run, inputs, OUT, gt, measure, uncertainty, places, pick, compose
from .geometry import DX, DY

BASE = "polar_edge_camfar"
SEEDS = [452530, 7, 97, 2026]
MODES = [BASE + "_" + x for x in ["photo", "origin", "photo_origin"]]


def radial(a):
    x, y = np.indices(a.shape, dtype="f4")
    x = (x + 0.5) * DX
    y = (y + 0.5) * DY - 50
    r = np.hypot(x, y)
    gx, gy = np.gradient(a, DX, DY)
    slope = (gx * x + gy * y) / r
    return slope, np.digitize(r, [30, 60, 100])


def depth(fit, d, truth):
    num = np.zeros(4)
    den = np.zeros(4)
    for i in fit:
        a = d[i]
        m = (truth[i] != 255) & (a > 0.1) & (a < 0.7)
        g, b = radial(a)
        num += np.bincount(b[m], weights=(truth[i][m] - a[m]) * g[m], minlength=4)
        den += np.bincount(b[m], weights=g[m] ** 2, minlength=4)
    return np.clip(num / (den + 10), -0.6, 0.6)


def displacement(a):
    g, b = radial(a)
    x, y = np.indices(a.shape, dtype="f4")
    angle = np.arctan2(abs(y - 62.5) * DY, (x + 0.5) * DX)
    blur = cv2.blur(a, (9, 9))
    fields = [
        *(g * (b == k) for k in range(4)),
        g * (angle - 0.5),
        g * (a - 0.4),
        g * (blur - 0.4),
        g * abs(g),
        abs(g),
    ]
    return np.stack(fields, -1)


def fit_local(fit, d, truth):
    # Remove probability-bin means to keep calibration separate from displacement.
    gram = np.eye(9) * 25
    rhs = np.zeros(9)
    for i in fit:
        a = d[i]
        m = (truth[i] != 255) & (a > 0.1) & (a < 0.7)
        z = displacement(a)[m].astype(float)
        residual = truth[i][m] - a[m]
        bins = (a[m] * 20).astype(int)
        for k in np.unique(bins):
            sel = bins == k
            z[sel] -= z[sel].mean(0)
            residual[sel] -= residual[sel].mean()
        gram += z.T @ z
        rhs += z.T @ residual
    return np.linalg.solve(gram, rhs).astype("f4")


def check(modes):
    tr, v, fit, ids, d, _, _, h, t = inputs()
    p = {i: d[i] for i in ids}
    truth = {i: gt(v[i]) for i in fit + ids}
    shifts = depth(fit, d, {i: truth[i] for i in fit})
    coef = fit_local(fit, d, {i: truth[i] for i in fit})
    logs, _ = json.loads((OUT / "research_cache.json").read_text())
    start = compose(p, h, t, tr, pick(logs))
    result = {"depth_m": shifts.tolist(), "control": measure(start, truth, ids, 0.385)}

    def load(mode):
        return np.mean(
            [np.load(OUT / f"priority_{mode}_{s}.npy") for s in SEEDS], axis=0
        )

    def predict(a, shift=False):
        q = compose(p, dict(zip(ids, a)), t, tr, {})
        if shift:
            for i in ids:
                g, b = radial(p[i])
                offset = g * shifts[b]
                if shift == "local":
                    offset = np.clip(displacement(p[i]) @ coef, -0.1, 0.1)
                q[i] = np.clip(q[i] + offset, 0, 1)
        return places(q, tr, logs, "relax")[0]

    base = load(BASE)
    ref = predict(base)

    def score(name, q):
        r = measure(q, truth, ids, 0.385)
        r.update(
            delta=r["iou"] - result["control"]["iou"],
            vs_previous=r["iou"] - measure(ref, truth, ids, 0.385)["iou"],
            **uncertainty(v, ref, q, truth, ids, 0.385, 0.385),
        )
        result[name] = r
        print(name, r["iou"], r["delta"], flush=True)

    score(BASE, ref)
    score("depth", predict(base, True))
    score("local_depth", predict(base, "local"))
    blend = (base + load("polar") + load("camfar")) / 3
    score("blend", predict(blend))
    total = base.copy()
    for mode in modes:
        a = load(mode)
        total += a
        score(mode, predict(a))
    if modes:
        score("all_views", predict(total / (1 + len(modes))))
    (OUT / "followup.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        for seed in SEEDS:
            for mode in MODES:
                if not (OUT / f"priority_{mode}_{seed}.npy").exists():
                    run([mode], [seed])
        check(MODES)
