"""Select-only experiments with the cached local pipeline."""

import json
from collections import defaultdict
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from .data import rows, roles, gt
from .align import load_candidates, propose, pick, amend
from .geometry import Pose, warp
from .refine import registered, temporal, compose
from .search import OUT
from .run import measure, uncertainty
from .correct import features


def inputs():
    tr, v = rows("train"), rows("val")
    r = roles(tr, v)
    fit, ids = ([i for i, k in enumerate(r) if k == s] for s in ["overlap", "select"])
    with np.load(OUT / "stack_select.npz") as z:
        assert z["keys"].tolist() == fit + ids
        d, raw, prior = (
            dict(zip(fit + ids, z[k])) for k in ("decoded", "raw", "priors")
        )
        h, t = (dict(zip(ids, z[k])) for k in ("h", "t"))
    return tr, v, fit, ids, d, raw, prior, h, t


def cache():
    tr, v, fit, ids, d, *_ = inputs()
    candidates = load_candidates()
    logs = propose(tr, v, d, candidates)
    print(len(logs), len(pick(logs)))
    edges = [registered(d, v, ii) for ii in [fit, ids]]
    print([len(a) for a in edges])
    (OUT / "research_cache.json").write_text(
        json.dumps([logs, edges], default=lambda x: x.item())
    )


def places(base, tr, logs, mode):
    groups = defaultdict(list)
    best = pick(logs)
    for r in logs:
        i = r["i"]
        if mode == "relax" and i not in best:
            if r["photo"] < 0.14 or r["corr"] < 0.39 or abs(r["yaw"]) >= 13:
                continue
        elif not pick([r]):
            continue
        if mode in ["adaptive", "partial"] and r != best[i]:
            continue
        pose = Pose(r["x"], r["y"], r["yaw"])
        a = gt(tr[r["j"]])
        m = warp((a != 255).astype("f4"), pose)
        b = warp((a == 1).astype("f4"), pose)
        val = b / np.maximum(m, 1e-5)
        conf = np.clip((r["photo"] + r["corr"] - 0.65) * 2, 0.15, 1.0)
        w = m * (m > (0.45 if mode == "partial" else 0.99)) * conf
        groups[i].append((w, val))
    q = base.copy()
    for i, items in groups.items():
        total = sum(w for w, b in items)
        avg = sum(w * b for w, b in items) / np.maximum(total, 1e-5)
        alpha = 0.28 * (total > 0)
        if mode == "adaptive":
            alpha = 0.12 * (total > 0) + 0.28 * total
        if mode == "consensus":
            alpha = np.minimum(
                0.48, 0.28 * (total > 0) + 0.1 * np.maximum(total - 1, 0)
            ) * abs(2 * avg - 1)
        if mode == "relax" and i not in best:
            alpha *= 0.5
        q[i] = base[i] + alpha * (avg - base[i])
    return q, len(groups)


def run():
    tr, v, fit, ids, d, raw, prior, h, t = inputs()
    logs, (train_edges, edges) = json.loads((OUT / "research_cache.json").read_text())
    truth = {i: gt(v[i]) for i in fit + ids}
    p = {i: d[i] for i in ids}
    refs = pick(logs)
    baseline = compose(p, h, t, tr, refs)
    start = measure(baseline, truth, ids, 0.385)
    assert abs(start["iou"] - 0.629665884) < 1e-8
    report = {
        "baseline": start,
        "candidate_frames": len(set(r["i"] for r in logs)),
        "accepted": len(refs),
    }

    def score(name, q, **extra):
        a = measure(q, truth, ids, 0.385)
        a.update(
            extra,
            delta=a["iou"] - start["iou"],
            **uncertainty(v, baseline, q, truth, ids, 0.385, 0.385),
        )
        report[name] = a
        print(name, round(a["delta"], 7), extra)
        (OUT / "research.json").write_text(json.dumps(report, indent=2))

    base = compose(p, h, t, tr, {})
    change = [
        measure(baseline, truth, [i], 0.385)["iou"]
        - measure(base, truth, [i], 0.385)["iou"]
        for i in refs
    ]
    score(
        "no_places",
        base,
        helped=sum(int(x > 0) for x in change),
        hurt=sum(int(x < 0) for x in change),
    )
    for w in [0.15, 0.45]:
        score(f"weight_{w}", amend(base, tr, refs, w))
    score("strict", amend(base, tr, pick(logs, True), 0.28))
    for mode in ["multi", "adaptive", "partial", "consensus", "relax"]:
        q, n = places(base, tr, logs, mode)
        score(mode, q, frames=n)
    score("no_time", compose(p, h, p, tr, refs))
    assert all(np.allclose(t[i], a) for i, a in temporal(p, edges, "broad").items())
    tf = temporal({i: d[i] for i in fit}, train_edges, "broad")
    print(
        "temporal coverage",
        *[sum(np.any(a != d[i]) for i, a in maps.items()) for maps in [tf, t]],
    )
    from .align import align
    from .geometry import register
    from .data import adjacent

    extended = logs.copy()
    for i, items in load_candidates().items():
        for item in items:
            if "xy" in item and 12 <= item["n"] < 14:
                r = align(v[i], tr[item["j"]], p[i], item)
                if r:
                    extended.append(dict(i=i, j=item["j"], **r))
    extra, n = places(base, tr, extended, "relax")
    score("more_places", extra, frames=n)
    wide = edges.copy()
    for dt, i, j in adjacent(v, ids, 20):
        if dt > 10:
            pose = register(p[i], p[j], dt=dt)
            wide.append(dict(i=i, j=j, dt=dt, pose=vars(pose) if pose else None))
    tw = temporal(p, wide, "broad")
    score(
        "time20",
        compose(p, h, tw, tr, refs),
        frames=sum(int(np.any(tw[i] != p[i])) for i in ids),
    )
    avg, rays = learn(
        fit, ids, v, tr, truth, raw, d, prior, h, {**tf, **t}, refs, score
    )
    score("rays_relax", places(compose(p, rays, t, tr, {}), tr, logs, "relax")[0])
    score(
        "rays_extended", places(compose(p, rays, tw, tr, {}), tr, extended, "relax")[0]
    )
    score("combined", places(compose(p, avg, t, tr, {}), tr, logs, "relax")[0])


def ray_features(a):
    x, y = np.indices(a.shape, dtype="f4")
    y -= 62.5
    samples = [
        cv2.remap(
            a,
            62.5 + y * f,
            (x + 0.5) * f - 0.5,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for f in [0.3, 0.5, 0.7, 0.85, 0.95, 1.05, 1.15]
    ]
    return [
        np.arctan2(abs(y), x + 0.5),
        np.hypot(x + 0.5, y),
        np.maximum.reduce(samples[:5]),
        np.mean(samples[:5], axis=0),
        *samples,
    ]


def learn(fit, ids, v, tr, truth, raw, d, prior, h, t, refs, score):
    meta = np.load(OUT / "val_meta.npy")
    p = {i: d[i] for i in ids}
    source = {**raw, **p}
    density = {i: float(source[i][:80, 38:88].mean()) for i in fit + ids}
    split = np.median([density[i] for i in fit])

    def train(mode, seed=452530):
        def collect(i, m):
            a = source[i]
            f = features(a, prior[i], meta[i], v[i]["ride_date"], m, "context")
            if mode == "time":
                z = t[i] - d[i]
                extra = [z, abs(z), cv2.blur(z, (5, 5)), cv2.blur(abs(z), (9, 9))]
            elif mode in ("rays", "raybag"):
                extra = ray_features(a)
            else:
                return f
            return np.column_stack([f] + [b[m] for b in extra])

        rng = np.random.default_rng(seed)
        X, Y, G = [], [], []
        for i in fit:
            m = (truth[i] != 255) & (rng.random(d[i].shape) < 0.2)
            if not m.any():
                continue
            X.append(collect(i, m))
            Y.append(truth[i][m])
            G.extend([i] * len(Y[-1]))
        X, Y = np.concatenate(X), np.concatenate(Y)

        def key(i):
            return int(mode == "scene" and density[i] > split)

        keys = np.array([key(i) for i in G])
        weights = None
        if mode in ("bag", "raybag"):
            from collections import Counter

            groups = [(v[i]["rover"], v[i]["ride_date"]) for i in G]
            counts = Counter(groups)
            weights = np.array([1 / counts[g] for g in groups])
            weights /= weights.mean()
        out = {}
        for k in np.unique(keys):
            model = HistGradientBoostingClassifier(
                max_iter=60,
                max_leaf_nodes=9,
                learning_rate=0.09,
                min_samples_leaf=500,
                l2_regularization=15,
                random_state=23,
                early_stopping=False,
            )
            model.fit(
                X[keys == k],
                Y[keys == k],
                sample_weight=None if weights is None else weights[keys == k],
            )
            for i in ids:
                if key(i) != k:
                    continue
                a = p[i]
                m = (a >= 0.1) & (a <= 0.7)
                out[i] = np.zeros_like(a) if mode == "time" else a.copy()
                if m.any():
                    f = collect(i, m)
                    out[i][m] = model.predict_proba(f)[:, 1]
                    if mode == "time":
                        f[:, -4:] = 0
                        out[i][m] -= model.predict_proba(f)[:, 1]
        return out

    delta = train("time")
    for blend in [0.5, 1]:
        alt = {i: p[i] + blend * delta[i] + (1 - blend) * (t[i] - p[i]) for i in ids}
        score(f"time_{blend}", compose(p, h, alt, tr, refs))
    for mode in ["scene", "rays"]:
        score(mode, compose(p, train(mode), t, tr, refs))
    bags = [train("bag", s) for s in [452530, 7, 97, 2026]]
    avg = {i: np.mean([b[i] for b in bags], axis=0) for i in ids}
    score("bag", compose(p, avg, t, tr, refs))
    rb = []
    for seed in [452530, 7, 97, 2026]:
        b = train("raybag", seed)
        score(f"raybag_{seed}", compose(p, b, t, tr, refs))
        rb.append(b)
    rays = {i: np.mean([b[i] for b in rb], axis=0) for i in ids}
    score("raybag", compose(p, rays, t, tr, refs))
    return avg, rays


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        if not (OUT / "research_cache.json").exists():
            cache()
        run()
