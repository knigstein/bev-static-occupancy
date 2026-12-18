"""Rerank map matches jointly by geometric and image evidence."""

import json
import numpy as np
import cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .geometry import Pose, register, warp
from .places import rays, MIDDLE, SIDES
from .data import gt, proxy, roles, rows
from .search import OUT
from .correct import evaluate


def correspondences(row, ref, item):
    bundles = []
    for cam, (x, y) in zip([MIDDLE, *SIDES], item["xy"]):
        if len(x) < 8:
            continue
        x, y = np.array(x), np.array(y)
        idx = np.unique(x // 32, axis=0, return_index=True)[1]
        o, a = rays(row, cam, x[idx])
        u, b = rays(ref, cam, y[idx])
        bundles.append(
            np.column_stack((np.tile(o, (len(a), 1)), a, np.tile(u, (len(b), 1)), b))
        )
    return np.vstack(bundles).T.astype("f4")


def photo_scores(bundle, x, y, angle):
    """Soft ray consistency with cheirality and approximate height bounds."""
    ox, oy, oz, ax, ay, az, ux, uy, uz, bx, by, bz = bundle
    rad = np.deg2rad(angle[:, None])
    c, s = np.cos(rad), np.sin(rad)
    dx = x[:, None] + c * ux - s * uy - ox
    dy = y[:, None] + s * ux + c * uy - oy
    dz = uz - oz
    rx, ry = c * bx - s * by, s * bx + c * by
    ab = (ax * rx + ay * ry + az * bz).clip(-1, 1)
    ad = ax * dx + ay * dy + az * dz
    bd = rx * dx + ry * dy + bz * dz
    scale = (1 - ab * ab).clip(min=1e-7)
    ta = (ad - ab * bd) / scale
    tb = (ab * ad - bd) / scale
    err2 = (
        (ax * ta - rx * tb - dx) ** 2
        + (ay * ta - ry * tb - dy) ** 2
        + (az * ta - bz * tb - dz) ** 2
    )
    h = oz + az * ta
    quality = 1 / (1 + err2 / (0.14 + 0.012 * np.minimum(ta, tb).clip(min=0)) ** 2)
    quality *= (ta > 1) & (tb > 1) & (ta < 250) & (h > -0.45 - 0.025 * ta)
    # Near-identical viewpoints, including distant horizon rays.
    far = 1 / (1 + 2 * (1 - ab) / 0.012**2 + (dx**2 + dy**2) / 12.0)
    return np.maximum(quality, far).mean(axis=1)


def choose(surfaces, bundle, n):
    tables = []
    for angle, (z, x, y) in surfaces.items():
        penalty = 0.003 * np.abs(x) + 0.012 * np.abs(y) + 0.002 * abs(angle)
        short = z - penalty
        sel = np.argpartition(short.ravel(), -64)[-64:]
        tables.append(
            np.stack(
                [
                    x.ravel()[sel],
                    y.ravel()[sel],
                    np.full(len(sel), angle),
                    z.ravel()[sel],
                    short.ravel()[sel],
                ]
            )
        )
    X, Y, A, S, R = np.concatenate(tables, axis=1).astype("f4")
    Q = photo_scores(bundle, X, Y, A)
    idx = np.argmax(R + 0.55 * Q)
    return dict(
        x=float(X[idx]),
        y=float(Y[idx]),
        yaw=float(A[idx]),
        corr=float(S[idx]),
        photo=float(Q[idx]),
        n=n,
        support=bundle.shape[1],
    )


def align(row, ref, p, item):
    a = gt(ref)
    bundle = correspondences(row, ref, item)
    return register(p, a, rerank=lambda s: choose(s, bundle, item["n"]))


def propose(tr, info, p, cached):
    todo = [(i, r) for i, c in cached.items() for r in c if "xy" in r and r["n"] >= 14]

    def process(pair):
        i, item = pair
        h = align(info[i], tr[item["j"]], p[i], item)
        return dict(i=i, j=item["j"], **h) if h else None

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [x for x in pool.map(process, todo) if x]


def pick(logs, strict=False):
    chosen = {}
    for r in logs:
        if r["photo"] < 0.19 or r["corr"] < 0.43 or r["support"] < 12:
            continue
        if strict and (r["n"] < 30 or r["photo"] < 0.3):
            continue
        if r["n"] < 20 and r["support"] < 22:
            continue
        if abs(r["yaw"]) >= 13:
            continue
        rank = r["photo"] + 0.7 * r["corr"] + 0.08 * np.log(r["support"])
        if r["i"] not in chosen or rank > chosen[r["i"]][0]:
            chosen[r["i"]] = (rank, r)
    return {i: r for i, (_, r) in chosen.items()}


def amend(p, train, chosen, weight):
    q = p.copy()
    for i, r in chosen.items():
        pose = Pose(r["x"], r["y"], r["yaw"])
        a = gt(train[r["j"]])
        m = warp((a < 255).astype("f4"), pose)
        b = warp((a == 1).astype("f4"), pose)
        value = b / np.maximum(m, 1e-5)
        # Never overwrite an unknown or partially observed map boundary.
        q[i] = np.where(m > 0.99, p[i] + weight * (value - p[i]), p[i])
    return q


def load_candidates():
    c = {}
    for f in ("matches", "matches_visual"):
        for i, items in json.loads((OUT / (f + ".json")).read_text()).items():
            c.setdefault(int(i), []).extend(items)
    return c


def main():
    cv2.setNumThreads(1)
    tr, v = rows("train"), rows("val")
    ids = [i for i, r in enumerate(roles(tr, v)) if r == "select"]
    p = proxy(Path.home() / "Downloads", v, ids)
    logs = propose(tr, v, p, load_candidates())
    g = {i: gt(v[i]) for i in ids}
    stats = {}
    for strict in [False, True]:
        selected = pick(logs, strict)
        for w in [0.35, 0.6]:
            q = amend(p, tr, selected, w)
            stats[str((strict, w))] = evaluate(ids, p, g, v, q)
            print(
                strict,
                w,
                len(selected),
                stats[str((strict, w))]["delta"],
                stats[str((strict, w))]["groups"],
            )
    (OUT / "joint.json").write_text(json.dumps(dict(stats=stats, logs=logs), indent=2))


if __name__ == "__main__":
    main()
