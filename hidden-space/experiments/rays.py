"""Diagnostic only. Trace lidar-to-marker rays through labelled upright vehicle cuboids."""

from itertools import product
import sys
import numpy as np
import pandas as pd
from common import OUT, W, get, part
from score import Evaluation, choose
from summary import prepare
from anticipate import select_cases


def corners(b):
    half = b[6:9] / 2
    c, s = np.cos(b[9]), np.sin(b[9])
    axes = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    offsets = np.array([(0, 0, 0)] + list(product([-1, 1], repeat=3))) * half
    return b[3:6] + offsets @ axes.T


def intersect(source, points, blockers, margin=0.0):
    u = blockers
    if not len(u):
        return np.empty((0, len(points)), bool)
    c, s = np.cos(u[:, 9]), np.sin(u[:, 9])
    axes = np.broadcast_to(np.eye(3), (len(c), 3, 3)).copy()
    axes[:, 0, 0] = axes[:, 1, 1] = c
    axes[:, 0, 1] = -s
    axes[:, 1, 0] = s
    start = np.einsum("ni,nij->nj", source - u[:, 3:6], axes)[:, None, :]
    delta = (points - source) @ axes
    norm = np.linalg.norm(points - source, axis=1)
    half = np.maximum(0.01, u[:, None, 6:9] / 2 + margin)
    parallel = np.abs(delta) < 1.0e-10
    safe = np.where(parallel, 1.0, delta)
    t0 = (-half - start) / safe
    t1 = (half - start) / safe
    low = np.where(parallel, -np.inf, np.minimum(t0, t1)).max(axis=2)
    high = np.where(parallel, np.inf, np.maximum(t0, t1)).min(axis=2)
    invalid = (parallel & (np.abs(start) > half)).any(axis=2)
    return (~invalid) & (
        np.maximum(low, 0) <= np.minimum(high, 1 - 0.5 / np.maximum(0.01, norm))
    )


def check():
    b = np.zeros((1, 13))
    b[0, 3] = 5
    b[0, 6:9] = [4, 2, 2]
    p = np.array([[10.0, 0, 0], [1, 0, 0], [10, 10, 0], [10, 0, 7], [3.2, 0, 0]])
    np.testing.assert_array_equal(intersect(np.zeros(3), p, b)[0], [1, 0, 0, 0, 0])
    b[0, 9] = np.pi / 2
    np.testing.assert_array_equal(
        intersect(np.array([0, 1.5, 0]), np.array([[10, 1.5, 0], [10, 4, 0]]), b)[0],
        [1, 0],
    )


def compute():
    check()
    g = get("tracks")
    d = get("frames")
    o = get("future")
    rows = []

    def occluders(k, uid):
        b = part(g, "boxes", k).astype(float)
        return b[
            np.isin(b[:, 1], (14, 15, 16, 17, 18, 19, 21, 22))
            & (b[:, 10] >= 5)
            & (b[:, 0] != uid)
        ]

    for f, uid in zip(o["f"], o["id"]):
        k = d["j"][f]
        for u in range(k + 1, k + 5):
            a = part(g, "boxes", u)
            a = a[(a[:, 0] == uid) & (a[:, 10] >= 3)]
            if len(a):
                break
        assert len(a) == 1
        p = corners(a[0].astype(float))
        transform = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        q = p @ transform[:3, :3].T + transform[:3, 3]
        x = occluders(k, uid)
        hidden = intersect(g["origin"][k], q, x)
        shrunk = intersect(g["origin"][k], q, x, -0.25)
        reveal = ~intersect(g["origin"][u], p, occluders(u, uid))[:, 0].any()
        rows.append(
            [
                hidden[:, 0].any(),
                hidden.all(axis=1).any(),
                reveal,
                shrunk.all(axis=1).any(),
                hidden.any(0).sum(),
                *q[0, :2],
            ]
        )
    result = np.array(rows)
    np.testing.assert_allclose(
        result[:, -2:], np.column_stack([o["cx"], o["cy"]]), atol=1e-5
    )
    np.save(W / "rays.npy", result)


def evaluate(spec):
    mode, cur, early = prepare(spec)
    e = Evaluation(mode)
    o, f, g = select_cases(e)
    z = get("future")
    ix = e.test[z["f"]] & e.available[np.cumsum(e.test)[z["f"]] - 1, z["tile"]]
    df = np.load(W / "rays.npy")[ix]
    low = np.load(W / "neighbour.npy")[ix, 3] > 0
    assert len(df) == len(f)
    centre, all9, opened, reduced = (df[:, j] > 0 for j in range(4))
    masks = dict(
        guard=g["guard"],
        centre=centre,
        clear_centre=~centre,
        all9=all9,
        opens=all9 & opened,
        stable=all9 & opened & (o["seen"] >= 2),
        strong=all9 & opened & (o["seen"] >= 2) & ~low & (o["seconds"] >= 1),
        small_opens=all9 & opened & g["small"],
        reduced=reduced & opened,
    )
    score = {
        "G": cur["G"],
        "H": cur["H"],
        "EG": early["G"],
        "EH": early["H"],
        "EM": early["M"],
        "EV": early["V"],
        "EMcv": early["Mcv"],
    }
    pairs = [
        ("EG", "G"),
        ("H", "G"),
        ("EH", "H"),
        ("EM", "EV"),
        ("EM", "EMcv"),
        ("EM", "EH"),
    ]
    if spec == "fold":
        score.update(
            Any=early["ahead_G"],
            EC=early["C"],
            Simple=early["Simple"],
            Enter=early["enter_G"],
        )
        pairs.extend([("EG", key) for key in ("Any", "EC", "Simple", "Enter")])
    take = choose(score, 10, e.available)
    hits = {m: v[f, o["tile"]] for m, v in take.items()}
    summary = []
    for key, q in masks.items():
        m = q & g["guard"]
        ids, first, inv = np.unique(o["id"][m], return_index=True, return_inverse=True)
        if not len(ids):
            continue
        e.measure(f, hits, pairs, key + "_window", 10, m, regions=False)
        first_hit = {name: h[m][first] for name, h in hits.items()}
        any_hit = {
            name: np.bincount(inv[h[m]], minlength=len(ids)) > 0
            for name, h in hits.items()
        }
        index = f[m][first]
        e.measure(index, first_hit, pairs, key + "_first", 10, regions=False)
        e.measure(index, any_hit, pairs, key, 10, regions=False)
        summary.append(
            dict(
                group=key,
                windows=m.sum(),
                n=len(ids),
                scenes=len(np.unique(e.d["scene"][index])),
                logs=len(np.unique(e.d["logs"][index])),
                **{k: v.sum() for k, v in any_hit.items()},
            )
        )
    out = pd.DataFrame(summary)
    print(out.to_string(index=False))
    out.to_csv(OUT / (spec + "_rays.csv"), index=False)
    e.save(spec + "_rays_pairs")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "extract":
            compute()
        else:
            evaluate(job)
