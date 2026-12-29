"""Blocked-marker controls, channel repeat and source-city transfer on the sensor-only task."""

from pathlib import Path
import os
import sys
import numpy as np
from common import W, get, bundle, part, cells, counts, CENTRES
from fit import arr
from labels import static, in_box, crop_ok
from features import project, scan
from rings import inside
from sector import angles, index
from sensor import outcomes, pool, train
from priority import evaluate


def controls():
    g = get("tracks")
    js = get("frames", "j")["j"]
    future = outcomes(arr("sensor_points"))["fixed"]
    centre = future.copy()
    footprint = future.copy()
    for f in np.flatnonzero(future.any(1)):
        b = part(g, "boxes", js[f]).astype(float)
        b = b[static(b)]
        centre[f] &= counts(b[:, 3:5]) == 0
        dif = CENTRES[None] - b[:, None, 3:5]
        c, s = np.cos(b[:, 9:10]), np.sin(b[:, 9:10])
        x, y = dif[:, :, 0], dif[:, :, 1]
        footprint[f] &= ~(
            (abs(x * c + y * s) <= b[:, 6:7] / 2 + 0.5)
            & (abs(y * c - x * s) <= b[:, 7:8] / 2 + 0.5)
        ).any(axis=0)
    # Future sensor evidence is still required. Only supervision changes.
    train(["centre", "footprint"], extra=dict(centre=centre, footprint=footprint))


def extract():
    s, g, j, qi = bundle()
    with np.load(Path(os.environ["NUSC_WORK"]) / "nested_raw.npz") as x:
        extra = {n: x[n] for n in ["time", "laser", "laser_idx"]}
    lookup = {int(t): i for i, t in enumerate(extra["time"])}
    born = {}
    for k in range(len(g["time"])):
        for uid in part(g, "boxes", k)[:, 0]:
            born.setdefault(uid, k)
    eligible = pool()
    valid = arr("crop") & ~arr("past")
    points = []
    obj = []
    for f, i in enumerate(qi):
        if s["step"][i] not in [5, 13, 21]:
            continue
        k, u = j[i], j[i + 1]
        a = part(extra, "laser", lookup[int(s["time"][i + 1])])
        p = a[np.isin(a[:, 3], [14, 18, 20, 22]), :3].astype(float) / 100
        high = (p[:, 2] >= 0.30) & (p[:, 2] <= 2.5) & ((p[:, :2] ** 2).sum(1) > 9)
        low = (p[:, 2] >= -0.5) & (p[:, 2] < 0.30)
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
        xy = project(p, m)
        tile = cells(xy)
        use = (tile >= 0) & eligible[f, tile] & (high | low)
        if not use.any():
            continue
        b = part(g, "boxes", u).astype(float)
        b = b[static(b)]
        recent = b[np.array([born[v] > k for v in b[:, 0]], bool)]
        fixed = high[use] & inside(p[use], b)
        mark = high[use] & inside(p[use], b[np.isin(b[:, 1], (8, 11))])
        new = high[use] & inside(p[use], recent)
        src = project(g["origin"][u : u + 1], m)
        sec = index(angles(xy[use] - src), 0)
        points.append(
            np.column_stack(
                [np.full(use.sum(), f), tile[use], sec, low[use], fixed, new, mark]
            )
        )
        if not new.any():
            continue
        guard = np.ones(len(recent), bool)
        for r in range(3):
            hi, _, rad = scan(s, i - r)
            trans = np.linalg.inv(g["pose"][u]) @ g["pose"][j[i - r]]
            pts = np.vstack([project(hi, trans), project(rad, trans)])
            guard &= crop_ok(recent, trans) & ~in_box(recent, pts, 0.5)
        for ix, row in enumerate(recent):
            sel = inside(p[use], row[None]) & high[use]
            for c, h in np.unique(np.column_stack([tile[use][sel], sec[sel]]), axis=0):
                obj.append(
                    (f, c, h, row[0], guard[ix] & valid[f, c], row[1] in (8, 11))
                )
    v = np.concatenate(points).astype(int)
    a = np.array(obj, int)
    np.testing.assert_array_equal(
        np.unique(a[:, :3], axis=0), np.unique(v[v[:, 5] == 1, :3], axis=0)
    )
    np.save(W / "extra_points.npy", v)
    np.save(W / "extra_returns.npy", a)


def score():
    for cross in (False, True):
        for sample in ["all", "same", "other"]:
            tag = (
                "priority"
                + ("_city" if cross else "")
                + ("_" + sample if sample != "all" else "")
            )
            evaluate(tag, cross, sample, controls=not cross)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"extract": extract, "controls": controls, "score": score}[arg]()
