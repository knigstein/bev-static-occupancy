"""Forecast whether a location behind a vehicle will be uncovered. Geometric endpoint only."""

from time import monotonic
import sys
import numpy as np
import pandas as pd
from common import OUT, CENTRES as Q, part
from external import table
from features import project
from score import weights


def cars(g, k):
    b = part(g, "boxes", k).astype(float)
    return b[
        np.isin(b[:, 1], (14, 15, 16, 22))
        & (b[:, 10] >= 5)
        & (np.linalg.norm(b[:, 3:5], axis=1) < 75)
    ]


def motion(g, k, select=cars, step=2):
    b = select(g, k)
    h = select(g, k - step)
    m = select(g, k - 2 * step)
    transform = np.linalg.inv(g["pose"][k])
    t1 = transform @ g["pose"][k - step]
    t2 = transform @ g["pose"][k - 2 * step]
    dt = (g["time"][k] - g["time"][k - step]) * 1e-6
    past = (g["time"][k - step] - g["time"][k - 2 * step]) * 1e-6
    ego = -t1[:2, 3] / dt
    common, i, h_idx = np.intersect1d(b[:, 0], h[:, 0], return_indices=True)
    speed = np.zeros((len(b), 2))
    accel = speed.copy()
    earlier = project(h[h_idx, 3:6], t1)
    speed[i] = (b[i, 3:5] - earlier) / dt
    _, p, q = np.intersect1d(common, m[:, 0], return_indices=True)
    old = (earlier[p] - project(m[q, 3:6], t2)) / past
    accel[i[p]] = (speed[i[p]] - old) * 2 / (dt + past)
    accel = np.clip(accel, -3, 3)
    bad = np.linalg.norm(speed, axis=1) > 35
    speed[bad] = 0
    accel[bad] = 0
    return b, ego, speed, accel


def blocked(src, target, b):
    """2D segment against oriented rectangles. The gap is enforced at query creation."""
    if not len(b):
        return np.empty((0, len(target)), bool)
    r = target - src
    delta = src - b[:, 3:5]
    c, s = np.cos(b[:, 9:10]), np.sin(b[:, 9:10])
    left = delta[:, 0:1] * c + delta[:, 1:2] * s
    across = delta[:, 1:2] * c - delta[:, 0:1] * s
    dx = r[:, 0] * c + r[:, 1] * s
    dy = r[:, 1] * c - r[:, 0] * s
    half = b[:, 6:7] * 0.5
    width = b[:, 7:8] * 0.5

    def span(val, d, h):
        # Parallel segments outside the slab cannot intersect.
        par = np.abs(d) < 1e-10
        dd = np.where(par, 1.0, d)
        a, v = (-h - val) / dd, (h - val) / dd
        return (
            np.where(par, -np.inf, np.minimum(a, v)),
            np.where(par, np.inf, np.maximum(a, v)),
            par & (abs(val) > h),
        )

    x0, x1, missx = span(left, dx, half)
    y0, y1, missy = span(across, dy, width)
    enter = np.maximum(x0, y0)
    exit_ = np.minimum(x1, y1)
    valid = (~missx) & (~missy) & (enter <= exit_) & (exit_ >= 0) & (enter <= 1)
    return valid


def reduce_hits(x, y, m):
    return [m.sum(), (x & m).sum(), (y & m).sum(), (x & y & m).sum()]


def compute(name):
    start = monotonic()
    g = table(name)
    n = len(g["step"])
    frames = np.arange(n - 4)
    frames = frames[(g["step"][:-4] >= 4) & (g["scene"][:-4] == g["scene"][4:])]
    logs, where, code = np.unique(g["logs"], return_index=True, return_inverse=True)
    cities = (
        np.where(g["city"][where] == "boston-seaport", "boston", "singapore")
        if name == "nu"
        else np.repeat("av2", len(logs))
    )
    stats = np.zeros((len(logs), 2, 2, 5, 4), int)
    totals = np.bincount(code[frames], minlength=len(logs))
    for a, k in enumerate(frames):
        if a % 2500 == 0:
            print(name, a, round(monotonic() - start, 1), flush=True)
        b, ego, vel, acc = motion(g, k)
        if not len(b):
            continue
        here = blocked(np.zeros(2), Q, b)
        which = np.flatnonzero(here.any(0))
        if not len(which):
            continue
        # Require a clear 2 m gap between every initial blocking box and the query centre.
        q = Q[which]
        diff = q[None] - b[:, None, 3:5]
        c, s = np.cos(b[:, 9:10]), np.sin(b[:, 9:10])
        x = np.maximum(
            np.abs(diff[:, :, 0] * c + diff[:, :, 1] * s) - b[:, 6:7] * 0.5, 0
        )
        y = np.maximum(
            np.abs(diff[:, :, 1] * c - diff[:, :, 0] * s) - b[:, 7:8] * 0.5, 0
        )
        inside = ((x**2 + y**2 < 4) & here[:, which]).any(0)
        which = which[~inside]
        if not len(which):
            continue
        q = Q[which]
        _, _, fast, change = motion(g, k, step=1)
        for j, tau in enumerate((1, 2)):
            future = k + tau * 2
            moved = cars(g, future)
            trans = np.linalg.inv(g["pose"][future]) @ g["pose"][k]
            p = project(q, trans)
            y = ~blocked(np.zeros(2), p, moved).any(0)
            stable = ~here[~np.isin(b[:, 0], moved[:, 0])][:, which].any(0)
            for r, delta in enumerate(
                (
                    0,
                    vel * tau,
                    vel * tau + 0.5 * acc * tau * tau,
                    fast * tau,
                    fast * tau + 0.5 * change * tau * tau,
                )
            ):
                sim = b.copy()
                sim[:, 3:5] += delta
                pred = ~blocked(ego * tau, q, sim).any(0)
                for h, mask in enumerate([np.ones_like(stable), stable]):
                    stats[code[k], j, h, r] += reduce_hits(y, pred, mask)
    rows = []
    for a, city in enumerate(cities):
        for j, tau in enumerate((1, 2)):
            for h, subset in enumerate(("all", "same_blockers")):
                for r, m in enumerate(
                    ("ego", "speed", "accel", "recent", "recent_accel")
                ):
                    count, released, planned, hit = stats[a, j, h, r]
                    rows.append(
                        dict(
                            data=name,
                            city=city,
                            log=a,
                            frames=totals[a],
                            tau=tau,
                            subset=subset,
                            model=m,
                            n=count,
                            opened=released,
                            predicted=planned,
                            hit=hit,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"sight_{name}_logs.csv", index=False)
    summarize(name)


def summarize(name):
    df = pd.read_csv(OUT / f"sight_{name}_logs.csv")
    rows = []
    for (tau, sub), d in df.groupby(["tau", "subset"]):
        blocks = {key: v.sort_values("log") for key, v in d.groupby("model")}
        w = weights(tuple(blocks["speed"].city))

        def get_iou(z):
            den = (z.opened + z.predicted - z.hit).to_numpy()
            return np.sum(z.hit) / den.sum(), (w @ z.hit.to_numpy()) / np.maximum(
                1, w @ den
            )

        for a, b in [
            ("speed", "ego"),
            ("accel", "speed"),
            ("recent", "speed"),
            ("accel", "recent"),
            ("recent_accel", "recent"),
        ]:
            u, v = blocks[a], blocks[b]
            x, one = get_iou(u)
            y, two = get_iou(v)
            lo, hi = np.percentile(100 * (one - two), [2.5, 97.5])
            rows.append(
                dict(
                    data=name,
                    tau=tau,
                    subset=sub,
                    model=a,
                    ref=b,
                    n=u.n.sum(),
                    opened=u.opened.sum(),
                    predicted=u.predicted.sum(),
                    hit=u.hit.sum(),
                    iou=x,
                    ref_iou=y,
                    delta=100 * (x - y),
                    lo=lo,
                    hi=hi,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / f"sight_{name}.csv", index=False, float_format="%.7f")
    print(result.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        compute(tag)
