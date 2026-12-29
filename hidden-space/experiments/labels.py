"""Use annotations and later full lidar for outcomes only. Inspect evidence in object coordinates."""

from functools import lru_cache
import numpy as np
from common import W, T, bundle, part, cells
from features import scan, project


def static(b):
    return (b[:, 1] == 8) | (b[:, 1] == 11) | (b[:, 2] == 1)


def in_box(b, xy, margin=0.5):
    if len(b) == 0 or len(xy) == 0:
        return np.zeros(len(b), bool)
    dx, dy = (xy[None, :, :2] - b[:, None, 3:5]).transpose(2, 0, 1)
    c, s = np.cos(b[:, 9:10]), np.sin(b[:, 9:10])
    return (
        (np.abs(dx * c + dy * s) <= b[:, 6:7] / 2 + margin)
        & (np.abs(dy * c - dx * s) <= b[:, 7:8] / 2 + margin)
    ).any(1)


def crop_ok(b, m, margin=0.5):
    inv = np.linalg.inv(m)
    xy = project(b[:, 3:6], inv)
    c, s = np.cos(b[:, 9]), np.sin(b[:, 9])
    a = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    spread = np.einsum("nij,nj->ni", np.abs(inv[:2, :2] @ a), b[:, 6:8] / 2 + margin)
    return ((np.abs(xy) + spread) < 54.99).all(axis=1)


def pair(b, other):
    pairs = np.intersect1d(b[:, 0], other[:, 0], return_indices=True)
    return pairs[1], pairs[2]


def run():
    s, g, j, qi = bundle()
    out = []
    y = np.zeros((len(qi), T), bool)

    @lru_cache(6)
    def get_scan(i):
        return scan(s, i)

    for f, i in enumerate(qi):
        k = j[i]
        pose = np.linalg.inv(g["pose"][k])
        b = part(g, "boxes", k).astype(float)
        b = b[static(b) & (cells(b[:, 3:5]) >= 0)]
        if not len(b):
            continue
        n = len(b)
        cat = np.where(b[:, 1] == 8, 0, np.where(b[:, 1] == 11, 1, 2))
        full = b[:, 10].copy()
        later = np.zeros(n, int)
        reliable = np.full(n, -1, int)
        for lag in range(1, 5):
            z = part(g, "boxes", k + lag)
            a, u = pair(b, z)
            d = np.linalg.norm(
                b[a, 3:5] - project(z[u, 3:6], pose @ g["pose"][k + lag]), axis=1
            )
            keep = (d <= 0.75) & static(z[u]) & (b[a, 1] == z[u, 1])
            a, u = a[keep], u[keep]
            later[a] = np.maximum(later[a], z[u, 10])
            reliable[a[(z[u, 10] >= 3) & (reliable[a] < 0)]] = lag
        observed = np.zeros(n, bool)
        buffered = np.zeros(n, bool)
        current = np.zeros(n, bool)
        crop = np.ones(n, bool)
        for lag in range(3):
            m = pose @ g["pose"][j[i - lag]]
            hi, _, r = get_scan(i - lag)
            xy = np.vstack([project(hi, m), project(r, m)])
            inside = in_box(b, xy, 0)
            if lag == 0:
                current = inside
            observed |= inside
            buffered |= in_box(b, xy)
            crop &= crop_ok(b, m)
        earlier = np.zeros(n, bool)
        before = np.zeros(n, bool)
        previous_hits = np.zeros(n, bool)
        for lag in range(1, int(s["step"][i]) + 1):
            z = part(g, "boxes", k - lag)
            a, u = pair(b, z)
            earlier[a] = True
            past_signal = (z[u, 10] + z[u, 11]) > 0
            before[a[past_signal]] = True
            if lag <= k - j[i - 2]:
                previous_hits[a[past_signal]] = True
        ok = (full > 0) | (later > 0)
        tile = cells(b[:, 3:5])
        y[f, tile[ok]] = True
        out.append(
            np.column_stack(
                [
                    np.full(n, f),
                    tile,
                    b[:, 0],
                    cat,
                    ok,
                    full,
                    b[:, 11],
                    later,
                    reliable,
                    ~current,
                    ~observed,
                    ~buffered,
                    crop,
                    ~earlier,
                    ~before,
                    ~previous_hits,
                    np.linalg.norm(b[:, 3:5], axis=1),
                    b[:, 12],
                    b[:, 3],
                    b[:, 4],
                ]
            )
        )
    names = "f tile id cat supported lidar radar later lag clear_now clear3 guard crop first no_prior silent_window radius vis cx cy".split()
    data = {
        name: col.astype("f" if name in ("radius", "cx", "cy") else "i")
        for name, col in zip(names, np.vstack(out).T)
    }
    np.savez(W / "labels.npz", **data, y=y)


if __name__ == "__main__":
    run()
