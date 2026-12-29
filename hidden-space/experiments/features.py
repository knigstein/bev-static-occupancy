"""Observed scan, aligned memory, road geometry and privileged traffic tracks."""

from functools import lru_cache
import time
import numpy as np
from scipy.spatial import cKDTree
import road
from common import W, CENTRES as Q, T, part, place, counts, bundle, folds


def scan(s, i):
    lidar = part(s, "laser", i)[:, :3].astype(float) / 100
    h = lidar[:, 2]
    high = lidar[(h >= 0.30) & (h <= 2.50) & ((lidar[:, :2] ** 2).sum(1) > 9)]
    low = lidar[(h >= -0.5) & (h < 0.3)]
    r = part(s, "radar", i).astype(float)
    return high, low, r


def project(p, m):
    if p.shape[1] == 3:
        return p @ m[:2, :3].T + m[:2, 3]
    return place(p, m)


def coverage(m, centres=Q, margin=1.0):
    inv = np.linalg.inv(m)
    local = place(centres, inv)
    box = margin * np.abs(inv[:2, :2]).sum(axis=1)
    return np.all(np.abs(local) + box < 54.99, axis=1)


def nearest(p, extra):
    if len(p) == 0:
        return [np.full(T, 60.0), np.full(T, 60.0), np.zeros(T), np.zeros(T)]
    tree = cKDTree(p[:, :2])
    d, j = tree.query(Q, k=[1, 4])
    delta = p[j[:, 0], :2] - Q
    return [
        np.minimum(d[:, 0], 60),
        np.minimum(d[:, 1], 60),
        np.clip(delta[:, 0], -20, 20),
        np.clip(delta[:, 1], -20, 20),
    ]


def shadow(p, origin):
    """Nearest elevated point in an angular neighbourhood on the same bearing."""

    def polar(x):
        a = x[:, :2] - origin[:2]
        return (
            np.rint(np.arctan2(a[:, 1], a[:, 0]) * 180 / np.pi).astype(int) % 360,
            np.linalg.norm(a, axis=1),
        )

    ang, d = polar(p)
    grid = np.full(360, 100.0)
    np.minimum.at(grid, ang, d)
    grid = np.minimum(np.minimum(np.roll(grid, 1), grid), np.roll(grid, -1))
    a, r = polar(Q)
    return np.clip(r - grid[a], -30, 45)


def road_features(maps, name, pose):
    mask, scale = maps[name]

    def read(xy):
        x, y = np.floor(place(xy, pose) * scale).astype(int).T
        assert ((x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])).all()
        return mask[y, x].astype(float) / 10

    return [read(Q + v) for v in ([0, 0], [4, 0], [-4, 0], [0, 3], [0, -3])]


def actors(s, i, transforms):
    # At t require three explicitly supported observations. GT IDs give privileged association.
    b = [part(s, "boxes", i - r).astype(float) for r in range(3)]
    lookup = [
        {
            v[0]: v
            for v in row
            if v[1] in (14, 15, 16, 17, 18, 19, 20, 21, 22) and v[2] == 0 and v[10] >= 5
        }
        for row in b
    ]
    keys = sorted(set(lookup[0]) & set(lookup[1]) & set(lookup[2]))
    dt = (s["time"][i] - s["time"][i - 1]) * 1.0e-6
    past = (s["time"][i - 1] - s["time"][i - 2]) * 1.0e-6
    if keys:
        xyz = [np.stack([a[k] for k in keys]) for a in lookup]
        xy = [project(z[:, 3:6], m) for z, m in zip(xyz, transforms)]
        v = (xy[0] - xy[1]) / dt
        old = (xy[1] - xy[2]) / past
        speed = np.linalg.norm(v, axis=1)
        keep = (speed >= 1) & (speed <= 35)
    if not keys or not keep.any():
        return np.zeros((T, 8)), np.zeros((T, 6)), np.zeros((T, 6)), 0
    pos = xy[0][keep]
    yaw = xyz[0][keep, 9]
    v, old, speed = v[keep], old[keep], speed[keep]
    rel = Q[:, None, :] - pos
    dist = np.linalg.norm(rel, axis=2)
    best = dist.argmin(1)
    row = np.arange(T)
    local = rel[row, best]
    P = np.column_stack(
        [
            np.full(T, len(pos)),
            dist.min(1),
            local,
            np.cos(yaw[best]),
            np.sin(yaw[best]),
            xyz[0][keep, 6][best],
            (dist < 12).sum(1),
        ]
    )
    unit = v / speed[:, None]
    along = (rel * unit).sum(axis=2)
    perp = rel[:, :, 1] * unit[:, 0] - rel[:, :, 0] * unit[:, 1]
    closest = np.hypot(perp, along - np.clip(along, 0, 3 * speed)).min(1)
    V = np.column_stack(
        [v[best], speed[best], along[row, best], perp[row, best], closest]
    )
    dv = (v - old) / (0.5 * (dt + past))
    lon = (dv * unit).sum(1)
    lat = dv[:, 1] * unit[:, 0] - dv[:, 0] * unit[:, 1]
    weight = np.exp(-dist / 10)
    M = np.column_stack(
        [
            dv[best],
            lon[best],
            lat[best],
            (weight * np.maximum(-lon, 0)).sum(1),
            (weight * perp * np.clip(lat, -5, 5)).sum(1),
        ]
    )
    return P, V, np.clip(M, -20, 20), len(pos)


def build():
    start = time.time()
    s, g, j, qi = bundle()
    maps = road.load()

    @lru_cache(10)
    def get_scan(i):
        return scan(s, i)

    arrays = {}
    n = []
    for f, i in enumerate(qi):
        pose = g["pose"][j[i]]
        inverse = np.linalg.inv(pose)
        trans = [np.eye(4)] + [inverse @ g["pose"][j[i - r]] for r in (1, 2)]
        cur, low, r = get_scan(i)
        now = counts(cur) + counts(r)
        coords = [Q[:, 0], Q[:, 1], np.abs(Q[:, 1]), np.linalg.norm(Q, axis=1)]
        ground = road_features(maps, s["city"][i], pose)
        geom = [
            *nearest(cur, None),
            *nearest(r, None),
            *nearest(low, None),
            np.minimum(counts(low), 50),
            shadow(cur, g["origin"][j[i]]),
        ]
        history = []
        recent = []
        crop = []
        for k in (1, 2):
            m = trans[k]
            high, oldlow, rad = [project(x, m) for x in get_scan(i - k)]
            count = counts(high) + counts(rad)
            inside = coverage(m)
            dt = (s["time"][i] - s["time"][i - k]) * 1.0e-6
            history.extend(
                [
                    np.minimum(count, 50),
                    np.minimum(counts(oldlow), 50),
                    inside,
                    np.full(T, dt),
                    *nearest(high, None),
                    *nearest(rad, None),
                    *nearest(oldlow, None)[:2],
                ]
            )
            recent.append(count > 0)
            crop.append(inside)
        p, v, delta, nactor = actors(s, i, trans)
        n.append(nactor)
        row = dict(
            C=np.column_stack(coords),
            D=np.column_stack(ground),
            S=np.column_stack(geom),
            H=np.column_stack(history),
            P=p,
            V=v,
            M=delta,
            available=now == 0,
            past=recent[0] | recent[1],
            crop=crop[0] & crop[1],
        )
        for key, x in row.items():
            if key not in arrays:
                arrays[key] = np.empty(
                    (len(qi), *x.shape), dtype=bool if x.dtype == bool else "f"
                )
            arrays[key][f] = x
        if f % 1000 == 0:
            print(f, round(time.time() - start, 1), flush=True)
    for key, x in arrays.items():
        assert np.isfinite(x).all(), key
        np.save(W / (key + ".npy"), x)
    data = {k: s[k][qi] for k in ("scene", "step", "time", "city", "logs")}
    np.savez(
        W / "frames.npz",
        **data,
        q=qi,
        j=j[qi],
        nactor=n,
        fold=folds(s["logs"], s["city"])[qi],
        decision=s["time"][qi] + np.maximum(0, s["lag"][qi].max(1)),
    )
    print(
        "seconds",
        time.time() - start,
        "eligible",
        arrays["available"].sum(),
        "frames with actors",
        np.sum(np.array(n) > 0),
    )


if __name__ == "__main__":
    build()
