"""Actor-level diagnostic at 2 Hz. Privileged tracks, no claims about physical occlusion."""

from collections import defaultdict
import numpy as np
from common import W, get, part, folds
from labels import static
import road


def actor_candidates(b):
    return b[np.isin(b[:, 1], (14, 15, 16, 22)) & (b[:, 2] == 0) & (b[:, 10] >= 5)]


def map_at(maps, name, xy):
    data, scale = maps[name]
    ix = np.floor(xy * scale).astype(int)
    ix = np.clip(ix, [0, 0], np.array(data.shape[::-1]) - 1)
    return data[ix[..., 1], ix[..., 0]].astype(float) / 10


def extract():
    g = get("tracks")
    n = len(g["time"])
    maps = road.load()
    xyz = g["boxes"][:, 3:6].astype(float)
    frame = np.repeat(np.arange(n), np.diff(g["boxes_idx"]))
    global_xy = (
        np.einsum("nij,nj->ni", g["pose"][frame, :2, :3], xyz) + g["pose"][frame, :2, 3]
    )
    b = np.column_stack([g["boxes"], global_xy])
    g["boxes"] = b
    first, ix = np.unique(b[:, 0], return_index=True)
    first_frame = {int(v): k for v, k in zip(first, frame[ix])}
    hist = []
    rows = []
    edges = []
    for t in range(n):
        current = part(g, "boxes", t)
        if g["step"][t] == 0:
            hist = []
        hist.append({v[0]: v for v in actor_candidates(current)})
        hist = hist[-5:]
        if len(hist) < 5 or t + 4 >= n or g["scene"][t + 4] != g["scene"][t]:
            continue
        keys = sorted(set.intersection(*(set(z) for z in hist)))
        if not keys:
            continue
        z = np.stack([[h[k] for k in keys] for h in hist])
        dt1 = (g["time"][t] - g["time"][t - 2]) * 1.0e-6
        dt2 = (g["time"][t - 2] - g["time"][t - 4]) * 1.0e-6
        v = (z[-1, :, 13:15] - z[-3, :, 13:15]) / dt1
        old = (z[-3, :, 13:15] - z[-5, :, 13:15]) / dt2
        speed = np.linalg.norm(v, axis=1)
        use = (
            (speed >= 1) & (speed <= 35) & (np.linalg.norm(z[-1, :, 3:5], axis=1) <= 50)
        )
        if not use.any():
            continue
        actors = z[-1, use]
        pos = actors[:, 13:15]
        v, old, speed = v[use], old[use], speed[use]
        unit = v / speed[:, None]
        ortho = np.column_stack([-unit[:, 1], unit[:, 0]])
        dv = (v - old) * 2 / (dt1 + dt2)
        lon = (dv * unit).sum(1)
        lat = (dv * ortho).sum(1)
        angle = actors[:, 9]
        heading = unit @ g["pose"][t, :2, :2]
        ego = actors[:, 3:5]
        ego_speed = np.linalg.norm(g["pose"][t, :2, 3] - g["pose"][t - 2, :2, 3]) / dt1
        geom = np.column_stack(
            [
                ego,
                np.linalg.norm(ego, axis=1),
                actors[:, 6:8],
                actors[:, 1],
                np.cos(angle),
                np.sin(angle),
                heading,
                speed,
                actors[:, 10],
                np.full(len(pos), ego_speed),
            ]
        )
        roadmask = map_at(
            maps,
            g["city"][t],
            pos[:, None, None]
            + unit[:, None, None] * np.arange(0, 26, 5)[None, :, None, None]
            + ortho[:, None, None] * np.array([-4, 0, 4])[None, None, :, None],
        )
        look = current[static(current) & (current[:, 10] >= 3), 13:15]
        rel = look[None] - pos[:, None]
        along = (rel * unit[:, None]).sum(2)
        across = (rel * ortho[:, None]).sum(2)
        has = (along > 0) & (along < 30) & (abs(across) < 8)
        context = np.column_stack(
            [
                has.sum(1),
                np.where(has, along, 50).min(axis=1, initial=50),
                np.linalg.norm(rel, axis=2).min(axis=1, initial=50),
            ]
        )
        tracks = defaultdict(list)
        for u in range(t + 1, t + 5):
            for child in part(g, "boxes", u):
                if first_frame[child[0]] > t:
                    tracks[child[0]].append(child)
        labels = []
        for seq in tracks.values():
            a = np.stack(seq)
            support = np.flatnonzero(a[:, 10] >= 3)
            if len(support) and static(a).all():
                k = support[0]
                if np.linalg.norm(a[:, 13:15] - a[k, 13:15], axis=1).max() <= 0.75:
                    labels.append(a[k])
        any_hit = np.zeros(len(pos), bool)
        if labels:
            b0 = np.stack(labels)
            r = b0[None, :, 13:15] - pos[:, None, :]
            ahead = (r * unit[:, None]).sum(2)
            lateral = (r * ortho[:, None]).sum(2)
            car, obj = np.where((ahead > 0) & (ahead <= 25) & (abs(lateral) <= 5))
            for c, q in zip(car, obj):
                target = b0[q]
                edges.append(
                    [
                        len(rows) + c,
                        target[0],
                        target[1],
                        ahead[c, q],
                        lateral[c, q],
                        (g["time"][first_frame[target[0]]] - g["time"][t]) * 1.0e-6,
                    ]
                )
                any_hit[c] = True
        for c, car in enumerate(actors):
            rows.append(
                [
                    t,
                    car[0],
                    any_hit[c],
                    *geom[c],
                    *roadmask[c].ravel(),
                    *context[c],
                    lon[c],
                    lat[c],
                    abs(lat[c]),
                    abs(lon[c]),
                ]
            )
    data = np.array(rows)
    ids = data[:, 0].astype(int)
    print(
        "actors,frames,unique cars,positives",
        len(rows),
        len(np.unique(ids)),
        len(np.unique(data[:, 1])),
        int(data[:, 2].sum()),
        flush=True,
    )
    np.savez(
        W / "traffic.npz",
        frame=ids,
        track=data[:, 1].astype(int),
        y=data[:, 2].astype(bool),
        x=data[:, 3:].astype("f"),
        edges=np.array(edges),
        logs=g["logs"][ids],
        scene=g["scene"][ids],
        fold=folds(g["logs"], g["city"])[ids],
        city=g["city"][ids],
    )


if __name__ == "__main__":
    extract()
