"""Project the first supported annotations into earlier frames for evaluation and training labels."""

from functools import lru_cache
import numpy as np
from common import W, T, bundle, part, cells
from features import project, scan
from labels import static, in_box, crop_ok


def run():
    s, g, j, qi = bundle()
    start = {}
    for k in range(len(g["time"])):
        for v in part(g, "boxes", k)[:, 0]:
            start.setdefault(int(v), k)
    at = []
    y = np.zeros((len(qi), T), bool)
    any_future = np.zeros_like(y)
    repeat_first = np.zeros_like(y)
    repeat_any = np.zeros_like(y)

    @lru_cache(12)
    def observations(i):
        return scan(s, i)

    for f, i in enumerate(qi):
        k = j[i]
        pose = np.linalg.inv(g["pose"][k])
        final = s["time"][i] + max(0, s["lag"][i].max())
        tracks = {}
        for u in range(k + 1, k + 5):
            assert g["time"][u] > final and g["scene"][u] == g["scene"][k]
            b = part(g, "boxes", u).astype(float)
            rot = pose @ g["pose"][u]
            b[:, 3:6] = b[:, 3:6] @ rot[:3, :3].T + rot[:3, 3]
            b[:, 9] += np.arctan2(rot[1, 0], rot[0, 0])
            for z in b:
                v = int(z[0])
                tracks.setdefault(v, []).append((u, z))
        chosen = []
        timing = []
        for v, z in tracks.items():
            u, data = zip(*z)
            b = np.stack(data)
            good = np.flatnonzero(b[:, 10] >= 3)
            if not len(good) or not static(b).all():
                continue
            a = good[0]
            if (
                np.linalg.norm(b[:, 3:5] - b[a, 3:5], axis=1).max() > 0.75
                or cells(b[a : a + 1, 3:5])[0] < 0
            ):
                continue
            candidate = cells(b[a : a + 1, 3:5])[0]
            any_future[f, candidate] = True
            if len(z) >= 2:
                repeat_any[f, candidate] = True
            if start[v] <= k:
                continue
            if len(z) >= 2:
                repeat_first[f, candidate] = True
            chosen.append(b[a])
            timing.append(
                [
                    (g["time"][u[0]] - final) * 1.0e-6,
                    (g["time"][u[a]] - final) * 1.0e-6,
                    len(z),
                    u[0] - k,
                ]
            )
        if not chosen:
            continue
        b = np.stack(chosen)
        tile = cells(b[:, 3:5])
        n = len(b)
        y[f, tile] = True
        guard = np.ones(n, bool)
        crop = np.ones(n, bool)
        clear = np.ones(n, bool)
        narrow = np.ones(n, bool)
        all_clear = np.ones(n, bool)
        for h in range(i, -1, -1):
            if s["scene"][h] != s["scene"][i]:
                break
            hi, _, r = observations(h)
            m = pose @ g["pose"][j[h]]
            xy = np.vstack([project(hi, m), project(r, m)])
            inside = in_box(b, xy)
            all_clear &= ~inside
            if i - h < 3:
                crop &= crop_ok(b, m)
                guard &= ~inside
                narrow &= ~in_box(b, xy, 0.0)
                if i == h:
                    clear = ~inside
        cat = np.where(b[:, 1] == 8, 0, np.where(b[:, 1] == 11, 1, 2))
        at.append(
            np.column_stack(
                [
                    np.full(n, f),
                    tile,
                    b[:, 0],
                    cat,
                    guard,
                    crop,
                    clear,
                    narrow,
                    all_clear,
                    np.linalg.norm(b[:, 3:5], axis=1),
                    b[:, 3:5],
                    np.array(timing),
                ]
            )
        )
    names = "f tile id cat guard crop clear narrow all_clear radius cx cy seconds support_seconds seen offset".split()
    data = {
        k: v.astype(
            "f" if k in ("radius", "cx", "cy", "seconds", "support_seconds") else "i"
        )
        for k, v in zip(names, np.vstack(at).T)
    }
    assert (y <= any_future).all() and (repeat_first <= y).all()
    for name, m in {
        "ahead": any_future,
        "ahead2": repeat_any,
        "first2": repeat_first,
    }.items():
        np.savez(W / (name + ".npz"), y=m)
    np.savez(W / "future.npz", **data, y=y)


if __name__ == "__main__":
    run()
