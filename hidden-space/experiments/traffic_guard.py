"""Post-hoc exposure diagnostics. Require absence of a direct return in the projected box."""

import numpy as np
import pandas as pd
from common import W, OUT, get, bundle, part
from features import project, scan
from labels import in_box, crop_ok
from score import compare


def annotate():
    s, g, j, _ = bundle()
    source = {k: i for i, k in enumerate(j)}
    d = get("sparse_traffic")
    records = []
    for ix, uid, *_ in d["edges"]:
        k = d["frame"][int(ix)]
        i = source[k]
        for q in range(k + 1, k + 5):
            b = part(g, "boxes", q)
            b = b[(b[:, 0] == uid) & (b[:, 10] >= 3)].astype(float)
            if len(b):
                break
        assert len(b) == 1
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][q]
        b[:, 3:6] = b[:, 3:6] @ m[:3, :3].T + m[:3, 3]
        b[:, 9] += np.arctan2(m[1, 0], m[0, 0])
        clear = []
        low = []
        for z in (i, i - 1, i - 2):
            if z < 0 or s["scene"][z] != s["scene"][i]:
                clear.append(False)
                low.append(False)
                continue
            high, ground, r = scan(s, z)
            delta = np.linalg.inv(g["pose"][k]) @ g["pose"][j[z]]
            xy = np.vstack([project(high, delta), project(r, delta)])
            clear.append(crop_ok(b, delta)[0] and not in_box(b, xy)[0])
            low.append(not in_box(b, project(ground, delta))[0])
        records.append(
            [
                clear[0],
                all(clear),
                clear[0] and low[0],
                all(clear) and all(low),
                np.linalg.norm(b[0, 3:5]),
            ]
        )
    np.save(W / "traffic_guard.npy", np.array(records))


def evaluate():
    data = get("sparse_traffic")
    scores = get("sparse_traffic_scores")
    logs, idx, code = np.unique(data["logs"], return_index=True, return_inverse=True)
    city = np.where(data["city"][idx] == "boston-seaport", "boston", "singapore")
    ties = np.random.default_rng(732).random(len(code))
    order = {}
    for name in scores:
        ids = np.lexsort((ties, -scores[name], code))
        starts = np.cumsum(np.r_[0, np.bincount(code)[:-1]])
        rank = np.argsort(ids) - starts[code]
        order[name] = rank + 1
    edge = data["edges"]
    frames = edge[:, 0].astype(int)
    guard = np.load(W / "traffic_guard.npy")
    counts = np.bincount(code)
    masks = dict(
        all=np.ones(len(frames), bool),
        now=guard[:, 0] > 0,
        now_low=guard[:, 2] > 0,
        history=guard[:, 1] > 0,
        history_low=guard[:, 3] > 0,
        now30=(guard[:, 0] > 0) & (guard[:, 4] <= 30),
        far=guard[:, 4] > 30,
        unknown=(guard[:, 0] > 0) & (data["x"][frames, 31] == 0),
    )
    res = []
    for key, mask in masks.items():
        f = frames[mask]
        uid, first, inv = np.unique(
            edge[mask, 1], return_index=True, return_inverse=True
        )
        c = code[f[first]]
        n = np.bincount(c, minlength=len(logs))
        for k in (1, 5, 10):
            sel = {
                name: np.bincount(
                    inv[r[f] <= counts[code[f]] * k // 100], minlength=len(uid)
                )
                > 0
                for name, r in order.items()
            }
            for left, right in (
                ("sensor", "map"),
                ("sensor", "pose"),
                ("sensor_plain", "pose"),
                ("sensor_plain", "sensor"),
                ("sensor_motion", "sensor"),
                ("context", "map"),
            ):
                a, b = sel[left], sel[right]

                def tally(m):
                    return np.bincount(c[m], minlength=len(logs))

                stats = compare(
                    city, n, tally(a), tally(b), tally(a & ~b), tally(~a & b)
                )
                res.append(dict(sample=key, percent=k, model=left, ref=right, **stats))
    out = pd.DataFrame(res)
    out.to_csv(OUT / "traffic_guard.csv", index=False, float_format="%.7f")
    print(
        out.query("percent==5 and model=='sensor'")[
            ["sample", "n", "left", "right", "delta", "lo", "hi"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    annotate()
    evaluate()
