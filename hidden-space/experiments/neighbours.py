"""Independent diagnostics on first appearances. Current annotations here define strata only."""

import numpy as np
import sys
import pandas as pd
from scipy.spatial import cKDTree
from common import get, W, bundle, part
from fit import arr
from labels import in_box, static
from features import project, scan
from anticipate import select_cases
from score import Evaluation, choose


def extract():
    s, g, j, qi = bundle()
    d = get("future")
    extra = np.full((len(d["f"]), 4), np.inf)
    for f in np.unique(d["f"]):
        ix = np.where(d["f"] == f)[0]
        i = qi[f]
        k = j[i]
        box = part(g, "boxes", k)
        box = box[static(box)]
        cc = np.where(box[:, 1] == 8, 0, np.where(box[:, 1] == 11, 1, 2))
        xy = np.column_stack([d["cx"][ix], d["cy"][ix]])
        delta = np.linalg.norm(xy[:, None] - box[:, 3:5], axis=2)
        other = cc != d["cat"][ix, None]
        extra[ix, 0] = np.where(other, np.inf, delta).min(axis=1, initial=np.inf)
        extra[ix, 1] = np.where(other | (box[:, 10] < 3), np.inf, delta).min(
            axis=1, initial=np.inf
        )
        extra[ix, 2] = delta.min(axis=1, initial=np.inf)
        future_boxes = {}
        for u in range(k + 1, k + 5):
            b = part(g, "boxes", u).astype(float)
            m = np.linalg.inv(g["pose"][k]) @ g["pose"][u]
            b[:, 3:5] = project(b[:, 3:6], m)
            b[:, 9] += np.arctan2(m[1, 0], m[0, 0])
            for a in b[b[:, 10] >= 3]:
                future_boxes.setdefault(a[0], a)
        b = np.stack([future_boxes[v] for v in d["id"][ix]])
        np.testing.assert_allclose(b[:, 3:5], xy, atol=1e-5)
        low = []
        for a in range(i - 2, i + 1):
            m = np.linalg.inv(g["pose"][k]) @ g["pose"][j[a]]
            low.append(project(scan(s, a)[1], m))
        extra[ix, 3] = in_box(b, np.vstack(low))
    np.save(W / "neighbour.npy", extra)


def spatial(mode, by_scene):
    frm = get("frames")
    pos = get("tracks", "pose")["pose"][frm["j"], :2, 3]
    dist = np.full(len(pos), np.inf)
    for c in np.unique(frm["city"]):
        for k in np.unique(frm["fold"]) if by_scene else [-1]:
            if by_scene:
                train, te = frm["fold"] != k, frm["fold"] == k
            else:
                train, te = mode.train, mode.test
            train = train & (frm["city"] == c)
            te = te & (frm["city"] == c)
            if te.any() and train.any():
                dist[te] = cKDTree(pos[train]).query(pos[te])[0]
    return dist


def diagnostics(e, scores, pairs, name, full=False):
    data = get("future")
    idx = e.test[data["f"]] & arr("available")[data["f"], data["tile"]]
    d = arr("neighbour")[idx]
    o, f, groups = select_cases(e)
    keep = groups["guard"]
    dist = spatial(e, full)
    q = choose(scores, 10, e.available)
    hits = {key: z[f, o["tile"]] for key, z in q.items()}
    uid, first, inv = np.unique(o["id"][keep], return_index=True, return_inverse=True)

    def collapsed(mask):
        return np.bincount(inv[mask[keep]], minlength=len(uid)) > 0

    success = {m: collapsed(v) for m, v in hits.items()}
    ff = f[keep][first]
    all_ids = np.ones(len(uid), bool)

    def add(mask, n):
        e.measure(ff, success, pairs, n, 10, mask)

    add(all_ids, "unique")
    for key, i in [("barrier", 0), ("cone", 1), ("parked", 2)]:
        add(o["cat"][keep][first] == i, key)
    for col, prefix in enumerate(("label", "visible", "any")):
        for metres in (4, 6, 8):
            near = collapsed(d[:, col] <= metres)
            add(near, f"{prefix}_near{metres}")
            add(~near, f"{prefix}_far{metres}")
    scenes = np.unique(e.d["scene"][ff])
    keys, si, sc = np.unique(e.d["scene"][ff], return_inverse=True, return_index=True)
    assert len(scenes) == len(keys)
    scene_hits = {
        m: np.bincount(sc[z], minlength=len(keys)) > 0 for m, z in success.items()
    }
    e.measure(ff[si], scene_hits, pairs, "scene", 10)
    e.measure(
        ff, {key: z[keep][first] for key, z in hits.items()}, pairs, "first_query", 10
    )
    for n, mask in dict(
        no_low=d[:, 3] == 0,
        long2=(o["seconds"] >= 1) & (o["seen"] >= 2),
        remote20=dist[o["f"]] >= 20,
        known20=dist[o["f"]] < 20,
        long_clear=(o["seconds"] >= 1) & (o["seen"] >= 2) & (o["all_clear"] == 1),
        multiple=(e.d["nactor"][f] >= 2),
        solo=(e.d["nactor"][f] == 0),
        shadow=groups["guard_shadow"],
    ).items():
        v = collapsed(mask)
        e.measure(
            ff, {m: collapsed(z & mask) for m, z in hits.items()}, pairs, n, 10, v
        )
    e.save(name)
    if not full:
        df = pd.DataFrame(e.rows)
        print(
            df.query("model=='G' and ref=='current_G' and city=='pooled'")[
                ["group", "n", "left", "right", "delta"]
            ]
            .round(2)
            .to_string(index=False)
        )


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        if mode == "extract":
            extract()
            continue
        s = get("first_" + mode + "_scores", "G", "C", "M", "H", "Mcv", "V")
        s["current_G"] = get(mode + "_scores", "G")["G"]
        diagnostics(
            Evaluation(mode),
            s,
            [("G", "current_G"), ("G", "C"), ("M", "Mcv"), ("M", "V"), ("H", "G")],
            mode + "_neighbours",
        )
