"""Substitute sensor measurements for the privileged static neighbours, at matched timestamps."""

import numpy as np
from common import W, bundle, get
from features import scan
from traffic_score import estimate, evaluate


def prepare():
    s, _, j, _ = bundle()
    d = get("traffic")
    inside = np.isin(d["frame"], j)
    h = {k: x[inside] for k, x in d.items() if k != "edges"}
    edges = d["edges"]
    keep = inside[edges[:, 0].astype(int)]
    h["edges"] = edges[keep].copy()
    h["edges"][:, 0] = np.cumsum(inside)[h["edges"][:, 0].astype(int)] - 1
    features = []
    source = {k: i for i, k in enumerate(j)}
    scan_ids = np.array([source[k] for k in h["frame"][h["edges"][:, 0].astype(int)]])
    h["edges"][:, 5] -= np.maximum(0, s["lag"][scan_ids].max(axis=1)) * 1.0e-6
    assert np.all(h["edges"][:, 5] > 0)
    assert np.all(np.diff(h["frame"]) >= 0)
    for f in np.unique(h["frame"]):
        ix = np.where(h["frame"] == f)[0]
        i = source[f]
        high, _, rad = scan(s, i)
        pos = h["x"][ix, :2]
        heading = h["x"][ix, 8:10]
        lengths = h["x"][ix, 3]
        items = []
        for cloud in (high, rad):
            rel = cloud[None, :, :2] - pos[:, None, :]
            a = np.einsum("nkd,nd->nk", rel, heading)
            b = rel[:, :, 1] * heading[:, 0:1] - rel[:, :, 0] * heading[:, 1:2]
            use = (a > lengths[:, None] / 2 + 1) & (a < 30) & (np.abs(b) < 8)
            for gate in (use, use & (np.abs(b) <= 5)):
                items.extend(
                    [
                        gate.sum(1),
                        np.where(gate, a, 50).min(axis=1, initial=50),
                        np.where(gate, np.abs(b), 50).min(axis=1, initial=50),
                    ]
                )
        features.append(np.column_stack(items))
    h["sensor"] = np.vstack(features)
    np.savez(W / "sparse_traffic.npz", **h)
    return h


if __name__ == "__main__":
    data = prepare()
    scores = estimate(data)
    np.savez(W / "sparse_traffic_scores.npz", **scores)
    evaluate(data, scores, "sparse_")
