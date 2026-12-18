"""Controlled auxiliary-model simulation. Linear128 stands in for unavailable E2 validation."""

import json
import numpy as np
import cv2
from threadpoolctl import threadpool_limits
from .data import ROOT, local_members, stored_arrays, check, gt
from .followup import inputs, OUT, BASE, SEEDS, compose, places, measure, uncertainty
from .reconstruct import decode
from .refine import temporal


def auxiliary(v, keys):
    path = ROOT / "export_probs.zip"
    _, a, b, _, _ = next(
        r
        for r in local_members(path)
        if r[0] == "lss_linear128/val_probabilities.npz" and r[4]
    )
    reader = stored_arrays(
        path,
        {
            name: (x, y)
            for name, x, y, m, ok in local_members(path, a, b)
            if not m and ok
        },
    )
    if not np.array_equal(
        reader("frame", (len(v),), "<i8"), [int(r["header_ts"]) for r in v]
    ):
        raise ValueError("frame order")
    p = reader("prob", (len(v), 1, 188, 126), "<f4")
    return {i: check(p[i, 0]) for i in keys}


def evaluate():
    tr, v, fit, ids, _, raw, *_ = inputs()
    keys = fit + ids
    with np.load(OUT / "stack_select.npz") as z:
        assert keys == z["keys"].tolist()
        v2 = dict(zip(keys, z["v2"]))
    aux = auxiliary(v, keys)
    mixed = {i: (0.45 * v2[i] + 0.30 * aux[i]) / 0.75 for i in keys}
    full = {i: 0.75 * mixed[i] + 0.25 * ((raw[i] - 0.65 * v2[i]) / 0.35) for i in keys}
    hard = {i: full[i] >= 0.365 for i in ids}
    truth = {i: gt(v[i]) for i in ids}
    logs, (_, edges) = json.loads((OUT / "research_cache.json").read_text())
    h = dict(
        zip(
            ids,
            np.mean([np.load(OUT / f"priority_{BASE}_{s}.npy") for s in SEEDS], axis=0),
        )
    )
    stats = {"mask": measure(full, truth, ids, 0.365)}
    for name, x in [("v2", v2), ("v2_linear", mixed), ("oracle", None)]:
        p = (
            decode(fit, ids, x, full, hard)
            if x is not None
            else {i: full[i] for i in ids}
        )
        err = 0
        total = 0
        for i in ids:
            assert np.array_equal(p[i] >= 0.365, hard[i])
            m = (truth[i] != 255) & (abs(full[i] - 0.365) < 0.15)
            err += float(abs(p[i][m] - full[i][m]).sum())
            total += int(m.sum())
        q = places(
            compose(p, h, temporal(p, edges, "broad"), tr, {}), tr, logs, "relax"
        )[0]
        if name == "v2":
            ref = q
        stats[name] = dict(
            mae=err / total,
            **measure(q, truth, ids, 0.385),
            **uncertainty(v, ref, q, truth, ids, 0.385, 0.385),
        )
        print(name, err / total, stats[name]["iou"], stats[name]["paired_95"])
    (OUT / "third_view.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        evaluate()
