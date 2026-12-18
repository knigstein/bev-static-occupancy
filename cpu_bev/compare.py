"""Preselect CPU refinements on select only, with a test-compatible masked alternative."""

import json
from pathlib import Path
import numpy as np
import cv2
from threadpoolctl import threadpool_limits
from .data import rows, roles, proxy, gt, ROOT, preview_v2
from .run import predict, measure, uncertainty
from .correct import boost, context
from .search import OUT
from .align import pick, amend


def mask_project(p, b):
    # p is v2, b is a stronger ensemble mask. Preserve the latter at t=.365.
    return np.where(
        b,
        0.365 + np.maximum(0, p - 0.365) * 0.68 + 0.048,
        0.317 - np.maximum(0, 0.365 - p) * 0.75,
    ).astype("f4")


def summary(info, p, q, g, ids):
    before = measure(p, g, ids, 0.365)
    after = measure(q, g, ids, 0.365)
    return dict(
        delta=after["iou"] - before["iou"],
        base=before,
        alt=after,
        groups=uncertainty(info, p, q, g, ids, 0.365),
    )


def main(kind="context"):
    tr, v = rows("train"), rows("val")
    parts = roles(tr, v)
    ids = [i for i, r in enumerate(parts) if r == "select"]
    fit = [i for i, r in enumerate(parts) if r == "overlap"]
    a = fit + ids
    raw = proxy(Path.home() / "Downloads", v, a)
    z = preview_v2(ROOT / "export_probs.zip", v, a)
    g = {i: gt(v[i]) for i in a}
    priors = context(a)
    meta = np.load(OUT / "val_meta.npy")
    out = {}

    def test(name, q):
        res = summary(v, raw, q, g, ids)
        print(
            name,
            round(res["delta"], 6),
            np.round(res["groups"]["paired_95"], 5),
            round(res["groups"]["worst_leave_one_day_out"], 6),
            flush=True,
        )
        out[name] = res

    for name, p in [
        ("full", raw),
        ("masked", {i: mask_project(z[i], raw[i] >= 0.365) for i in a}),
    ]:
        h = boost(fit, ids, p, g, priors, v, meta, kind)
        tmp, _ = predict(tr, v, ids, p, "temporal", 10)
        for w in [0.50, 0.75, 1.0]:
            q = {i: (1 - w) * p[i] + w * h[i] for i in ids}
            test(f"{name} {w}", q)
            enhanced = {i: np.clip(q[i] + tmp[i] - p[i], 0, 1) for i in ids}
            test(f"{name} {w} +temporal", enhanced)
            if name == "full":
                logs = json.loads((OUT / "joint.json").read_text())["logs"]
                pairs = pick(logs)
                test(f"{name} {w} +both", amend(enhanced, tr, pairs, 0.28))
        if kind == "texture":
            break
    (OUT / ("combined.json" if kind == "context" else "texture.json")).write_text(
        json.dumps(out, indent=2)
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        main()
