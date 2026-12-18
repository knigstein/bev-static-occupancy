"""Select-only sweep of blend weights inside the A3 disagreement corrector."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .align import load_candidates, pick, propose
from .baseline_ablation import load_blend, stack
from .correct import context
from .data import WEIGHTS, gt, roles, rows
from .reconstruct import decode
from .refine import compose, registered, temporal
from .run import measure, uncertainty
from .search import OUT

# v2, FB, E2. Test an intermediate step and both requested v2 weights.
GRID = (
    WEIGHTS,
    (0.35, 0.30, 0.35),
    (0.25, 0.30, 0.45),
    (0.25, 0.35, 0.40),
    (0.25, 0.40, 0.35),
    (0.20, 0.30, 0.50),
    (0.20, 0.35, 0.45),
    (0.20, 0.40, 0.40),
)


def run(e2_path):
    train, val = rows("train"), rows("val")
    split = roles(train, val)
    fit = [i for i, role in enumerate(split) if role == "overlap"]
    ids = [i for i, role in enumerate(split) if role == "select"]
    keys = fit + ids
    arrays, _, original, proxy = load_blend(val, keys, e2_path, "prob")
    truth = {i: gt(val[i]) for i in keys}
    priors = context(keys)
    meta = np.load(OUT / "val_meta.npy")
    decoded = decode(
        fit, ids, arrays["v2"], proxy, {i: original[i] >= 0.365 for i in ids}
    )
    # Hold geometry fixed at the published A3 comparison.
    edges = registered(decoded, val, ids)
    refs = pick(propose(train, val, decoded, load_candidates()))
    saved = json.loads((OUT / "baseline_ablation_452530.json").read_text())["results"]
    control_iou = saved["reconstructed"]["iou"]
    results = []
    for weights in GRID:
        full = {
            i: sum(w * a[i] for w, a in zip(weights, arrays.values(), strict=True))
            for i in keys
        }
        p = {i: full[i] for i in ids}
        h = stack(fit, ids, full, truth, priors, val, meta, arrays)
        q = compose(p, h, temporal(p, edges, "broad"), train, refs)
        score = measure(q, truth, ids, 0.385)
        if weights == WEIGHTS:
            reference = q
            base = score["iou"]
            if abs(base - saved["disagreement"]["iou"]) > 1e-10:
                raise ValueError(f"A3 control failed to reproduce: {base}")
        result = dict(
            weights=weights,
            **score,
            raw=measure(p, truth, ids, 0.365),
            delta_a3=score["iou"] - base,
            delta_reconstructed=score["iou"] - control_iou,
            **uncertainty(val, reference, q, truth, ids, 0.385, 0.385),
        )
        print(weights, round(score["iou"], 6), round(result["delta_a3"], 6), flush=True)
        results.append(result)
    return dict(
        split="select",
        threshold=0.385,
        train_split="overlap",
        reconstructed_iou=control_iou,
        results=results,
        winner=max(results, key=lambda row: row["iou"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2-val", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        report = run(args.e2_val)
    (OUT / "sweep_weights_452530.json").write_text(json.dumps(report, indent=2))
