"""Validation and local ZIP for limited inputs: v2 plus a thresholded ensemble."""

import json
from pathlib import Path
import argparse
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from .data import gt, roles, rows, proxy, preview_v2, ROOT
from .refine import registered, temporal, compose, folds, calibrate
from .correct import context, boost
from .align import load_candidates, pick, propose
from .search import OUT
from .reconstruct import decode, v2_test, hard_test
from .run import measure, uncertainty
from .submit import generate


def val_inputs(ids):
    info = rows("val")
    v2 = preview_v2(ROOT / "export_probs.zip", info, ids)
    raw = proxy(Path.home() / "Downloads", info, ids)
    return v2, raw


def correct(fit, queries, p, truth, priors, info, meta):
    return boost(
        fit, queries, p, {i: truth[i] for i in fit}, priors, info, meta, "context"
    )


def finish(tr, v, p, h, ids, cache):
    edges = registered(p, v, ids)
    t = temporal(p, edges, "broad")
    refs = pick(propose(tr, v, p, cache))
    print(
        "accepted",
        len(refs),
        "place references and",
        sum(int(np.any(t[i] != p[i])) for i in ids),
        "temporal maps",
        flush=True,
    )
    return compose(p, h, t, tr, refs)


def validation(
    method,
    full,
    compare_direct=False,
    ensemble_val=None,
    direct_correct=None,
    candidate_val=None,
):
    if compare_direct and (method != "mask" or not full):
        raise ValueError("Direct comparison requires full mask validation")
    if ensemble_val is not None and not compare_direct:
        raise ValueError(
            "Verified ensemble is used only for the paired direct comparison"
        )
    if candidate_val is not None and (not compare_direct or ensemble_val is None):
        raise ValueError("Candidate blend requires the verified ensemble control")
    tr, v = rows("train"), rows("val")
    r = roles(tr, v)
    parts = {
        s: [i for i, k in enumerate(r) if k == s]
        for s in ["select", "overlap", "calibrate", "audit"]
    }
    fit = parts["overlap"]
    ids = sorted(fit + parts["select"]) if not full else list(range(len(v)))
    queries = [i for i in ids if i not in fit]
    v2, raw = val_inputs(ids)
    mask_source = raw if ensemble_val is None else ensemble_val
    hard = {i: mask_source[i] >= 0.365 for i in ids}
    truth = {i: gt(v[i]) for i in fit}
    priors = context(ids)
    meta = np.load(OUT / "val_meta.npy")
    source = v2 if method == "v2" else raw
    base_t = 0.325 if method == "v2" else 0.365
    # The corrector sees true probabilities on overlap, exactly as in final training.
    # The decoder can only see the hard decision and v2 for each held-out row.
    p = v2.copy() if method == "v2" else decode(fit, queries, v2, raw, hard)
    h = correct(fit, queries, {**source, **p}, truth, priors, v, meta)
    if full:
        for train, held in folds(fit, v):
            if method != "v2":
                p.update(decode(train, held, v2, raw, hard))
            inputs = {**source, **{i: p[i] for i in held}}
            h.update(correct(train, held, inputs, truth, priors, v, meta))
    print(method, "corrected", len(h), flush=True)
    cache = load_candidates()
    if full:
        cache.update(
            {
                int(k): a
                for k, a in json.loads(
                    (OUT / "candidates_remaining.json").read_text()
                ).items()
            }
        )
    if sorted(h) != sorted(cache):
        raise ValueError("incomplete match cache")
    if compare_direct:
        edges = registered(p, v, ids)
        refs = pick(propose(tr, v, p, cache))
        q = compose(p, h, temporal(p, edges, "broad"), tr, refs)
        fit_direct = direct_correct or correct
        candidate_source = mask_source if candidate_val is None else candidate_val
        direct_h = fit_direct(fit, queries, candidate_source, truth, priors, v, meta)
        for train, held in folds(fit, v):
            direct_h.update(
                fit_direct(train, held, candidate_source, truth, priors, v, meta)
            )
        direct = compose(
            candidate_source,
            direct_h,
            temporal(candidate_source, edges, "broad"),
            tr,
            refs,
        )
    else:
        q = finish(tr, v, p, h, sorted(h), cache)
    truth.update({i: gt(v[i]) for i in queries})
    report = dict(
        method=method,
        overlap_oof=full,
        baseline_threshold=base_t,
        control="65/35 simulated hard mask" if method != "v2" else "v2",
    )
    t = calibrate(q, truth, parts["calibrate"]) if full else 0.365
    report["threshold"] = t
    if full:
        parts["all_val"] = ids
        parts["fresh"] = queries
    for k, ii in parts.items() if full else [("select", queries)]:
        base = measure(source, truth, ii, base_t)
        ref = measure(raw, truth, ii, 0.365)
        pred = measure(q, truth, ii, t)
        report[k] = dict(
            base=base,
            proxy=ref,
            candidate=pred,
            delta=pred["iou"] - base["iou"],
            vs_proxy=pred["iou"] - ref["iou"],
            groups=uncertainty(v, source, q, truth, ii, t, base_threshold=base_t),
        )
        print(k, report[k]["delta"], report[k]["vs_proxy"], flush=True)
    if compare_direct:
        if ensemble_val is not None:
            report["control"] = (
                "45/25/30 mask, 65/35 CPU training for reconstructed control"
            )
            for k, ii in parts.items():
                report[k]["ensemble_452530"] = measure(ensemble_val, truth, ii, 0.365)
                report[k]["reconstructed_at_0385"] = measure(q, truth, ii, 0.385)
        direct_t = calibrate(direct, truth, parts["calibrate"])
        report["direct_comparison"] = {"threshold": direct_t}
        for k, ii in parts.items():
            fixed = measure(direct, truth, ii, t)
            recalibrated = measure(direct, truth, ii, direct_t)
            ref_iou = report[k]["candidate"]["iou"]
            report["direct_comparison"][k] = dict(
                production_threshold=measure(direct, truth, ii, 0.385),
                fixed=fixed,
                fixed_delta=fixed["iou"] - ref_iou,
                calibrated=recalibrated,
                calibrated_delta=recalibrated["iou"] - ref_iou,
                groups=uncertainty(v, q, direct, truth, ii, direct_t, base_threshold=t),
            )
            print("direct", k, recalibrated["iou"] - ref_iou, flush=True)
    return report


def qualify(report):
    if not report.get("overlap_oof") or report.get("method") != "mask":
        raise ValueError("Expected OOF validation for masked inputs")
    if not report["all_val"]["delta"] >= 0.003 or not report["audit"]["delta"] > 0:
        raise ValueError("Insufficient gain on validation")
    if not 0.315 <= report["threshold"] <= 0.415:
        raise ValueError("Invalid calibrated threshold")


def build(folder, out):
    report = json.loads((OUT / "local_mask_full.json").read_text())
    qualify(report)
    if out is not None and out.exists():
        raise FileExistsError(out)
    tr, v, t = rows("train"), rows("val"), rows("test")
    if len(t) != 2000:
        raise ValueError("test count")
    fit = [i for i, r in enumerate(roles(tr, v)) if r == "overlap"]
    fit_v2, raw = val_inputs(fit)
    inputs = v2_test(t)
    original = hard_test(folder, t)
    # Keep test and val keys disjoint for the mask decoder.
    shift = len(v)
    ids = [i + shift for i in range(len(t))]
    estimated = decode(
        fit,
        ids,
        {**fit_v2, **{i + shift: p for i, p in inputs.items()}},
        raw,
        {i + shift: b for i, b in original.items()},
    )
    test_p = {i: estimated[i + shift] for i in range(len(t))}
    print("Reconstructed, checked 2000 masks", flush=True)
    return generate(
        tr,
        v,
        t,
        fit,
        raw,
        test_p,
        dict(report, kind="context", mode="broad"),
        out,
        wait_seconds=600,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["v2", "mask"])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--submit", type=Path)
    parser.add_argument(
        "--folder", type=Path, default=ROOT / "submission_v2_fb_e2_45_25_30_0365"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.submit:
        if args.method != "mask" or args.full:
            parser.error("submit takes the mask mode and a saved full report")
        with threadpool_limits(limits=3):
            build(args.folder, args.submit)
        return
    stage = "full" if args.full else "select"
    path = OUT / f"local_{args.method}_{stage}.json"
    if path.exists():
        raise FileExistsError(path)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=2):
        report = validation(args.method, args.full)
    path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
