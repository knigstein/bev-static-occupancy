"""Full validation of the frozen 20/30/50 disagreement candidate."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .baseline_ablation import load_blend, stack
from .baseline_audit import MASK, file_sha, verify_npz
from .data import roles, rows
from .local_run import validation
from .search import OUT
from .reconstruct import decode, hard_test, v2_test
from .submit import generate
from .check_zip import check_zip

WEIGHTS = (0.20, 0.30, 0.50)
REPORT = OUT / "validation_203050.json"


def blend(arrays, ids):
    return {
        i: sum(w * a[i] for w, a in zip(WEIGHTS, arrays.values(), strict=True))
        for i in ids
    }


def run(e2_val):
    info = rows("val")
    ids = list(range(len(info)))
    arrays, _, control, _ = load_blend(info, ids, e2_val, "prob")
    candidate = blend(arrays, ids)

    def fit(fit_ids, queries, full, truth, priors, frames, meta):
        return stack(fit_ids, queries, full, truth, priors, frames, meta, arrays)

    report = validation(
        "mask",
        True,
        compare_direct=True,
        ensemble_val=control,
        direct_correct=fit,
        candidate_val=candidate,
    )
    if report["threshold"] != 0.385:
        raise ValueError(
            "Reproduced control threshold differs from the production .385"
        )
    comparison = report["direct_comparison"]
    report.update(
        weights=WEIGHTS,
        e2_val=str(e2_val),
        e2_val_sha256=file_sha(e2_val),
        gain_floor=0.003,
        qualifies=comparison["all_val"]["calibrated_delta"] >= 0.003
        and comparison["audit"]["calibrated_delta"] > 0,
    )
    REPORT.write_text(json.dumps(report, indent=2))
    print("Qualifies:", report["qualifies"], flush=True)


def build(e2_val, fb_test, e2_test, out):
    report = json.loads(REPORT.read_text())
    cmp = report["direct_comparison"]
    if (
        not report["qualifies"]
        or not report["overlap_oof"]
        or tuple(report["weights"]) != WEIGHTS
        or cmp["all_val"]["calibrated_delta"] < 0.003
        or cmp["audit"]["calibrated_delta"] <= 0
    ):
        raise ValueError("20/30/50 failed the validation gate")
    if file_sha(e2_val) != report["e2_val_sha256"]:
        raise ValueError("E2 val differs from validated input")
    if out.exists():
        raise FileExistsError(out)

    train, val, test = rows("train"), rows("val"), rows("test")
    fit = [i for i, role in enumerate(roles(train, val)) if role == "overlap"]
    arrays, _, _, proxy = load_blend(val, fit, e2_val, "prob")
    offset = len(val)
    test_ids = list(range(offset, offset + len(test)))
    arrays["v2"].update(zip(test_ids, v2_test(test).values(), strict=True))

    inputs = json.loads((OUT / "baseline_ensemble_replay.json").read_text())["inputs"]
    for name, source in [("FB", fb_test), ("E2", e2_test)]:
        if file_sha(source) != inputs[name]["sha256"]:
            raise ValueError(f"{name} test differs from the exact mask replay")
        verify_npz(source, "prob", test, "test")
        with np.load(source, allow_pickle=False) as data:
            p = data["prob"].reshape(len(test), 188, 126).astype("f4")
        arrays[name].update(zip(test_ids, p, strict=True))

    hard = {offset + i: p for i, p in hard_test(MASK, test).items()}
    geometry = decode(fit, test_ids, arrays["v2"], proxy, hard)
    if any(not np.array_equal(geometry[i] >= 0.365, hard[i]) for i in test_ids):
        raise ValueError("Decoded geometry did not preserve the reference mask")

    def fit_correct(fit_ids, queries, full, truth, priors, frames, meta):
        return stack(fit_ids, queries, full, truth, priors, frames, meta, arrays)

    generate(
        train,
        val,
        test,
        fit,
        blend(arrays, fit),
        {i - offset: p for i, p in blend(arrays, test_ids).items()},
        {"threshold": cmp["threshold"], "mode": "broad"},
        out,
        fit_correct=fit_correct,
        geometry_p={i - offset: p for i, p in geometry.items()},
    )
    check = check_zip(out, MASK)
    (OUT / "submission_check_203050.json").write_text(json.dumps(check, indent=2))
    print(check, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2-val", type=Path, required=True)
    parser.add_argument("--submit", type=Path)
    parser.add_argument("--fb-test", type=Path)
    parser.add_argument("--e2-test", type=Path)
    args = parser.parse_args()
    if args.submit and (args.fb_test is None or args.e2_test is None):
        parser.error("--submit requires --fb-test and --e2-test")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        if args.submit:
            build(args.e2_val, args.fb_test, args.e2_test, args.submit)
        else:
            run(args.e2_val)
