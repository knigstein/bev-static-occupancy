"""Check the reported comparisons from aggregate counts using the standard library."""

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
PARTS = ("select", "overlap", "calibrate", "audit")
COUNTS = ("tp", "fp", "fn")


def iou(row):
    if any(type(row[k]) is not int or row[k] < 0 for k in COUNTS):
        raise ValueError("Expected nonnegative integer cell counts")
    score = row["tp"] / sum(row[k] for k in COUNTS)
    check(score, row["iou"])
    return score


def check(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Expected {expected}, computed {actual}")


def verify(filename):
    run = json.loads((RESULTS / filename).read_text())
    candidate = run["direct_comparison"]
    print(f"\n{filename}   thresholds {run['threshold']} / {candidate['threshold']}")
    print("split        control   candidate       gain")
    deltas = {}
    for split in (*PARTS, "fresh", "all_val"):
        control = iou(run[split]["candidate"])
        score = iou(candidate[split]["calibrated"])
        deltas[split] = score - control
        check(deltas[split], candidate[split]["calibrated_delta"])
        print(f"{split:10}  {control:.6f}   {score:.6f}  {deltas[split]:+.6f}")
    for split, parts in [
        ("all_val", PARTS),
        ("fresh", ("select", "calibrate", "audit")),
    ]:
        for table, field in [(run, "candidate"), (candidate, "calibrated")]:
            for key in COUNTS:
                check(
                    sum(table[p][field][key] for p in parts), table[split][field][key]
                )
    passed = deltas["all_val"] >= 0.003 and deltas["audit"] > 0
    if "qualifies" in run and run["qualifies"] != passed:
        raise ValueError("Release decision differs from recorded decision")
    print("Release criterion met:", passed)
    return run


if __name__ == "__main__":
    first = verify("baseline_disagreement_full_452530.json")
    second = verify("validation_203050.json")
    for split in PARTS:
        if first[split]["candidate"] != second[split]["candidate"]:
            raise ValueError("Control mismatch on " + split)
    sweep = json.loads((RESULTS / "sweep_weights_452530.json").read_text())
    winner = max(sweep["results"], key=iou)
    if winner["weights"] != second["weights"]:
        raise ValueError("Full validation used different weights")
    check(
        iou(winner), iou(second["direct_comparison"]["select"]["production_threshold"])
    )
