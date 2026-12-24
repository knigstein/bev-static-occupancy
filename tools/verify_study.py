"""Recompute the public study tables from anonymized counts. Standard library only."""

from pathlib import Path
import json
import math


REPORT = Path(__file__).resolve().parents[1] / "results/study.json"
ORDER = "history phase local boundary temporal retrieval consensus pyramid".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, expected):
    require(
        math.isclose(x, expected, abs_tol=1e-7), f"Computed {x}, recorded {expected}"
    )


def pooled(counts):
    return 100 * counts["tp"] / (counts["tp"] + counts["fp"] + counts["fn"])


def verify(data):
    records = data["releases"]
    rows = {r["id"]: r for r in records}
    require(len(rows) == len(records), "Repeated release")
    ref = rows["C67"]["counts"]
    end = rows["C68"]["counts"]
    meta = data["validation"]
    require(
        0 < meta["scored_frames"] <= meta["frames"]
        and meta["known_cells"] <= meta["frames"] * meta["rows"] * meta["cols"],
        "Invalid coverage",
    )

    def check_counts(c):
        require(
            set(c) == {"tp", "fp", "fn", "tn"}
            and all(type(v) is int and v >= 0 for v in c.values()),
            "Invalid confusion matrix",
        )
        require(sum(c.values()) == meta["known_cells"], "Known cell count mismatch")
        require(c["tp"] + c["fn"] == ref["tp"] + ref["fn"], "Different ground truth")

    for name, r in rows.items():
        scores = (r["public"], r["private"])
        if name == "C68":
            require(
                scores == (None, None),
                "C68 has no recorded platform result in this snapshot",
            )
        else:
            require(
                all(isinstance(x, (int, float)) and 0 <= x <= 100 for x in scores),
                "Invalid platform record",
            )
        if r["counts"] is not None:
            check_counts(r["counts"])
            close(pooled(r["counts"]), r["val_iou_pct"])
    steps = data["ordered_steps"]
    require([s["layer"] for s in steps] == ORDER, "Layer order changed")
    for step in steps:
        check_counts(step["counts"])
        close(pooled(step["counts"]) - pooled(ref), step["delta_pp"])
    require(steps[-1]["counts"] == end, "Final stage mismatch")
    diff = pooled(end) - pooled(ref)
    close(diff, data["donors_pp"]["primary"])
    close(
        steps[5]["delta_pp"] - steps[4]["delta_pp"], data["gallery_control"]["normal"]
    )
    ch = data["changes"]
    require(
        ch["fixed"] + ch["introduced"] == ch["changed_known"],
        "Changed decision mismatch",
    )
    require(
        ch["fixed"] - ch["introduced"] == end["tp"] + end["tn"] - ref["tp"] - ref["tn"],
        "Net correction mismatch",
    )
    require(
        ch["improved_frames"] + ch["worse_frames"] <= meta["scored_frames"],
        "Frame counts exceed support",
    )
    heads = data["heads"]
    for head in heads.values():
        require(
            0 < head["labeled"] <= head["n"] <= meta["frames"], "Invalid frame subset"
        )
        require(
            all(0 <= i <= u <= head["cells"] for i, u in head["tp_union"]),
            "Invalid intersection or union",
        )
        a, b = (100 * i / u for i, u in head["tp_union"])
        close(b - a, head["delta"])
    for key in ("n", "labeled", "cells"):
        require(
            heads["overlap"][key] + heads["no_overlap"][key] == heads["all"][key],
            f"Partition mismatch in {key}",
        )
    for model in range(2):
        for k in range(2):
            require(
                sum(heads[s]["tp_union"][model][k] for s in ("overlap", "no_overlap"))
                == heads["all"]["tp_union"][model][k],
                "Head partition mismatch",
            )
    return diff


def main():
    data = json.loads(REPORT.read_text())
    delta = verify(data)
    print("Validation • occupied IoU from confusion counts")
    for r in data["releases"]:
        if r["counts"] is not None:
            print(f"{r['id']:>6}  {pooled(r['counts']):.5f}%")
    print(f"C67 → C68  {delta:+.5f} pp")
    print("PASS  •  eight cumulative stages and matched camera supports")
    print("Platform values and resampling estimates are historical observations.")


if __name__ == "__main__":
    main()
