"""Score held-aside earlier timestamps relative to the first scene annotations."""

import numpy as np
import pandas as pd
import sys
from common import OUT, get
from fit import arr
from score import Evaluation, choose, PAIRS


def select_cases(e):
    data = get("future")
    ix = data["f"], data["tile"]
    test = e.test[data["f"]]
    ok = test & arr("available")[ix]
    o = {k: z[ok] for k, z in data.items() if k != "y"}
    f = np.cumsum(e.test)[o["f"]] - 1
    ix = o["f"], o["tile"]
    guard = (o["guard"] == 1) & (o["crop"] == 1) & arr("crop")[ix] & ~arr("past")[ix]
    small = o["cat"] != 2
    supported = o["seen"] >= 2
    groups = dict(
        all=np.ones(len(f), bool),
        guard=guard,
        static2=guard & supported,
        prior_clear=guard & (o["all_clear"] == 1),
        empty_now=o["clear"] == 1,
        no_crop=(o["guard"] == 1) & ~arr("past")[ix],
        small=small,
        guard_edge=guard & (o["radius"] <= 30),
        guard_small=guard & small,
        guard_barrier=guard & (o["cat"] == 0),
        guard_cone=guard & (o["cat"] == 1),
        guard_parked=guard & ~small,
        guard_traffic=guard & (e.d["nactor"][f] > 0),
        guard_solo=guard & (e.d["nactor"][f] == 0),
        guard_multi=guard & (e.d["nactor"][f] >= 2),
        guard_shadow=guard & (arr("S")[ix][:, -1] > 2),
        guard_1s=guard & (o["seconds"] >= 1),
    )
    return o, f, groups


def evaluate(e, scores, pairs, name, budgets=(1, 5, 10, 20)):
    o, f, groups = select_cases(e)
    timing = []
    y = get("future", "y")["y"][e.test] & e.available
    positive = np.nonzero(y)
    for k in budgets:
        take = choose(scores, k, e.available)
        hits = {m: v[f, o["tile"]] for m, v in take.items()}
        cell_hits = {m: v[positive] for m, v in take.items()}
        e.measure(positive[0], cell_hits, pairs, "cells", k)
        for group, mask in groups.items():
            if k != 10 and group not in ("all", "guard"):
                continue
            e.measure(f, hits, pairs, group, k, mask)
            if group not in ("all", "guard", "guard_small", "static2"):
                continue
            uid, idx, inv = np.unique(
                o["id"][mask], return_index=True, return_inverse=True
            )
            logits = {}
            for m, v in hits.items():
                lead = np.zeros(len(uid))
                np.maximum.at(lead, inv, v[mask] * o["seconds"][mask])
                logits[m] = lead > 0
                timing.append(
                    dict(
                        mode=e.mode,
                        k=k,
                        group=group,
                        model=m,
                        instances=len(uid),
                        hit=(lead > 0).sum(),
                        seconds_zero_miss=lead.mean(),
                        seconds_given_hit=lead[lead > 0].mean()
                        if (lead > 0).any()
                        else np.nan,
                        hit_over_1s=(lead >= 1).sum(),
                        frames=len(e.test[e.test]),
                        checks=take[m].sum(),
                        all_positive_cells_found=cell_hits[m].sum(),
                        empty_frames=(~y.any(1)).sum(),
                    )
                )
            e.measure(f[mask][idx], logits, pairs, "unique_" + group, k)
    e.save(name)
    pd.DataFrame(timing).to_csv(
        OUT / (name + "_time.csv"), index=False, float_format="%.7f"
    )


def run(mode):
    e = Evaluation(mode)
    scores = get("first_" + mode + "_scores")
    alt = get(mode + "_scores")
    pairs = PAIRS.copy()
    pairs.extend([("G", "C"), ("C", "current_G")])
    for key in ["G", "H", "M"]:
        scores["current_" + key] = alt[key]
        pairs.append((key, "current_" + key))
    pairs.append(("current_H", "current_G"))
    evaluate(e, scores, pairs, "early_" + mode)
    print(
        pd.DataFrame(e.rows)
        .query("group=='unique_guard' and k==10 and city=='pooled'")[
            ["model", "ref", "n", "left", "right", "delta", "lo", "hi"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        run(mode)
