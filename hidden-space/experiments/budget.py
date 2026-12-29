"""Trade-off between finding current centres and anticipating later annotations."""

import sys
import numpy as np
import pandas as pd
from common import get, OUT
from score import Evaluation, choose
from anticipate import select_cases


def lists(e, base, other, slots=(1, 2, 3, 5, 10)):
    a = e.available
    rand = np.random.default_rng(107).random(a.shape)

    def order(z):
        return np.lexsort((rand, -z), axis=1)

    base_rank = order(base).argsort(axis=1)
    out = {"now": base_rank < 10}
    for name, score in other.items():
        rank = order(score)
        for k in slots:
            keep = base_rank < 10 - k
            in_pool = ~np.take_along_axis(keep, rank, axis=1)
            nxt = (np.cumsum(in_pool, axis=1) <= k) & in_pool
            take = keep.copy()
            np.put_along_axis(take, rank, nxt | ~in_pool, axis=1)
            assert np.all(take.sum(1) == 10) and np.all(take <= a)
            out[name + str(k)] = take
    return out


def run(mode):
    e = Evaluation(mode)
    s = get(mode + "_scores", "H", "G")
    u = get("first_" + mode + "_scores", "G", "C", "H")
    picks = lists(
        e, s["H"], dict(First=u["G"], Location=u["C"], Current=s["G"], FirstH=u["H"])
    )
    assert np.array_equal(picks["First10"], choose(u, 10, e.available)["G"])
    pairs = [(m, "now") for m in picks if m != "now"]
    pairs += [("First2", m + "2") for m in ("Current", "Location", "FirstH")]
    e.cells(picks, pairs, 10)
    current = get("labels", "y")["y"][e.test]
    future = get("future", "y")["y"][e.test]
    o, f, groups = select_cases(e)
    hits = {m: v[f, o["tile"]] for m, v in picks.items()}
    results = {}
    for group in ("guard", "all", "guard_small"):
        mask = groups[group]
        uid, idx, inv = np.unique(o["id"][mask], return_index=True, return_inverse=True)
        leads = {}
        for m, v in hits.items():
            lead = np.zeros(len(uid))
            np.maximum.at(lead, inv, v[mask] * o["seconds"][mask])
            leads[m] = lead
        results[group] = leads
        e.measure(
            f[mask][idx],
            {m: v > 0 for m, v in leads.items()},
            pairs,
            "future_" + group,
            10,
        )
    rows = []
    for m, v in picks.items():
        z = results["guard"][m]
        rows.append(
            dict(
                model=m,
                checks=v.sum(),
                changes=(v & ~picks["now"]).sum(),
                current=(current & v).sum(),
                future=(future & v).sum(),
                either=((current | future) & v).sum(),
                current_lost=(current & picks["now"] & ~v).sum(),
                current_gained=(current & v & ~picks["now"]).sum(),
                objects_ahead=(results["all"][m] > 0).sum(),
                guard_n=len(z),
                guard_ahead=(z > 0).sum(),
                guard1s=(z >= 1).sum(),
                lead_seconds_zero_miss=z.mean(),
            )
        )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / (mode + "_trade.csv"), index=False, float_format="%.7f")
    e.save(mode + "_trade_pairs")
    print(
        d[
            d.model.isin(
                [
                    "now",
                    "First1",
                    "First2",
                    "First3",
                    "First5",
                    "First10",
                    "Location2",
                    "Current2",
                    "Current10",
                ]
            )
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for case in sys.argv[1:]:
        run(case)
