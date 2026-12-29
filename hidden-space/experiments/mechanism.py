"""Does history mostly reassign checks or rerank within the same observable strata?"""

import sys
import numpy as np
import pandas as pd
from common import OUT, get
from fit import arr
from summary import prepare
from score import Evaluation, choose, weights


def run(spec):
    if spec == "held":
        mode = "held"
        current = get("held_scores", "G", "H")
    else:
        mode, current, _ = prepare(spec)
    e = Evaluation(mode)
    past = arr("past")[e.test]
    crop = arr("crop")[e.test]
    group = np.where(crop, past.astype(int), 2)
    tie = np.random.default_rng(107).random(group.shape)
    p = get("labels", "y")["y"][e.test]
    f, tile = np.nonzero(p & e.available)
    valid = group[f, tile]
    results = []
    for k in (1, 5, 10, 20):
        pick = choose({m: current[m] for m in ("G", "H")}, k, e.available)
        for quota, sorter in [("G", "H"), ("H", "G")]:
            out = np.zeros_like(e.available)
            for t in range(3):
                sub = e.available & (group == t)
                rank = np.lexsort(
                    (tie, -np.where(sub, current[sorter], -np.inf)), axis=1
                )
                lim = (pick[quota] & sub).sum(axis=1)
                sub_take = np.argsort(rank, axis=1) < lim[:, None]
                assert np.all(sub_take <= sub)
                out |= sub_take
            assert np.array_equal(out.sum(axis=1), pick["G"].sum(axis=1))
            pick[quota + sorter] = out
        hits = {key: v[f, tile] for key, v in pick.items()}
        pairs = [("H", "G"), ("GH", "G"), ("H", "GH"), ("HG", "G"), ("H", "HG")]
        stats = []
        for i, label in enumerate(("none", "memory", "incomplete")):
            mask = valid == i
            e.measure(f, hits, pairs, label, k, mask, regions=False)
            cols = e.ids[f[mask]]
            n = np.bincount(cols, minlength=len(e.city))
            adv = np.bincount(
                cols,
                weights=hits["H"][mask].astype(float) - hits["G"][mask],
                minlength=len(n),
            )
            stats.append((n, adv))
            counts = {m: ((group == i) & v).sum() for m, v in pick.items()}
            totals = {m: h[mask].sum() for m, h in hits.items()}
            quota_first = totals["HG"] - totals["G"]
            quota_last = totals["H"] - totals["GH"]
            quota = (quota_first + quota_last) / 2
            results.append(
                dict(
                    experiment=spec,
                    k=k,
                    group=label,
                    n=mask.sum(),
                    G_slots=counts["G"],
                    H_slots=counts["H"],
                    **totals,
                    net=totals["H"] - totals["G"],
                    quota_first=quota_first,
                    quota_last=quota_last,
                    quota_mean=quota,
                    rank_mean=totals["H"] - totals["G"] - quota,
                )
            )
        w = weights(tuple(e.city))
        (n0, d0), (n1, d1) = stats[:2]
        ok = (w @ n0 > 0) & (w @ n1 > 0)
        interaction = 100 * ((w[ok] @ d1) / (w[ok] @ n1) - (w[ok] @ d0) / (w[ok] @ n0))
        lo, hi = np.percentile(interaction, [2.5, 97.5])
        for r in results[-3:]:
            r.update(
                interaction=100 * (d1.sum() / n1.sum() - d0.sum() / n0.sum()),
                lo=lo,
                hi=hi,
            )
    e.save(spec + "_routing_checks")
    x = pd.DataFrame(results)
    print(x.query("k==10").round(2).to_string(index=False), flush=True)
    x.to_csv(OUT / (spec + "_mechanism.csv"), index=False, float_format="%.7f")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
