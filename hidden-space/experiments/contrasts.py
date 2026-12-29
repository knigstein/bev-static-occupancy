"""Family-wise secondary checks and a fixed-quota decomposition."""

import sys
import numpy as np
import pandas as pd
from common import OUT, get
from fit import arr
from score import Evaluation, choose, weights


def intervals(mode):
    tests = [(mode, "cells", "H", "G", 2), (mode, "cells", "M", "V", 2)]
    tests.extend(
        (mode, g, "H", "G", 4) for g in ["memory", "no_memory", "first", "guard"]
    )
    tests.extend(
        ("early_" + mode, "unique_guard", a, b, 3)
        for a, b in [("G", "current_G"), ("H", "current_H"), ("G", "C")]
    )
    values = []
    for file, group, a, b, m in tests:
        d = pd.read_csv(OUT / (file + "_logs.csv"))
        z = d[
            (d.group == group) & (d.model == a) & (d.ref == b) & (d.k == 10)
        ].sort_values("log")
        assert z.log.is_unique and len(z) > 0
        w = weights(tuple(z.city))
        n = w @ z.n.to_numpy()
        v = n > 0
        y = (w @ (z.left - z.right).to_numpy())[v] / n[v] * 100
        low, high = np.percentile(y, [2.5 / m, 100 - 2.5 / m])
        diff = (z.left - z.right).to_numpy()
        loo = 100 * (diff.sum() - diff) / (z.n.sum() - z.n.to_numpy())
        values.append(
            dict(
                source=file,
                group=group,
                model=a,
                ref=b,
                family=m,
                level=100 - 5 / m,
                n=z.n.sum(),
                logs=(z.n > 0).sum(),
                left=z.left.sum(),
                right=z.right.sum(),
                gain=z.gain.sum(),
                loss=z.loss.sum(),
                delta=100 * diff.sum() / z.n.sum(),
                lower=low,
                upper=high,
                loo_min=loo.min(),
                loo_max=loo.max(),
            )
        )
    r = pd.DataFrame(values)
    r.to_csv(OUT / (mode + "_contrasts.csv"), index=False, float_format="%.7f")
    print(r.round(2).to_string(index=False))


def decompose(mode):
    e = Evaluation(mode)
    scores = get(mode + "_scores", "G", "H")
    a = e.available
    take = choose(scores, 10, a)
    valid = arr("crop")[e.test]
    past = arr("past")[e.test]
    groups = np.where(valid, past.astype(int), 2)
    tie = np.random.default_rng(107).random(a.shape)
    dist = {}
    rows = []
    y = get("labels", "y")["y"][e.test]
    for k, name in enumerate(("none", "memory", "incomplete")):
        region = a & (groups == k)
        for model, h in take.items():
            rows.append(
                dict(
                    mode=mode,
                    group=name,
                    model=model,
                    n=region.sum(),
                    selected=(h & region).sum(),
                    positive=(region & y).sum(),
                    hit=(region & y & h).sum(),
                )
            )
        rank = np.lexsort((tie, -np.where(region, scores["H"], -np.inf)), axis=1)
        slots = (take["G"] & region).sum(1)
        dist[k] = np.argsort(rank, axis=1) < slots[:, None]
        assert (dist[k] <= region).all()
    take["Stratified"] = dist[0] | dist[1] | dist[2]
    take["Keep"] = dist[1] | (take["G"] & (groups != 1))
    for v in take.values():
        assert np.all(v.sum(1) == take["G"].sum(1))
    pairs = [("Stratified", "G"), ("H", "Stratified"), ("Keep", "G"), ("Keep", "H")]
    e.cells(take, pairs, 10, True)
    e.objects(take, pairs, 10)
    e.save(mode + "_routing")
    pd.DataFrame(rows).to_csv(OUT / (mode + "_allocation.csv"), index=False)


if __name__ == "__main__":
    for case in sys.argv[1:]:
        intervals(case)
        decompose(case)
