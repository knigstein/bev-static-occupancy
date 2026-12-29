"""Exploratory refits. Each row receives scores only from models trained on other logs."""

import sys
from time import monotonic
import numpy as np
from common import W, get, T
from fit import arr, estimate, design, FAMILIES


def inputs(name, mask):
    if name == "High":
        # Position, map, high/radar neighbourhoods and angular shadow, no ground variables.
        z = design("CDS", mask)
        return z[:, list(range(17)) + [-1]]
    if name == "HistoryHigh":
        z = design("CDSH", mask)
        keep = list(range(17)) + [22]
        for base in (23, 37):
            keep.extend(base + k for k in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11))
        return z[:, keep]
    if name == "Simple":
        # Position, mask, explicit angular shadow.
        z = design("CDS", mask)
        return z[:, list(range(9)) + [-1]]
    return design(FAMILIES[name], mask)


def run(seed=3121, kind="fold", frac=6, models=None, tasks=("labels", "future")):
    source = get("frames")
    if kind == "fold":
        assignment = source["fold"]
    elif kind == "city":
        assignment = (source["city"] == "boston-seaport").astype(int)
    elif kind == "full":
        assignment = source["fold"]
    else:
        raise ValueError(kind)
    for task in tasks:
        y = get(task, "y")["y"]
        use = arr("available")
        draw = np.random.default_rng(seed).integers(frac, size=y.shape) == 0
        start = monotonic()
        for group in [0] if kind == "full" else np.unique(assignment):
            test = assignment == group
            assert not set(source["logs"][test]) & set(source["logs"][~test])
            train = (~test[:, None]) & use & (draw | y)
            predict = test[:, None] & use
            file = W / f"sweep_{kind}_{task}_{seed}_{group}.npz"
            out = {}
            if file.exists():
                with np.load(file) as z:
                    out = {k: z[k] for k in z.files}
            for key in models or [
                "C",
                "Simple",
                "G",
                "H",
                "V",
                "M",
                "High",
                "HistoryHigh",
            ]:
                if key in out:
                    continue
                x = inputs(key, train)
                fit = estimate(seed).fit(x, y[train])
                del x
                z = inputs(key, predict)
                p = np.full((test.sum(), T), -np.inf, "f")
                p[use[test]] = fit.predict_proba(z)[:, 1]
                out[key] = p
                if key == "M":
                    z[:, -6:] = 0
                    alt = p.copy()
                    alt[use[test]] = fit.predict_proba(z)[:, 1]
                    out["Mcv"] = alt
                np.savez(file, **out)
                print(
                    seed,
                    kind,
                    task,
                    group,
                    key,
                    round(monotonic() - start, 1),
                    flush=True,
                )
                del z


if __name__ == "__main__":
    for experiment in sys.argv[1:]:
        if experiment == "refit":
            for seed in (18, 725):
                run(seed, "fold", models=["G", "H", "V", "M"])
        elif experiment == "full":
            run(3121, "full", 1, ["C", "G", "H", "V", "M"])
        else:
            run(kind=experiment)
