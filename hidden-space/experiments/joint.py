"""Offline cost of prioritising emerging evidence. No learned thresholds on held data."""

import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from common import OUT, get
from score import Evaluation, choose
from summary import prepare, sweep
from anticipate import select_cases


def arm(cur, early, pool):
    tie = np.random.default_rng(107).random(pool.shape)

    def order(s):
        return np.lexsort((tie, -np.where(pool, s, -np.inf)), axis=1)

    def fill(a, prefix, k):
        selected = rank < prefix
        perm = order(a)
        rest = ~np.take_along_axis(selected, perm, axis=1)
        take = (np.cumsum(rest, axis=1) <= k) & rest
        np.put_along_axis(selected, perm, take | ~rest, axis=1)
        assert (selected.sum(1) == prefix + k).all() and not (selected & ~pool).any()
        return selected

    rank = order(cur).argsort(axis=1)
    groups = dict(now=rank < 10, extra_now=rank < 11)
    for key, v in early.items():
        groups[key + "_reserve"] = fill(v, 8, 2)
        groups[key + "_extra"] = fill(v, 10, 1)
        groups[key + "_only"] = fill(v, 0, 10)
        for w in (0.5, 1, 2, 4, 8):
            groups[key + "_" + str(w)] = fill(cur + w * v, 0, 10)
    return groups


def convert(z, cnn, weight):
    if cnn:
        return expit(z - np.log(weight))
    y = np.clip(z, 0, 1)
    return y / (6 - 5 * y)


def run(spec):
    mode, a, b = prepare(spec)
    cnn = spec.startswith("cnn")
    e = Evaluation(mode)
    cur = convert(a["H"], cnn, 12)
    earlier = dict(first=convert(b["G"], cnn, 48), current=convert(a["G"], cnn, 12))
    if not cnn:
        earlier.update(enter=convert(b["enter_G"], False, 48))
    else:
        earlier.update(history=convert(b["H"], True, 48))
    take = arm(cur, earlier, e.available)
    if spec == "fold":
        for name in ("combined", "inclusive"):
            picks = choose(sweep(name), 10, e.available)
            take.update({name + "_" + key: v for key, v in picks.items()})
    assert np.array_equal(take["now"], choose({"H": a["H"]}, 10, e.available)["H"])
    present = get("labels", "y")["y"][e.test]
    future = get("future", "y")["y"][e.test]
    obj, f, groups = select_cases(e)
    rows = []
    for name, v in take.items():
        budget = int(v[0].sum())
        ref = "extra_now" if budget == 11 else "now"
        p = take[ref]
        counts = dict(
            strategy=name,
            checks=v.sum(),
            changed=(v & ~p).sum(),
            current=(v & present).sum(),
            gained=(v & ~p & present).sum(),
            lost=(p & ~v & present).sum(),
            next_cells=(v & future).sum(),
            union=(v & (present | future)).sum(),
        )
        if name != ref:
            for category, y in (
                ("current", present),
                ("next_cells", future),
                ("union", present | future),
            ):
                ix = np.nonzero(e.available & y)
                e.measure(
                    ix[0], {name: v[ix], ref: p[ix]}, [(name, ref)], category, budget
                )
        for group in ("all", "guard", "guard_small", "guard_1s"):
            mask = groups[group]
            ids, idx, inv = np.unique(
                obj["id"][mask], return_index=True, return_inverse=True
            )
            sel = {}
            for m, x in ((name, v), (ref, p)):
                hit = x[f[mask], obj["tile"][mask]]
                sel[m] = np.bincount(inv[hit], minlength=len(ids)) > 0
            counts[group] = sel[name].sum()
            if name != ref:
                e.measure(f[mask][idx], sel, [(name, ref)], group, budget)
        rows.append(counts)
    e.save("joint_" + spec + "_pairs")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / ("joint_" + spec + ".csv"), index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        run(spec)
