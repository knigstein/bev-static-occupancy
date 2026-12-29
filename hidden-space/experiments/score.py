"""Paired comparisons by recording, city-stratified log bootstrap, no point-level output."""

from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from common import get, OUT
from fit import split, arr

PAIRS = [
    ("Road", "C"),
    ("Scan", "C"),
    ("G", "Scan"),
    ("G", "Road"),
    ("H", "G"),
    ("P", "H"),
    ("V", "P"),
    ("M", "V"),
    ("M", "H"),
    ("M", "Mcv"),
    ("Mcv", "V"),
]


def choose(scores, k, available, seed=107):
    ties = np.random.default_rng(seed).random(available.shape)
    out = {}
    for name, x in scores.items():
        assert x.shape == ties.shape
        z = np.where(available, x, -np.inf)
        assert np.all(np.isfinite(z[available]))
        order = np.lexsort((ties, -z), axis=1)
        sel = np.zeros_like(available)
        np.put_along_axis(sel, order[:, :k], True, axis=1)
        out[name] = sel & available
        assert np.array_equal(out[name].sum(1), np.minimum(k, available.sum(1)))
    return out


@lru_cache(None)
def weights(group):
    city = np.array(group)
    rng = np.random.default_rng(58011)
    w = np.zeros((5000, len(group)))
    for c in np.unique(city):
        n = (city == c).sum()
        w[:, city == c] = rng.multinomial(n, np.full(n, 1 / n), len(w))
    return w


def compare(group, n, a, b, plus, minus):
    if not n.sum():
        return {}
    w = weights(tuple(group))
    denom = w @ n
    v = denom > 0
    diff = a - b
    z = 100 * (w @ diff)[v] / denom[v]
    q = np.percentile(z, [1.25, 2.5, 97.5, 98.75])
    loo = n < n.sum()
    sub = 100 * (diff.sum() - diff[loo]) / (n.sum() - n[loo])
    assert np.all(diff == plus - minus)
    return dict(
        logs=len(n),
        contributing=(n > 0).sum(),
        n=n.sum(),
        left=a.sum(),
        right=b.sum(),
        pct_left=100 * a.sum() / n.sum(),
        pct_right=100 * b.sum() / n.sum(),
        gain=plus.sum(),
        loss=minus.sum(),
        delta=100 * diff.sum() / n.sum(),
        lo=q[1],
        hi=q[2],
        lo975=q[0],
        hi975=q[3],
        loo_min=np.min(sub) if len(sub) else np.nan,
        loo_max=np.max(sub) if len(sub) else np.nan,
        positive=(diff > 0).sum(),
        negative=(diff < 0).sum(),
        draws=v.sum(),
    )


class Evaluation:
    def __init__(self, mode, **info):
        self.mode = mode
        self.info = info
        self.all = get("frames")
        self.train, self.test = split(mode)
        self.d = {k: v[self.test] for k, v in self.all.items()}
        self.rows = []
        self.logs = []
        files, j, self.ids = np.unique(
            self.d["logs"], return_index=True, return_inverse=True
        )
        self.city = np.where(
            self.d["city"][j] == "boston-seaport", "boston", "singapore"
        )
        self.available = arr("available")[self.test]
        self.stats = []

    def measure(self, f, hits, pairs, group, budget, mask=None, regions=True):
        if mask is not None:
            f = f[mask]
            hits = {m: v[mask] for m, v in hits.items()}
        codes = self.ids[f]
        n = np.bincount(codes, minlength=len(self.city))

        def count(q):
            return np.bincount(codes[q], minlength=len(n))

        counts = {m: count(y) for m, y in hits.items()}
        for a, b in pairs:
            pos = count(hits[a] & ~hits[b])
            neg = count(~hits[a] & hits[b])
            key = dict(
                mode=self.mode, group=group, k=budget, model=a, ref=b, **self.info
            )
            for c in ("pooled", "boston", "singapore") if regions else ("pooled",):
                ix = (self.city == c) | (c == "pooled")
                metrics = compare(
                    self.city[ix], n[ix], counts[a][ix], counts[b][ix], pos[ix], neg[ix]
                )
                if metrics:
                    self.rows.append(dict(**key, city=c, **metrics))
            for j, c in enumerate(self.city):
                self.logs.append(
                    dict(
                        **key,
                        city=c,
                        log=j,
                        n=n[j],
                        left=counts[a][j],
                        right=counts[b][j],
                        gain=pos[j],
                        loss=neg[j],
                    )
                )

    def cells(self, take, pairs, k, extra=False):
        positive = get("labels", "y")["y"][self.test] & self.available
        f, x = np.nonzero(positive)
        hits = {name: z[f, x] for name, z in take.items()}
        self.measure(f, hits, pairs, "cells", k)
        if extra:
            past = arr("past")[self.test][f, x]
            valid = arr("crop")[self.test][f, x]
            area = self.d["nactor"][f]
            groups = dict(
                memory=past & valid,
                no_memory=~past & valid,
                incomplete=~valid,
                traffic=area > 0,
                no_traffic=area == 0,
                multi=area >= 2,
                shadow=arr("S")[self.test][f, x, -1] > 2,
            )
            for group, mask in groups.items():
                self.measure(f, hits, pairs, group, k, mask)
        for name, p in take.items():
            self.stats.append(
                dict(
                    mode=self.mode,
                    k=k,
                    model=name,
                    frames=len(p),
                    selected=p.sum(),
                    eligible=self.available.sum(),
                    labels=positive.sum(),
                    hits=(p & positive).sum(),
                    frames_no_target=(~positive.any(1)).sum(),
                    **self.info,
                )
            )

    def objects(self, take, pairs, k):
        u = get("labels")
        idx = (
            self.test[u["f"]]
            & (u["supported"] == 1)
            & arr("available")[u["f"], u["tile"]]
        )
        o = {name: v[idx] for name, v in u.items() if name != "y"}
        f = np.cumsum(self.test)[o["f"]] - 1
        tile = o["tile"]
        hits = {m: p[f, tile] for m, p in take.items()}
        fresh = (~arr("past")[o["f"], tile]) & arr("crop")[o["f"], tile]
        guard = (o["guard"] == 1) & (o["crop"] == 1) & fresh
        zero = (o["lidar"] + o["radar"]) == 0
        strict = guard & zero & (o["silent_window"] == 1) & (o["later"] >= 3)
        groups = dict(
            objects=np.ones(len(f), bool),
            barrier=o["cat"] == 0,
            cone=o["cat"] == 1,
            parked=o["cat"] == 2,
            small=o["cat"] != 2,
            small30=(o["cat"] != 2) & (o["radius"] <= 30),
            first=o["first"] == 1,
            no_prior=o["no_prior"] == 1,
            empty_box=o["clear_now"] == 1,
            clear3=o["clear3"] == 1,
            guard=guard,
            guard_small=guard & (o["cat"] != 2),
            zero=zero,
            strict=strict,
            guard_first=guard & (o["first"] == 1),
            guard_zero=guard & zero,
            strict_first=strict & (o["first"] == 1),
            strict_small=strict & (o["cat"] != 2),
        )
        for group, mask in groups.items():
            self.measure(f, hits, pairs, group, k, mask)
        for name, mask in [
            ("unique", groups["objects"]),
            ("unique_guard", guard),
            ("unique_small", groups["small"]),
        ]:
            _, first, inv = np.unique(
                o["id"][mask], return_index=True, return_inverse=True
            )
            single = {
                m: np.bincount(inv[v[mask]], minlength=len(first)) > 0
                for m, v in hits.items()
            }
            self.measure(f[mask][first], single, pairs, name, k)
            self.measure(
                f[mask][first],
                {m: v[mask][first] for m, v in hits.items()},
                pairs,
                name + "_first",
                k,
            )

    def save(self, name):
        for suffix, data in (
            ("", self.rows),
            ("_logs", self.logs),
            ("_counts", self.stats),
        ):
            if data:
                pd.DataFrame(data).to_csv(
                    OUT / (name + suffix + ".csv"), index=False, float_format="%.7f"
                )


def run(mode):
    e = Evaluation(mode)
    scores = get(mode + "_scores")
    for k in (1, 5, 10, 20):
        take = choose(scores, k, e.available)
        e.cells(take, PAIRS, k, k == 10)
        if k == 10:
            e.objects(take, PAIRS, k)
    e.save(mode)
    df = pd.DataFrame(e.rows)
    print(
        df.query("group=='cells' and k==10 and city=='pooled'")[
            [
                "model",
                "ref",
                "n",
                "left",
                "right",
                "pct_left",
                "gain",
                "loss",
                "delta",
                "lo975",
                "hi975",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for case in sys.argv[1:]:
        run(case)
