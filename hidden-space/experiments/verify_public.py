"""Rebuild the principal contrasts from aggregate recording counts, without private files."""

from argparse import ArgumentParser
from functools import lru_cache
import hashlib
from pathlib import Path
import os

for key in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def load(name):
    path = OUT / (name + ".csv")
    if name.endswith("_logs") and not path.exists():
        path = OUT / "logs" / (name + ".csv.gz")
    return pd.read_csv(path)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=3e-6)


@lru_cache(None)
def bootstrap(labels):
    labels = np.array(labels)
    r = np.random.default_rng(58011)
    mat = np.zeros((5000, len(labels)))
    for v in np.unique(labels):
        col = labels == v
        n = col.sum()
        mat[:, col] = r.multinomial(n, np.repeat(1 / n, n), 5000)
    return mat


def interval(d, m=1):
    strata = d["city"] if "city" in d else d["city_group"]
    w = bootstrap(tuple(strata))
    n = w @ d.n.to_numpy()
    valid = n > 0
    x = w @ (d.left - d.right).to_numpy()
    return np.percentile(100 * x[valid] / n[valid], [2.5 / m, 100 - 2.5 / m])


def confirmatory():
    for row in load("held_contrasts").itertuples():
        d = load(row.source + "_logs")
        part = d[
            (d.k == 10)
            & (d.group == row.group)
            & (d.model == row.model)
            & (d.ref == row.ref)
        ].sort_values("log")
        assert len(part) == 14 and part.log.is_unique
        for x in ("n", "left", "right", "gain", "loss"):
            close(part[x].sum(), getattr(row, x))
        close(interval(part, row.family), [row.lower, row.upper])
    print("9 held contrasts, including family adjustments, reproduced")


def grouped(file, keys, ci=False):
    raw = load(file + "_logs")
    result = load(file)
    if file.startswith("external_"):
        result = result[result.k == 10]  # Only k=10 has per-recording exports.
    if "pooled" in result.get("city", pd.Series(dtype=str)).values:
        result = result[result.city == "pooled"]
    fields = [k for k in ["n", "left", "right", "gain", "loss"] if k in raw.columns]
    if "gain" in fields:
        close(raw.left - raw.right, raw.gain - raw.loss)
    assert (raw.left >= 0).all() and (raw.right >= 0).all()
    assert (raw.left <= raw.n + 1e-9).all() and (raw.right <= raw.n + 1e-9).all()
    groups = raw.groupby(keys, sort=False)
    summary = groups[fields].sum().sort_index()
    final = result.set_index(keys).sort_index()
    assert final.index.equals(summary.index), file
    close(summary.to_numpy(), final[fields].to_numpy())
    close(
        final.delta.to_numpy(),
        100 * (summary.left - summary.right).to_numpy() / summary.n.to_numpy(),
    )
    if ci:
        for k, block in groups:
            key = k[0] if len(keys) == 1 and isinstance(k, tuple) else k
            row = final.loc[key]
            close(interval(block), [row.lo, row.hi])
    return len(result)


def history():
    for model in ("fold", "full", "city", "18", "725", "cnn_held", "cnn_oof"):
        v = load(model + "_mechanism")
        close(v.net, v.H - v.G)
        close(v.net, v.quota_mean + v.rank_mean)
        for k, d in v.groupby("k"):
            n = 1224 if model in ("full", "cnn_held") else 6800
            assert d.G_slots.sum() == d.H_slots.sum() == n * k
    x = load("fold_mechanism").query("k==10")
    assert x.net.sum() == 181 and x.G.sum() == 4111
    x = load("obstruction").set_index("group")
    for a, b in [("blocker", "other"), ("known", "unknown")]:
        close(
            (x.loc[a] + x.loc[b])[["n", "left", "right", "net"]],
            x.loc["all", ["n", "left", "right", "net"]],
        )
    print(
        "Fixed-budget partitions, counterfactual decompositions and blocker identities verified"
    )


def geometry():
    v = load("opening")
    close(v.iou, v.hits / (v.open + v.predicted - v.hits))
    for name in ["nu", "val", "train"]:
        d = load("sight_" + name + "_logs")
        for row in load("sight_" + name).itertuples():
            block = d[(d.tau == row.tau) & (d.subset == row.subset)]
            scores = []
            for m in (row.model, row.ref):
                s = block[block.model == m]
                scores.append(s.hit.sum() / (s.predicted + s.opened - s.hit).sum())
            close(scores, [row.iou, row.ref_iou])
            close(100 * (scores[0] - scores[1]), row.delta)
    raw = load("ground_logs")
    for row in load("ground").itertuples():
        d = raw[
            (raw.group == row.group)
            & (raw.policy == row.policy)
            & (raw.endpoint == row.endpoint)
            & (raw.model == row.model)
        ]
        close(
            d[["checks", "ref_checks", "hits", "ref_hits"]].sum(),
            [row.checks, row.ref_checks, row.hits, row.ref_hits],
        )
        if row.policy != "raw":
            close(d.checks, d.ref_checks)
        w = bootstrap(tuple(d.city))
        a = (w @ d.hits.to_numpy()) / (w @ d.checks.to_numpy())
        b = (w @ d.ref_hits.to_numpy()) / (w @ d.ref_checks.to_numpy())
        close(np.percentile(100 * (a - b), [2.5, 97.5]), [row.lo, row.hi])
    print("Ray IoU, 2D transfer, 120 sensor outcomes and their intervals reproduced")


def run():
    for line in (ROOT / "protocols" / "plans.sha256").read_text().splitlines():
        value, name = line.split()
        assert (
            hashlib.sha256((ROOT / "protocols" / name).read_bytes()).hexdigest()
            == value
        )
    for file, expected in [
        ("priority_logs", (34, 12, 22)),
        ("priority_city_logs", (23, 19, 26)),
    ]:
        frame = load(file).query(
            "policy == 'sector' and group == 'objects' and model == 'first' and ref == 'fixed'"
        )
        diff = frame.left - frame.right
        assert tuple(int(t.sum()) for t in [diff > 0, diff < 0, diff == 0]) == expected
        if file == "priority_logs":
            loo = 100 * (diff.sum() - diff) / (frame.n.sum() - frame.n)
            close(np.round([loo.min(), loo.max()], 2), [8.41, 10.02])
    confirmatory()
    history()
    geometry()
    n = 0
    for path in sorted(OUT.glob("priority*.csv")):
        if path.stem.endswith("_logs"):
            continue
        n += grouped(path.stem, ["policy", "group", "model", "ref"], True)
    for tag in ["fold", "city"]:
        n += grouped(
            "sector_" + tag, ["split", "offset", "k", "endpoint", "model", "ref"], True
        )
        n += grouped(
            "channels_" + tag,
            ["split", "goal", "group", "policy", "k", "endpoint", "model", "ref"],
        )
        n += grouped(
            "acquisition_" + tag,
            ["split", "goal", "group", "k", "endpoint", "model", "ref"],
        )
    for name in ["nu", "train", "val"]:
        n += grouped("anchors_" + name, ["data", "group", "model", "ref"], True)
        n += grouped("behind_" + name, ["data", "group", "k", "model", "ref"])
        n += grouped("external_" + name, ["sample", "group", "k", "model", "ref"])
    n += grouped("factor", ["data", "group", "model", "ref"])
    n += grouped(
        "stationary", ["group", "sample", "endpoint", "policy", "model", "ref"], True
    )
    n += grouped(
        "sensor", ["goal", "group", "endpoint", "policy", "model", "ref"], True
    )
    n += grouped("obstruction", ["group"], True)
    n += grouped("witness", ["split", "group", "threshold", "model", "ref"], True)
    for key in ["fold_test", "cnn_oof_test", "uncover"]:
        n += grouped(key, ["mode", "group", "k", "model", "ref"])
    print(n, "additional paired comparisons verified from aggregate rows")
    for key in [
        "priority",
        "priority_city",
        "priority_other",
        "stationary",
        "sensor",
        "obstruction",
        "fold_test",
        "cnn_oof_test",
    ]:
        assert (OUT / (key + ".csv")).stat().st_size > 0
    print("PASS. Input geometry and model inference need the private data workflow.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUT)
    OUT = parser.parse_args().results
    run()
