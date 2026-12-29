"""Collect prediction arrays, then compute comparisons on paired recordings."""

import sys
import numpy as np
import pandas as pd
from common import get, OUT, T
from fit import arr
from score import Evaluation, choose
from anticipate import select_cases
from neighbours import diagnostics


def sweep(task, seed=3121, kind="fold"):
    d = get("frames")
    folds = (d["city"] == "boston-seaport").astype(int) if kind == "city" else d["fold"]
    result = {}
    use = np.ones(len(folds), bool) if kind != "full" else folds == 0
    for k in np.unique(folds[use]):
        test = folds == k
        block = get(f"sweep_{kind}_{task}_{seed}_{k}")
        for name, x in block.items():
            if name not in result:
                result[name] = np.full((len(folds), T), np.nan, "f")
            result[name][test] = x
    for name, x in result.items():
        assert np.isfinite(x[use][arr("available")[use]]).all(), name
    return {k: v[use] for k, v in result.items()}


def neural(task, seeds, mode):
    assert mode in ("held", "oof")
    fold = get("frames", "fold")["fold"]
    use = fold == 0 if mode == "held" else np.ones(len(fold), bool)
    key = "current" if task == "labels" else "future"
    data = {}
    for k in np.unique(fold[use]):
        tag = "held" if k == 0 else "fold" + str(k)
        for model in ("G", "H", "V", "M"):
            names = [model] if model != "M" else ["M", "Mcv"]
            blobs = [get(f"cnn_{tag}_{model}_{seed}") for seed in seeds]
            for m in names:
                field = key if m != "Mcv" else "cv_" + key
                pred = np.mean([b[field] for b in blobs], axis=0)
                data.setdefault(m, np.full((len(fold), T), np.nan, "f"))[fold == k] = (
                    pred
                )
    for name, x in data.items():
        x[~arr("available")] = -np.inf
        data[name] = x[use]
    return data


def prepare(spec):
    mode = "held" if spec in ("full", "cnn_held") or spec.startswith("held_") else "oof"
    if spec == "cnn_held" or spec == "cnn_oof":
        from neural import SEEDS

        a, b = [neural(t, SEEDS, mode) for t in ("labels", "future")]
    elif spec.startswith(("held_", "oof_")):
        seed = int(spec.split("_")[1])
        a, b = [neural(t, [seed], mode) for t in ("labels", "future")]
    else:
        kind = spec if spec in ("full", "city") else "fold"
        seed = 3121 if not spec.isdigit() else int(spec)
        a, b = [sweep(t, seed, kind) for t in ("labels", "future")]
        if spec == "fold":
            for tag in ("ahead", "ahead2", "first2", "enter"):
                for key, x in sweep(tag).items():
                    b[tag + "_" + key] = x
    return mode, a, b


def summary(spec):
    mode, current, early = prepare(spec)
    e = Evaluation(mode)
    score = {**current, **{"E" + k: v for k, v in early.items()}}
    pairs = [
        ("H", "G"),
        ("M", "V"),
        ("M", "Mcv"),
        ("M", "H"),
        ("V", "H"),
        ("EG", "G"),
        ("EH", "H"),
        ("EH", "EG"),
        ("EM", "EV"),
        ("EM", "EMcv"),
        ("EM", "EH"),
        ("EV", "EH"),
        ("EG", "EC"),
        ("EG", "ESimple"),
        ("EHigh", "EG"),
        ("EHistoryHigh", "EHigh"),
        ("High", "G"),
        ("HistoryHigh", "High"),
        ("EG", "Eahead_G"),
        ("EG", "Eenter_G"),
        ("ESimple", "Eahead_Simple"),
        ("EH", "Eenter_H"),
        ("EH", "Eahead_H"),
        ("Efirst2_G", "Eahead2_G"),
        ("Efirst2_H", "Eahead2_H"),
        ("Eahead_G", "G"),
        ("Eahead_H", "H"),
    ]
    pairs = [(a, b) for a, b in pairs if a in score and b in score]
    o, f, groups = select_cases(e)
    for k in [10]:
        take = choose(score, k, e.available)
        e.cells(take, pairs, k, True)
        hits = {m: t[f, o["tile"]] for m, t in take.items()}
        for group in (
            "all",
            "guard",
            "guard_small",
            "guard_traffic",
            "guard_multi",
            "guard_1s",
            "static2",
            "prior_clear",
        ):
            mask = groups[group]
            _, first, inv = np.unique(
                o["id"][mask], return_index=True, return_inverse=True
            )
            any_hit = {
                m: np.bincount(inv[h[mask]], minlength=len(first)) > 0
                for m, h in hits.items()
            }
            e.measure(
                f[mask][first],
                any_hit,
                pairs,
                "early_" + group,
                k,
                regions=group in ("guard", "all"),
            )
        e.save(spec + "_test")
    if spec in ("fold", "cnn_oof"):
        subset = {
            k: score[v]
            for k, v in [
                ("G", "EG"),
                ("current_G", "G"),
                ("M", "EM"),
                ("V", "EV"),
                ("H", "EH"),
            ]
        }
        extra = []
        if spec == "fold":
            subset.update(
                C=score["EC"], Simple=score["ESimple"], Ahead=score["Eahead_G"]
            )
            extra = [("G", "C"), ("G", "Simple"), ("G", "Ahead")]
        diagnostics(
            Evaluation(mode),
            subset,
            [("G", "current_G"), ("M", "V"), ("H", "G")] + extra,
            spec + "_slices",
            True,
        )
    rows = pd.DataFrame(e.rows)
    z = rows.query("city=='pooled' and group in ['cells','early_guard']")
    print(
        spec,
        z.query(
            "(group=='cells' and model in ['H','M'] or group=='early_guard' and model in ['EG','EH','EM','Efirst2_G','EHigh'])"
        )[["group", "model", "ref", "n", "left", "right", "delta", "lo", "hi"]]
        .round(2)
        .to_string(index=False),
    )
    return z.assign(experiment=spec)


if __name__ == "__main__":
    tables = [summary(name) for name in sys.argv[1:]]
    if len(tables) > 1:
        pd.concat(tables).to_csv(
            OUT / "replications.csv", index=False, float_format="%.7f"
        )
