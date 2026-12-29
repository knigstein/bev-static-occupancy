"""Trip-wise out-of-fold actor ranking. Top fractions within each log are offline metrics."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from common import OUT, W, get
from score import compare


def estimate(d, seeds=(94, 321, 805)):
    variants = {
        "pose": 13,
        "map": 31,
        "context": 34,
        "nearness": 0,
        "motion": 38,
        "without_neighbours": 35,
    }
    x = d["x"]
    assert x.shape[1] == 38
    if "sensor" in d:
        variants.update(sensor=0, sensor_motion=0, sensor_plain=0)
    scores = {m: np.zeros(len(x)) for m in [*variants, "neutral"]}
    for k in range(5):
        train = d["fold"] != k
        assert not set(d["logs"][train]) & set(d["logs"][~train])
        for key, p in variants.items():
            z = (
                x[:, :p]
                if key != "without_neighbours"
                else np.column_stack([x[:, :31], x[:, -4:]])
            )
            if key == "nearness":
                z = np.column_stack([x[:, :31], x[:, 33]])
            if key.startswith("sensor"):
                z = np.column_stack(
                    [x[:, : 13 if key == "sensor_plain" else 31], d["sensor"]]
                )
                if key == "sensor_motion":
                    z = np.column_stack([z, x[:, -4:]])
            for seed in seeds:
                # Subsample training logs for a mild bagging control, identical masks across models.
                logs = np.unique(d["logs"][train])
                chosen = np.random.default_rng(seed + 10 * k).choice(
                    logs, round(0.9 * len(logs)), replace=False
                )
                use = np.isin(d["logs"], chosen)
                model = HistGradientBoostingClassifier(
                    max_iter=70,
                    max_leaf_nodes=7,
                    learning_rate=0.08,
                    min_samples_leaf=60,
                    l2_regularization=1,
                    early_stopping=False,
                    random_state=seed,
                )
                model.fit(z[use], d["y"][use])
                scores[key][~train] += model.predict_proba(z[~train])[:, 1] / len(seeds)
                if key == "motion":
                    alt = z[~train].copy()
                    alt[:, -4:] = 0
                    scores["neutral"][~train] += model.predict_proba(alt)[:, 1] / len(
                        seeds
                    )
    scores["braking"] = -x[:, -4].astype(float)
    return scores


def evaluate(d, scores, prefix=""):
    x, y = d["x"], d["y"]
    log, idx, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][idx] == "boston-seaport", "boston", "singapore")
    ties = np.random.default_rng(732).random(len(y))
    edge = d["edges"]
    j = edge[:, 0].astype(int)
    uid, first, inv = np.unique(edge[:, 1], return_index=True, return_inverse=True)
    assert np.all(code[j] == code[j[first]][inv])
    pairs = [
        ("map", "pose"),
        ("context", "map"),
        ("nearness", "map"),
        ("context", "nearness"),
        ("motion", "context"),
        ("motion", "neutral"),
        ("without_neighbours", "map"),
        ("braking", "context"),
    ]
    if "sensor" in scores:
        pairs.extend(
            [
                ("sensor", "map"),
                ("sensor", "pose"),
                ("sensor_plain", "pose"),
                ("sensor_plain", "sensor"),
                ("context", "sensor"),
                ("sensor_motion", "sensor"),
            ]
        )
    rows = []
    details = []
    aps = []
    for key, v in scores.items():
        aps.append(dict(model=key, ap=average_precision_score(y, v), p=y.mean()))
    for k in [1, 5, 10]:
        selections = {}
        for key, v in scores.items():
            take = np.zeros(len(y), bool)
            for a in range(len(log)):
                ii = np.where(code == a)[0]
                order = ii[np.lexsort((ties[ii], -v[ii]))]
                take[order[: int(len(ii) * k / 100)]] = True
            selections[key] = take
        selected = take.sum()
        for group in ("vehicle_frame", "event", "event_small", "lead_1s"):
            if group == "vehicle_frame":
                c = code[y]
                hits = {m: t[y] for m, t in selections.items()}
            else:
                mask = np.ones(len(uid), bool)
                if group == "event_small":
                    mask = np.isin(edge[first, 2], [8, 11])
                time_ok = (
                    (edge[:, 5] >= 1.0)
                    if group == "lead_1s"
                    else np.ones(len(edge), bool)
                )
                mask &= np.bincount(inv[time_ok], minlength=len(uid)) > 0
                c = code[j[first]][mask]
                hits = {
                    m: (np.bincount(inv[t[j] & time_ok], minlength=len(uid)) > 0)[mask]
                    for m, t in selections.items()
                }

            def count(m):
                return np.bincount(c[m], minlength=len(log))

            n = np.bincount(c, minlength=len(log))
            for a, b in pairs:
                va, vb, plus, minus = map(
                    count, (hits[a], hits[b], hits[a] & ~hits[b], ~hits[a] & hits[b])
                )
                info = dict(percent=k, group=group, model=a, ref=b, selected=selected)
                rows.append(dict(**info, **compare(city, n, va, vb, plus, minus)))
                for lidx in range(len(log)):
                    details.append(
                        dict(
                            **info,
                            log=lidx,
                            city=city[lidx],
                            n=n[lidx],
                            left=va[lidx],
                            right=vb[lidx],
                            gain=plus[lidx],
                            loss=minus[lidx],
                        )
                    )
    motion = (x[:, -4] <= -0.5) | (x[:, -2] >= 0.5)
    support = []
    for title, ok in [
        ("all", np.ones(len(j), bool)),
        ("brake_or_turn", motion[j]),
        ("turn", x[j, -2] >= 0.5),
        ("no_neighbour", x[j, 31] == 0),
    ]:
        support.append(
            dict(
                sample=title,
                observations=len(y),
                positive_frames=len(np.unique(j[ok])),
                pairs=ok.sum(),
                objects=len(np.unique(edge[ok, 1])),
                scenes=len(np.unique(d["scene"][j[ok]])),
                logs=len(np.unique(d["logs"][j[ok]])),
            )
        )
    for fn, data in [
        ("traffic", rows),
        ("traffic_logs", details),
        ("traffic_support", support),
        ("traffic_ap", aps),
    ]:
        pd.DataFrame(data).to_csv(
            OUT / (prefix + fn + ".csv"), index=False, float_format="%.7f"
        )
    print(
        pd.DataFrame(rows)
        .query("percent==5 and group in ['event','vehicle_frame']")[
            [
                "model",
                "ref",
                "group",
                "selected",
                "n",
                "left",
                "right",
                "delta",
                "lo",
                "hi",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    data = get("traffic")
    scores = estimate(data)
    np.savez(W / "traffic_scores.npz", **scores)
    evaluate(data, scores)
