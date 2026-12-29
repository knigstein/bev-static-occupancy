"""Conditional ranking within a single frame. Covariates are shared, targets held out."""

import numpy as np
import pandas as pd
from common import OUT, get, CENTRES
from fit import arr
from score import Evaluation, weights
from anticipate import select_cases
from summary import prepare


def run(spec):
    mode, cur, fut = prepare(spec)
    e = Evaluation(mode)
    o, f, groups = select_cases(e)
    guard = groups["guard"]
    _, idx = np.unique(o["id"][guard], return_index=True)
    subset = np.flatnonzero(guard)[idx]
    frame = f[subset]
    t = o["tile"][subset]
    z = e.ids[frame]
    i = o["f"][subset]
    y = get("future", "y")["y"][i]
    valid = e.available[frame] & ~arr("past")[i] & arr("crop")[i] & ~y
    road = arr("D")[i, :, 0]
    shadow = arr("S")[i, :, -1]
    distance = np.linalg.norm(CENTRES, axis=1)
    side = CENTRES[:, 1] > 0

    def match(u):
        return u == u[np.arange(len(i)), t, None]

    road_ok = match(road > 0)
    shadow_ok = match(shadow > 2)
    radius_ok = abs(distance[None, :] - distance[t, None]) <= 3
    side_ok = side[None, :] == side[t, None]
    exact = match(np.digitize(shadow, [0, 2, 5, 10, 20]))
    models = {
        "G": cur["G"],
        "EG": fut["G"],
        "EA": fut["ahead_G"],
        "EC": fut["C"],
        "EH": fut["H"],
        "Simple": fut["Simple"],
        "EV": fut["V"],
        "EM": fut["M"],
    }
    rows = []
    logs = []
    w = weights(tuple(e.city))
    for key, p in dict(
        pool=valid,
        range=valid & radius_ok,
        matched=valid & radius_ok & road_ok & shadow_ok,
        exact=valid & radius_ok & road_ok & exact & side_ok,
    ).items():
        per = p.sum(1)
        keep = per > 0
        count = np.bincount(z[keep], minlength=len(e.city))
        nz = (w @ count) > 0
        histogram = {}
        for name, v in models.items():
            top = v[frame, t, None]
            win = (v[frame] < top) + 0.5 * (v[frame] == top)
            rank = (p * win).sum(1)[keep] / per[keep]
            histogram[name] = np.bincount(z[keep], weights=rank, minlength=len(count))
        for a, b in [
            ("EG", "G"),
            ("EG", "EA"),
            ("EG", "EC"),
            ("EG", "Simple"),
            ("EH", "EG"),
            ("EM", "EV"),
        ]:
            left, right = histogram[a], histogram[b]
            delta = left - right
            values = 100 * (w @ delta)[nz] / (w @ count)[nz]
            low, high = np.percentile(values, [2.5, 97.5])
            info = dict(group=key, model=a, ref=b)
            rows.append(
                dict(
                    **info,
                    n=keep.sum(),
                    total=len(keep),
                    median=np.median(per[keep]),
                    left=100 * left.sum() / count.sum(),
                    right=100 * right.sum() / count.sum(),
                    delta=100 * delta.sum() / count.sum(),
                    lo=low,
                    hi=high,
                )
            )
            for j, c in enumerate(e.city):
                logs.append(
                    dict(
                        **info, city=c, log=j, n=count[j], left=left[j], right=right[j]
                    )
                )
    df = pd.DataFrame(rows)
    print(
        df.query("group=='matched' or (model=='EG' and ref=='G')")
        .round(2)
        .to_string(index=False)
    )
    df.to_csv(OUT / "matched.csv", index=False, float_format="%.7f")
    pd.DataFrame(logs).to_csv(
        OUT / "matched_logs.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    run("fold")
