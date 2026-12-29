"""Threshold one proposed review per frame using only scores from a separate development split."""

import numpy as np
import pandas as pd
from common import OUT, get, CENTRES
from score import Evaluation
from anticipate import select_cases


def rates(model):
    e = Evaluation("held")
    x = get("first_held_scores", model)[model]
    z = get("first_dev_scores", model)[model]
    best = x.max(axis=1)
    frame = np.arange(len(best))
    tie = np.random.default_rng(107).random(x.shape)
    q = np.lexsort((tie, -x), axis=1)[:, 0]
    available = e.available[frame, q]
    assert available.all()
    projections = get("tracks", "pose")["pose"][e.d["j"]]
    centre = (
        np.einsum("nij,nj->ni", projections[:, :2, :2], CENTRES[q])
        + projections[:, :2, 3]
    )
    now = get("labels", "y")["y"][e.test][frame, q]
    future = get("future", "y")["y"][e.test][frame, q]
    a, f, groups = select_cases(e)
    guard = groups["guard"]
    time = e.d["decision"]
    scene = e.d["scene"]
    lines = []
    for fraction in (1, 0.5, 0.25, 0.1, 0.05, 0.01):
        threshold = np.quantile(z.max(1), 1 - fraction) if fraction < 1 else -np.inf
        hit = best >= threshold
        for cooldown in (0, 3):
            released = hit.copy()
            if cooldown:
                for j in range(len(released)):
                    old = (
                        (scene[:j] == scene[j])
                        & (time[j] - time[:j] <= cooldown * 1.0e6)
                        & released[:j]
                    )
                    if old.any() and np.any(
                        np.linalg.norm(centre[:j][old] - centre[j], axis=1) < 3
                    ):
                        released[j] = False
            alarm = frame[released]
            chosen = guard & released[f] & (a["tile"] == q[f])
            matches = alarm[future[alarm]]
            ids = np.unique(a["id"][chosen])
            lines.append(
                dict(
                    model=model,
                    dev_fraction=fraction,
                    threshold=threshold,
                    cooldown=cooldown,
                    frames=len(hit),
                    selected=len(alarm),
                    selected_fraction=len(alarm) / len(hit),
                    proposed_first=len(matches),
                    either=(now[alarm] | future[alarm]).sum(),
                    unmatched=(~now[alarm] & ~future[alarm]).sum(),
                    guard_targets=len(np.unique(a["id"][guard])),
                    guard_objects=len(ids),
                    guard_at_least_1s=len(
                        np.unique(a["id"][chosen & (a["seconds"] >= 1)])
                    ),
                )
            )
    return lines


if __name__ == "__main__":
    df = pd.DataFrame(sum((rates(key) for key in ("G", "C", "H", "M")), []))
    df.to_csv(OUT / "alerts.csv", index=False, float_format="%.7f")
    print(df.query("model=='G' and cooldown==0").round(3).to_string(index=False))
