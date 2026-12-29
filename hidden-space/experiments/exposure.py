"""Can any measured moving actor plausibly inform the guarded first-appearance test?

Diagnostic only. The reference point is the projected future centre, or the centre
of its cell as a sensitivity check. Target locations never enter the model inputs.
Motion is a backward difference on privileged, lidar-supported vehicle tracks.
A selected event counts once per track within its stratum, only at timestamps
meeting the condition. Strata can overlap. Held is a subset of the pooled folds.
"""

import numpy as np
import pandas as pd
from common import W, OUT, CENTRES, get, part
from score import choose


def trajectories(g, frame, at):
    # Reconstruct the same three sampled times as the main vehicle feature set.
    i = frame["q"][at]
    j = frame["j"][at]
    times = g["time"][j - frame["step"][at] : j + 1]
    old = frame["sparse_times"][i - 2 : i + 1]
    indices = np.searchsorted(times, old)
    np.testing.assert_array_equal(times[indices], old)
    rows = j - frame["step"][at] + indices
    assert rows[-1] == j and np.all(g["scene"][rows] == g["scene"][j])
    samples = []
    for k in rows:
        boxes = part(g, "boxes", k)
        samples.append(
            {
                b[0]: b[3:6]
                for b in boxes
                if 14 <= b[1] <= 22 and b[2] == 0 and b[10] >= 5
            }
        )
    keys = sorted(set.intersection(*map(set, samples)))
    if not keys:
        assert frame["nactor"][at] == 0
        return None
    points = []
    for s, k in zip(samples, rows):
        tr = np.linalg.solve(g["pose"][j], g["pose"][k])
        positions = np.stack([s[key] for key in keys])
        points.append(positions @ tr[:2, :3].T + tr[:2, 3])
    dt = np.diff(old) * 1.0e-6
    v0, v1 = np.diff(points, axis=0) / dt[:, None, None]
    speed = np.linalg.norm(v1, axis=1)
    keep = (speed >= 1) & (speed <= 35)
    assert keep.sum() == frame["nactor"][at]
    if not keep.any():
        return None
    tangent = v1[keep] / speed[keep, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    acceleration = (v1[keep] - v0[keep]) / dt.mean()
    return (
        points[-1][keep],
        speed[keep],
        tangent,
        normal,
        (acceleration * tangent).sum(1),
        (acceleration * normal).sum(1),
    )


def exposure(track, xy, start, end, width, threshold):
    if track is None:
        return [False] * 4
    origin, speed, axis, normal, lon, lat = track
    along = ((xy - origin) * axis).sum(1)
    across = ((xy - origin) * normal).sum(1)
    corridor = (
        (along > start * speed) & (along <= end * speed) & (np.abs(across) < width)
    )
    brake = corridor & (lon <= -threshold)
    turn = corridor & (np.abs(lat) >= threshold)
    return [corridor.any(), brake.any(), turn.any(), (brake | turn).any()]


def scores(frame, held):
    names = ("C", "G", "V", "M", "Mcv")
    if held:
        return get("first_held_scores", *names)
    scores = {}
    for fold in range(5):
        rows = frame["fold"] == fold
        pred = get(f"sweep_fold_future_3121_{fold}", *names)
        for name, data in pred.items():
            scores.setdefault(name, np.empty((len(rows), len(CENTRES)), "f"))[rows] = (
                data
            )
    return scores


def main():
    g = get("tracks")
    frame = get("frames")
    frame["sparse_times"] = get("sparse", "time")["time"]
    data = get("future")
    available = np.load(W / "available.npy")
    ix = data["f"], data["tile"]
    valid = (
        available[ix]
        & (data["guard"] == 1)
        & (data["crop"] == 1)
        & np.load(W / "crop.npy")[ix]
        & ~np.load(W / "past.npy")[ix]
    )
    d = {k: z[valid] for k, z in data.items() if k != "y"}
    f, tile, uid = d["f"], d["tile"], d["id"]
    tracks = {i: trajectories(g, frame, i) for i in np.unique(f)}
    refs = {"object": np.column_stack([d["cx"], d["cy"]]), "cell": CENTRES[tile]}
    # All durations are in seconds, width is lateral half-width in metres.
    # Width and time are varied to describe how many cases each rule retains.
    ranges = [(0, 4, 5), (0, 6, 5), (-2, 4, 5), (-2, 6, 8)]
    output = []
    for subset in ("all", "held"):
        selected = (
            frame["fold"] == 0
            if subset == "held"
            else np.ones(len(frame["fold"]), bool)
        )
        ranking = choose(scores(frame, subset == "held"), 10, available[selected])
        matched = selected[f]
        idx = np.cumsum(selected)[f[matched]] - 1
        found = {}
        for name, z in ranking.items():
            found[name] = np.zeros(len(f), bool)
            found[name][matched] = z[idx, tile[matched]]
        for point, xy in refs.items():
            for start, end, width in ranges:
                for accel in (0.25, 0.5, 1.0):
                    arr = np.array(
                        [
                            exposure(tracks[i], p, start, end, width, accel)
                            for i, p in zip(f, xy)
                        ]
                    ).T
                    masks = dict(
                        eligible=np.ones(len(f), bool),
                        corridor=arr[0],
                        brake=arr[1],
                        turn=arr[2],
                        manoeuvre=arr[3],
                    )
                    for category, label in enumerate(
                        ("barrier", "cone", "parked", "all")
                    ):
                        pool = selected[f] & ((category == 3) | (d["cat"] == category))
                        for condition, flag in masks.items():
                            use = pool & flag
                            hits = {
                                "E" + key: len(np.unique(uid[use & mask]))
                                for key, mask in found.items()
                            }
                            output.append(
                                dict(
                                    sample=subset,
                                    reference=point,
                                    category=label,
                                    start_s=start,
                                    end_s=end,
                                    half_width_m=width,
                                    threshold_mps2=accel,
                                    condition=condition,
                                    pairs=use.sum(),
                                    objects=len(np.unique(uid[use])),
                                    scenes=len(np.unique(frame["scene"][f[use]])),
                                    logs=len(np.unique(frame["logs"][f[use]])),
                                    **hits,
                                )
                            )
    table = pd.DataFrame(output)
    table.to_csv(OUT / "exposure.csv", index=False)
    print(
        table.query(
            "reference=='object' and category=='all' and start_s==0 and end_s==4 "
            "and threshold_mps2==0.5"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
