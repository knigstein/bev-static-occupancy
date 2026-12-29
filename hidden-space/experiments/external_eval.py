"""Offline transfer validation on external AV2 sequences. Resample sequences, not frames."""

import sys
import numpy as np
import pandas as pd
from common import get, OUT, CENTRES
from score import choose, compare

PAIRS = [
    ("neighbour", "any"),
    ("neighbour", "position"),
    ("distance", "position"),
    ("neighbour", "distance"),
    ("velocity", "neighbour"),
    ("motion", "velocity"),
    ("motion", "neutral"),
]


def evaluate(name):
    g = get("ext_" + name)
    s = get("ext_scores_" + name)
    group, code = np.unique(g["logs" if name == "nu" else "scene"], return_inverse=True)
    record = g["events"]
    f, q, uid = record[:, :3].astype(int).T
    sx = record[:, 3] == 1
    first = record[:, 4] == 1
    data = record[:, 6:8]
    n_scenes = len(group)
    cluster = np.zeros(n_scenes, int)
    if name == "nu":
        meta = get("tracks", "city", "logs")
        lookup = dict(zip(meta["logs"], meta["city"]))
        cluster = np.array([int(lookup[k] == "boston-seaport") for k in group])
    rows = []
    by = []
    totals = []
    for k in [1, 5, 10, 20]:
        picks = choose(s, k, g["available"])
        h = {m: z[f, q] for m, z in picks.items()}
        close = {}
        if k == 10:
            for key, z in picks.items():
                locations = CENTRES[np.nonzero(z)[1]].reshape(len(z), k, 2)
                close[key] = (
                    np.linalg.norm(locations[f] - data[:, None], axis=2).min(1) < 2
                )
        for m, z in picks.items():
            totals.append(
                dict(
                    model=m,
                    k=k,
                    frames=len(z),
                    scenes=len(np.unique(g["scene"])),
                    empty=(~g["y"].any(1)).sum(),
                    eligible=g["available"].sum(),
                    checks=z.sum(),
                    marked=g["y"].sum(),
                    hits=(g["y"] & z).sum(),
                    all_marked=g["all_y"].sum(),
                    all_hits=(g["all_y"] & z).sum(),
                )
            )
        for group_name, mask in dict(
            reveal=np.ones(len(f), bool),
            first_label=sx,
            first_hit=first,
            previous=~first,
            lead=record[:, 5] >= 1,
            near_hit=np.ones(len(f), bool),
            within30=np.linalg.norm(data, axis=1) <= 30,
        ).items():
            if (k != 10 and group_name != "reveal") or not mask.any():
                continue
            ids, idx, inv = np.unique(uid[mask], return_index=True, return_inverse=True)
            codes = code[f[mask][idx]]
            assert (codes[inv] == code[f[mask]]).all()
            scenes = g["scene"][f[mask][idx]]
            counts = np.bincount(codes, minlength=n_scenes)
            selected = {
                key: np.bincount(inv[v[mask]], minlength=len(ids)) > 0
                for key, v in (close if group_name == "near_hit" else h).items()
            }
            by_scene = {
                key: np.bincount(codes[v], minlength=n_scenes)
                for key, v in selected.items()
            }
            for key, ref in PAIRS:
                left, right = by_scene[key], by_scene[ref]
                gain = np.bincount(
                    codes[selected[key] & ~selected[ref]], minlength=n_scenes
                )
                loss = np.bincount(
                    codes[~selected[key] & selected[ref]], minlength=n_scenes
                )
                info = dict(sample=name, group=group_name, k=k, model=key, ref=ref)
                stats = compare(cluster, counts, left, right, gain, loss)
                rows.append(
                    dict(
                        **info,
                        **stats,
                        scenes_hit=len(np.unique(scenes[selected[key]])),
                        ref_scenes=len(np.unique(scenes[selected[ref]])),
                    )
                )
                if k == 10:
                    for ix in range(n_scenes):
                        by.append(
                            dict(
                                **info,
                                unit=ix,
                                city_group=cluster[ix],
                                n=counts[ix],
                                left=left[ix],
                                right=right[ix],
                                gain=gain[ix],
                                loss=loss[ix],
                            )
                        )
    d = pd.DataFrame(rows)
    for suffix, tab in [
        ("", d),
        ("_counts", pd.DataFrame(totals)),
        ("_logs", pd.DataFrame(by)),
    ]:
        tab.to_csv(
            OUT / ("external_" + name + suffix + ".csv"),
            index=False,
            float_format="%.7f",
        )
    print(
        name,
        d.query("k==10 and (group=='reveal' or (model=='neighbour' and ref=='any'))")[
            [
                "group",
                "model",
                "ref",
                "n",
                "contributing",
                "left",
                "right",
                "delta",
                "lo",
                "hi",
                "scenes_hit",
                "ref_scenes",
            ]
        ]
        .round(2)
        .to_string(index=False),
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        evaluate(name)
