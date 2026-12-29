"""Use all available 10 Hz annotations as a sensitivity mask on the original 2 Hz queries."""

import sys
import numpy as np
import pandas as pd
import pyarrow.feather as ft
from common import W, OUT, get
from av2 import TYPES
from score import choose


def guard(split):
    root = W / ("av2" if split == "val" else "av2_" + split)
    g = get("ext_" + split)
    events = g["events"]
    row_id = events[:, 2].astype(int)
    offset = 1
    full = np.full((len(events), 5), np.nan)
    for j, path in enumerate(sorted(root.glob("*/annotations.feather"))):
        df = ft.read_table(
            path, columns=["timestamp_ns", "category", "track_uuid", "num_interior_pts"]
        ).to_pandas()
        time = np.sort(df.timestamp_ns.unique())
        keys = time[::5]
        ids = np.unique(
            df.loc[df.timestamp_ns.isin(keys) & df.category.isin(TYPES), "track_uuid"]
        )
        here = np.flatnonzero((row_id >= offset) & (row_id < offset + len(ids)))
        if not len(here):
            offset += len(ids)
            continue
        matches = ids[row_id[here] - offset]
        target = df[df.track_uuid.isin(matches)].sort_values("timestamp_ns")
        groups = {
            k: (
                v.timestamp_ns.to_numpy(),
                v.num_interior_pts.to_numpy(),
                v.category.iloc[0],
            )
            for k, v in target.groupby("track_uuid")
        }
        for ix, uid in zip(here, matches):
            t = int(events[ix, 0])
            assert g["scene"][t] == str(j)
            stamp = g["time"][t]
            a = np.searchsorted(keys // 1000, stamp)
            assert keys[a] // 1000 == stamp and a >= 4
            obs, num, kind = groups[uid]
            past = (obs >= keys[a - 4]) & (obs <= keys[a])
            future = (obs > keys[a]) & (obs <= keys[a + 4]) & (num >= 3)
            match = obs[future].min()
            full[ix] = [
                not np.any(num[past] > 0),
                (match - keys[a]) * 1.0e-9,
                not np.any((obs <= keys[a]) & (num > 0)),
                obs.min() > keys[a],
                kind == "CONSTRUCTION_CONE",
            ]
        offset += len(ids)
    assert np.isfinite(full).all()
    take = choose(get("ext_scores_" + split), 10, g["available"])
    groups = dict(
        clear=full[:, 0] > 0,
        one_second=(full[:, 0] > 0) & (full[:, 1] >= 1),
        first_hit=full[:, 2] > 0,
        first_label=full[:, 3] > 0,
        cone=full[:, 4] > 0,
        barrel=full[:, 4] == 0,
    )
    rows = []
    for name, mask in groups.items():
        ids, inv = np.unique(row_id[mask], return_inverse=True)
        f, q = events[mask, :2].astype(int).T
        info = dict(
            group=name,
            n=len(ids),
            pairs=mask.sum(),
            sequences=len(np.unique(g["scene"][f])),
        )
        for key, x in take.items():
            info[key] = (np.bincount(inv[x[f, q]], minlength=len(ids)) > 0).sum()
        rows.append(info)
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / f"external_{split}_10hz.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    for split in sys.argv[1:]:
        guard(split)
