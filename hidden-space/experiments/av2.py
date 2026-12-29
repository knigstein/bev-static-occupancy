"""Adapt released AV2 Sensor tables to the geometry-only transfer test."""

import sys
import numpy as np
import pyarrow.feather as ft
from scipy.spatial.transform import Rotation
from common import W

TYPES = {
    "CONSTRUCTION_CONE": 11,
    "CONSTRUCTION_BARREL": 8,
    "BOLLARD": 99,
    "REGULAR_VEHICLE": 16,
    "TRUCK": 22,
    "BUS": 15,
    "ARTICULATED_BUS": 14,
    "BOX_TRUCK": 22,
    "SCHOOL_BUS": 15,
    "TRUCK_CAB": 22,
}
QUAT = ["qx", "qy", "qz", "qw"]
XYZ = ["tx_m", "ty_m", "tz_m"]


def convert(split):
    scenes, times, steps, boxes, pose = [], [], [], [], []
    offset = [0]
    next_id = 1
    root = W / ("av2" if split == "val" else "av2_" + split)
    files = sorted(root.glob("*/annotations.feather"))
    assert len(files) == {"val": 150, "train": 700}[split]
    for i, path in enumerate(files):
        ann = ft.read_table(path).to_pandas()
        gps = (
            ft.read_table(path.parent / "city_SE3_egovehicle.feather")
            .to_pandas()
            .set_index("timestamp_ns")
        )
        full = np.sort(ann.timestamp_ns.unique())
        # Sample at ~2 Hz from the raw 10 Hz stream. Poses exist at every lidar timestamp.
        t = full[::5]
        assert np.isin(t, gps.index).all()
        selected = gps.loc[t]
        p = np.tile(np.eye(4), (len(t), 1, 1))
        p[:, :3, :3] = Rotation.from_quat(selected[QUAT].to_numpy()).as_matrix()
        p[:, :3, 3] = selected[XYZ].to_numpy()
        pose.extend(p)
        steps.extend(range(len(t)))
        times.extend(t // 1000)
        scenes.extend([str(i)] * len(t))
        table = ann[ann.timestamp_ns.isin(t) & ann.category.isin(TYPES)].sort_values(
            "timestamp_ns"
        )
        if not len(table):
            offset.extend([offset[-1]] * len(t))
            continue
        ids, code = np.unique(table.track_uuid, return_inverse=True)
        rot = Rotation.from_quat(table[QUAT].to_numpy()).as_matrix()
        yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
        ranges = table[["length_m", "width_m", "height_m"]].to_numpy()
        zeros = np.zeros(len(table))
        b = np.column_stack(
            [
                next_id + code,
                table.category.map(TYPES),
                zeros,
                table[XYZ].to_numpy(),
                ranges,
                yaw,
                table.num_interior_pts,
                zeros,
                zeros,
            ]
        )
        assert np.isfinite(b).all()
        boxes.append(b)
        next_id += len(ids)
        count = np.bincount(
            np.searchsorted(t, table.timestamp_ns.to_numpy()), minlength=len(t)
        )
        offset.extend(offset[-1] + count.cumsum())
    b = np.concatenate(boxes)
    assert offset[-1] == len(b)
    np.savez(
        W / f"av_{split}.npz",
        boxes=b.astype("f"),
        boxes_idx=offset,
        pose=pose,
        scene=scenes,
        step=steps,
        time=times,
        logs=scenes,
        city=["av2"] * len(times),
    )
    dt = np.diff(times)[np.diff(steps) == 1] * 1.0e-6
    print(
        "AV2",
        split,
        len(scenes),
        len(files),
        np.percentile(dt, [0, 50, 100]),
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        convert(name)
