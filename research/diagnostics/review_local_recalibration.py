import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "lss_v2_depth_distill"))
from common import roles

train = pd.read_csv("autonomy_yandex_dataset_train/info.csv")
val = pd.read_csv("autonomy_yandex_dataset_val/info.csv")
split = roles(train, val)
groups = list(zip(val.rover, val.ride_date))
positive = np.array(
    [
        np.count_nonzero(
            np.load(Path("autonomy_yandex_dataset_val/static_grids") / Path(p).name)
            == 1
        )
        for p in val.gt_occupancy_grid
    ]
)
comparisons = {
    "recalibration": (
        "runs/data_hypotheses/frame_counts.npz",
        "shipped",
        "frozen_recalibrated",
    ),
    "ensemble_25": (
        "runs/resnet34_ensemble/val_frame_counts.npz",
        "base_tta",
        "ensemble_tta_25",
    ),
    "ensemble_50": (
        "runs/resnet34_ensemble/val_frame_counts.npz",
        "base_tta",
        "ensemble_tta_50",
    ),
    "far_resolution": (
        "runs/far_resolution/validation_frame_counts.npz",
        "shipped",
        "high_frozen",
    ),
}
rng = np.random.default_rng(42)


def iou(counts):
    return counts[..., 0] / counts.sum(-1).clip(1)


report = {}
for name, (path, ref, candidate) in comparisons.items():
    with np.load(path, allow_pickle=False) as data:
        a, b = data[ref], data[candidate]
    assert np.array_equal(a[:, 0] + a[:, 2], positive)
    assert np.array_equal(b[:, 0] + b[:, 2], positive)
    result = dict(
        path=path,
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        baseline=ref,
        variant=candidate,
    )
    for role in ("select", "calibrate"):
        idx = np.flatnonzero(split == role)
        ordered_groups = sorted({groups[i] for i in idx})
        gid = {g: j for j, g in enumerate(ordered_groups)}
        ag, bg = np.zeros((2, len(gid), 3), dtype=np.int64)
        for i in idx:
            ag[gid[groups[i]]] += a[i]
            bg[gid[groups[i]]] += b[i]
        draws = rng.integers(len(gid), size=(4000, len(gid)))
        d = iou(bg[draws].sum(1)) - iou(ag[draws].sum(1))
        ia, ib = iou(ag.sum(0)), iou(bg.sum(0))
        result[role] = dict(
            frames=len(idx),
            groups=len(gid),
            baseline_iou=ia,
            iou=ib,
            delta=ib - ia,
            ci95=np.quantile(d, [0.025, 0.975]).tolist(),
        )
    report[name] = result
Path("reports/depth_distill/local_recalibration_review.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
for name, test in report.items():
    print(
        name,
        [
            (
                r,
                round(100 * test[r]["delta"], 3),
                [round(100 * x, 3) for x in test[r]["ci95"]],
            )
            for r in ("select", "calibrate")
        ],
    )
