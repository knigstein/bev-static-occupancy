import io
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import mirror
from model import ROWS, COLS, row_centers

THRESHOLDS = np.arange(300, 551, 25) / 1000
ZONES = ((0, 30), (30, 60), (60, 150))


def objective(logits, gt):
    logits = logits.float()
    valid, target = gt != 255, (gt == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = logits.sigmoid()
    intersection = (p * target).sum()
    union = ((p + target - p * target) * valid).sum()
    return (bce * valid).sum() / valid.sum().clamp_min(1) + .5 * (1 - (intersection + 1e-6) / (union + 1e-6))


def forward(net, batch, device):
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return net(*(batch[key] for key in ("images", "k", "t", "hw"))).float()


def move(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def probabilities(net, batch, device):
    plain = forward(net, batch, device).sigmoid()
    reflected = forward(net, mirror(batch), device).sigmoid().flip(-1)
    return plain, .5 * (plain + reflected)


@torch.inference_mode()
def validate(net, loader, device):
    net.eval()
    counts = np.zeros((2, len(THRESHOLDS), len(ZONES), 3), dtype=np.int64)
    x = row_centers().numpy()
    for batch in loader:
        gt = batch["grid"].numpy()
        predictions = probabilities(net, move(batch, device), device)
        for mode, prob in enumerate(predictions):
            p = prob.cpu().numpy()
            for j, (lo, hi) in enumerate(ZONES):
                rows = (x >= lo) & (x < hi)
                g, scores = gt[:, :, rows], p[:, :, rows]
                # Sorted scores give exact >= counts for every threshold in one search.
                pos, neg = np.sort(scores[g == 1]), np.sort(scores[g == 0])
                fn = pos.searchsorted(THRESHOLDS.astype(p.dtype))
                fp = neg.size - neg.searchsorted(THRESHOLDS.astype(p.dtype))
                counts[mode, :, j] += np.stack((pos.size - fn, fp, fn), axis=-1)
    report = {}
    for mode, name in enumerate(("plain", "tta")):
        total = counts[mode].sum(axis=1)
        ious = total[:, 0] / total.sum(axis=1).clip(min=1)
        best = int(ious.argmax())
        zones = {}
        for (lo, hi), (tp, fp, fn) in zip(ZONES, counts[mode, best]):
            zones[f"{lo}-{hi}"] = dict(iou=float(tp / max(1, tp + fp + fn)), FP=int(fp), FN=int(fn))
        report[name] = dict(val_IoU=float(ious[best]), best_threshold=float(THRESHOLDS[best]), zones=zones)
    return report


def names(info):
    return ["predicted_static_grids/" + str(path).rsplit("/", 1)[-1] for path in info.predicted_occupancy_grid]


def audit(path, csv_bytes, expected_count):
    expected = names(pd.read_csv(io.BytesIO(csv_bytes), index_col=0))
    if len(set(expected)) != expected_count or len(expected) != expected_count:
        raise ValueError("Incorrect test count or repeated filename in info.csv")
    ones = 0
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(["info.csv", *expected]) or archive.read("info.csv") != csv_bytes:
            raise ValueError("ZIP manifest differs from test/info.csv")
        for name in expected:
            grid = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
            if grid.shape != (1, ROWS, COLS) or grid.dtype != np.int32 or not ((grid == 0) | (grid == 1)).all():
                raise ValueError(f"Invalid prediction: {name}")
            ones += int(grid.sum())
    return dict(files=expected_count, occupied_fraction=ones / (expected_count * ROWS * COLS))


@torch.inference_mode()
def submit(net, loader, device, threshold, path, csv_bytes, expected_count=2000):
    net.eval()
    expected = names(pd.read_csv(io.BytesIO(csv_bytes), index_col=0))
    tmp = path.with_suffix(".partial")
    n = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("info.csv", csv_bytes)
        for batch in loader:
            _, prob = probabilities(net, move(batch, device), device)
            for grid in (prob >= threshold).cpu().numpy():
                data = io.BytesIO()
                np.save(data, grid.astype(np.int32))
                archive.writestr(expected[n], data.getvalue())
                n += 1
    result = audit(tmp, csv_bytes, expected_count)
    tmp.replace(path)
    return result
