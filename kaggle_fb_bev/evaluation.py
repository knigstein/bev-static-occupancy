import gc
import io
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import mirror
from model import COLS, ROWS, row_centers

THRESHOLDS = np.linspace(0.10, 0.65, 23)
ZONES = ((0, 30), (30, 60), (60, 150))


def boundary_mask(grid):
    """Cells on a 4-connected 0↔1 edge. A 255 neighbor does not create an edge."""
    g = grid[:, 0] if grid.ndim == 4 else grid
    valid = (g == 0) | (g == 1)
    occupied = g == 1
    mask = torch.zeros_like(valid)
    horizontal = valid[:, :, 1:] & valid[:, :, :-1] & (occupied[:, :, 1:] != occupied[:, :, :-1])
    vertical = valid[:, 1:, :] & valid[:, :-1, :] & (occupied[:, 1:, :] != occupied[:, :-1, :])
    mask[:, :, 1:] |= horizontal
    mask[:, :, :-1] |= horizontal
    mask[:, 1:, :] |= vertical
    mask[:, :-1, :] |= vertical
    return mask & valid


def objective(occupancy, boundary, gt):
    occupancy, boundary = occupancy.float(), boundary.float()
    valid = gt != 255
    target = (gt == 1).float()
    bce = F.binary_cross_entropy_with_logits(occupancy, target, reduction="none")
    probability = occupancy.sigmoid()
    intersection = (probability * target).sum()
    union = ((probability + target - probability * target) * valid).sum()
    main = (bce * valid).sum() / valid.sum().clamp_min(1) + 0.5 * (
        1 - (intersection + 1e-6) / (union + 1e-6)
    )
    edge = boundary_mask(gt).unsqueeze(1)
    # Positives are only real 0↔1 transitions. Other labelled cells are negatives,
    # and 255 cells are dropped, so unknown neighbors cannot define the edge.
    edge_target = edge.float()
    edge_loss = F.binary_cross_entropy_with_logits(boundary, edge_target, reduction="none")
    return main + 0.2 * (edge_loss * valid).sum() / valid.sum().clamp_min(1)


def forward(net, batch, device):
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        occupancy, boundary = net(*(batch[key] for key in ("images", "k", "t", "hw")))
    return occupancy.float(), boundary.float()


def move(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def probabilities(net, batch, device):
    plain, _ = forward(net, batch, device)
    reflected, _ = forward(net, mirror(batch), device)
    plain, reflected = plain.sigmoid(), reflected.sigmoid().flip(-1)
    return plain, 0.5 * (plain + reflected)


def _accumulate(counts, mode, scores, gt, rows):
    g = gt[:, :, rows]
    values = scores[:, :, rows]
    positive, negative = np.sort(values[g == 1]), np.sort(values[g == 0])
    thresholds = THRESHOLDS.astype(values.dtype)
    false_negative = positive.searchsorted(thresholds)
    false_positive = negative.size - negative.searchsorted(thresholds)
    counts[mode, :, 0] += positive.size - false_negative
    counts[mode, :, 1] += false_positive
    counts[mode, :, 2] += false_negative


@torch.inference_mode()
def validate(net, loader, device):
    net.eval()
    counts = np.zeros((2, len(THRESHOLDS), 3), dtype=np.int64)
    zones = np.zeros((2, len(THRESHOLDS), len(ZONES), 3), dtype=np.int64)
    x = row_centers().numpy()
    zone_rows = [(x >= lo) & (x < hi) for lo, hi in ZONES]
    for batch in loader:
        gt = batch["grid"].numpy()
        predictions = probabilities(net, move(batch, device), device)
        for mode, prob in enumerate(predictions):
            scores = prob.cpu().numpy()
            _accumulate(counts, mode, scores, gt, np.ones(x.shape, dtype=bool))
            for zone, rows in enumerate(zone_rows):
                positive = np.sort(scores[:, :, rows][gt[:, :, rows] == 1])
                negative = np.sort(scores[:, :, rows][gt[:, :, rows] == 0])
                thresholds = THRESHOLDS.astype(scores.dtype)
                false_negative = positive.searchsorted(thresholds)
                false_positive = negative.size - negative.searchsorted(thresholds)
                zones[mode, :, zone, 0] += positive.size - false_negative
                zones[mode, :, zone, 1] += false_positive
                zones[mode, :, zone, 2] += false_negative
        del predictions
    report = {}
    for mode, name in enumerate(("plain", "tta")):
        totals = counts[mode].sum(axis=1)
        ious = counts[mode, :, 0] / totals.clip(min=1)
        best = int(ious.argmax())
        zone_report = {}
        for (lo, hi), counts_zone in zip(ZONES, zones[mode, best]):
            tp, fp, fn = (int(v) for v in counts_zone)
            zone_report[f"{lo}-{hi}"] = dict(iou=float(tp / max(1, tp + fp + fn)), FP=fp, FN=fn)
        report[name] = dict(
            val_IoU=float(ious[best]),
            best_threshold=float(THRESHOLDS[best]),
            zones=zone_report,
        )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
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
    gc.collect()
    return result
