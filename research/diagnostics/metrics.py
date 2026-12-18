"""One evaluator for the aggregations that can be confused with the leaderboard.

This is not a claim about the platform scorer. It reports every candidate at
once so a cached prediction can be compared with the official number later.
"""
import numpy as np


def _as_maps(pred, gt):
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    if pred.ndim == 3:
        pred = pred[:, None]
    if gt.ndim == 3:
        gt = gt[:, None]
    if pred.shape[1] != 1 or gt.shape[1] != 1:
        raise ValueError(f"expected a single map channel, got {pred.shape} and {gt.shape}")
    return pred[:, 0], gt[:, 0]


def frame_counts(pred_map, gt_map, threshold):
    """Return occupied and free confusion counts for one frame.

    pred_map may be probabilities or hard labels. Values other than 0 and 1 in
    the target are ignore labels. An empty union returns zeros.
    """
    valid = (gt_map == 0) | (gt_map == 1)
    occupied = gt_map == 1
    positive = pred_map >= threshold
    tp = int(np.count_nonzero(positive & occupied & valid))
    fp = int(np.count_nonzero(positive & (gt_map == 0)))
    fn = int(np.count_nonzero(~positive & occupied & valid))
    free = gt_map == 0
    tn = int(np.count_nonzero(~positive & free))
    return tp, fp, fn, tn


def _iou(tp, fp, fn):
    union = tp + fp + fn
    if union == 0:
        return np.nan
    return tp / union


def summarize(pred, gt, thresholds=(0.5,)):
    pred, gt = _as_maps(pred, gt)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {gt.shape}")
    report = {"frames": int(pred.shape[0]), "thresholds": {}}
    for threshold in thresholds:
        key = f"{float(threshold):.3f}".rstrip("0").rstrip(".") if False else str(float(threshold))
        frames = []
        totals = np.zeros(4, dtype=np.int64)
        for index in range(pred.shape[0]):
            counts = frame_counts(pred[index], gt[index], threshold)
            totals += np.asarray(counts)
            frames.append({
                "tp": counts[0], "fp": counts[1], "fn": counts[2], "tn": counts[3],
                "occupied_iou": _iou(counts[0], counts[1], counts[2]),
                "free_iou": _iou(counts[3], counts[2], counts[1]),
            })
        tp, fp, fn, tn = (int(v) for v in totals)
        occupied = _iou(tp, fp, fn)
        free = _iou(tn, fn, fp)
        present = [frame["occupied_iou"] for frame in frames if not np.isnan(frame["occupied_iou"])]
        present_m = [
            0.5 * (frame["occupied_iou"] + frame["free_iou"])
            for frame in frames
            if not np.isnan(frame["occupied_iou"]) and not np.isnan(frame["free_iou"])
        ]
        report["thresholds"][key] = {
            "threshold": float(threshold),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "occupied_union": tp + fp + fn,
            "global_occupied_iou": occupied,
            "global_free_iou": free,
            "global_miou": float(np.mean([value for value in (occupied, free) if value == value])) if (occupied == occupied or free == free) else np.nan,
            "mean_frame_occupied_iou": float(np.mean(present)) if present else np.nan,
            "mean_frame_miou": float(np.mean(present_m)) if present_m else np.nan,
            "frames_with_occupied_union": len(present),
            "empty_frames": int(pred.shape[0] - len(present)),
            "frames": frames,
        }
    return report


def sweep(pred, gt, thresholds):
    """Threshold curve from cached probabilities. Predictions are not recomputed."""
    full = summarize(pred, gt, thresholds=tuple(thresholds))
    curve = []
    for key, point in full["thresholds"].items():
        curve.append({k: point[k] for k in point if k != "frames"})
    curve.sort(key=lambda item: (-(item["global_occupied_iou"] if item["global_occupied_iou"] == item["global_occupied_iou"] else -1), item["threshold"]))
    return {"best_global_occupied": curve[0], "curve": curve}
