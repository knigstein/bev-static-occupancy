"""Local diagnostics for BEV occupancy. No training.

Reproduces the static_bev_v2 split (overlap / select / calibrate / audit),
then measures label geometry, camera coverage, depth-bin holes, and
postprocessing that does not need a checkpoint.

LSS v2 and Simple-BEV probability maps are not in the repo, so threshold
curves and blends of those two models are not computed here.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle_lss"))
from model import COLS, ROWS, projection  # noqa: E402

CAMERAS = (
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
)
ZONES = ((0, 30), (30, 60), (60, 150))
LATERAL = ((-50, -16), (-16, 16), (16, 50))
THRESHOLDS = np.round(np.arange(0.05, 0.751, 0.025), 5)


def resolve(folder, relative):
    rel = Path(relative)
    return folder / rel.parent.name / rel.name


def load_info(split):
    folder = ROOT / f"autonomy_yandex_dataset_{split}"
    info = pd.read_csv(folder / "info.csv", index_col=0)
    info["year"] = info.ride_date.str.slice(0, 4).astype(int)
    info["hour"] = info.ride_time.str.slice(0, 2).astype(int)
    info["ts"] = info.message_ts.astype(np.int64)
    return folder, info


def png_size(path):
    with open(path, "rb") as handle:
        handle.seek(16)
        width, height = struct.unpack(">II", handle.read(8))
    return height, width


def roles_for(train, val):
    seen = set(zip(train.rover, train.ride_date))
    keys = list(zip(val.rover, val.ride_date))
    fresh = sorted(set(keys) - seen, key=lambda key: hashlib.sha256(repr(key).encode()).digest())
    role_of = {key: ("select", "calibrate", "select", "audit")[i % 4] for i, key in enumerate(fresh)}
    return np.array([role_of.get(key, "overlap") for key in keys])


def load_grids(folder, info, column):
    grids = np.empty((len(info), ROWS, COLS), np.uint8)
    for i, relative in enumerate(info[column]):
        grids[i] = np.load(resolve(folder, relative))[0]
    return grids


def zone_slices():
    x = (np.arange(ROWS) + 0.5) * (150 / ROWS)
    y = (np.arange(COLS) + 0.5) * (100 / COLS) - 50
    return x, y, [(x >= lo) & (x < hi) for lo, hi in ZONES]


def iou_counts(pred, gt):
    tp = int(np.count_nonzero(pred & (gt == 1)))
    fp = int(np.count_nonzero(pred & (gt == 0)))
    fn = int(np.count_nonzero(~pred & (gt == 1)))
    return tp, fp, fn


def iou_of(tp, fp, fn):
    return tp / max(1, tp + fp + fn)


def band_counts(grids, rows):
    part = grids[:, rows]
    return {
        "valid": int(np.count_nonzero((part == 0) | (part == 1))),
        "occupied": int(np.count_nonzero(part == 1)),
        "free": int(np.count_nonzero(part == 0)),
        "ignore": int(np.count_nonzero(part == 255)),
    }


def summarize_split(grids):
    x, _, bands = zone_slices()
    empty = ~np.any((grids == 0) | (grids == 1), axis=(1, 2))
    out = {
        "frames": int(grids.shape[0]),
        "empty_frames": int(empty.sum()),
        "values": {str(v): int(np.count_nonzero(grids == v)) for v in (0, 1, 255)},
    }
    for (lo, hi), rows in zip(ZONES, bands):
        stats = band_counts(grids, rows)
        stats["occupied_among_valid"] = stats["occupied"] / max(1, stats["valid"])
        stats["valid_fraction_of_cells"] = stats["valid"] / grids.shape[0] / int(rows.sum()) / COLS
        out[f"{lo}-{hi}"] = stats
    occupied = grids == 1
    free = grids == 0
    # Structure rank matches the stack (frame, row, col) and does not bleed across frames.
    spatial = np.ones((1, 3, 3), dtype=bool)
    touch_free = ndimage.binary_dilation(free, structure=spatial) & occupied
    touch_ignore = ndimage.binary_dilation(grids == 255, structure=spatial) & occupied
    for name, mask in (("touch_free", touch_free), ("touch_ignore", touch_ignore)):
        out[name] = {}
        for (lo, hi), rows in zip(ZONES, bands):
            denom = int(occupied[:, rows].sum())
            out[name][f"{lo}-{hi}"] = int(mask[:, rows].sum()) / max(1, denom)
    # Cells removed by a 4-connected erosion that only counts a free neighbour as background.
    kernel = np.array([[[0, 1, 0], [1, 1, 1], [0, 1, 0]]], bool)
    eroded = ndimage.binary_erosion(occupied, structure=kernel)
    # Restore cells whose missing neighbours are ignore rather than free.
    out["erodes_against_free"] = {}
    for (lo, hi), rows in zip(ZONES, bands):
        removed = occupied[:, rows] & ~eroded[:, rows]
        # A removed cell next to ignore but not free is a label edge, not a thin object.
        thin = removed & ~touch_ignore[:, rows]
        out["erodes_against_free"][f"{lo}-{hi}"] = int(thin.sum()) / max(1, int(occupied[:, rows].sum()))
    out["x_centers"] = [float(x[0]), float(x[-1])]
    return out


def temporal(info, grids=None):
    # A trip is (rover, ride_date, ride_time), matching EXPERIMENT_REPORT.md.
    # Grouping only by date merges separate trips and inflates the median gap.
    order = np.lexsort((
        info.ts.to_numpy(),
        info.ride_time.to_numpy(),
        info.rover.to_numpy(),
        info.ride_date.to_numpy(),
    ))
    ts = info.ts.to_numpy()[order]
    rover = info.rover.to_numpy()[order]
    date = info.ride_date.to_numpy()[order]
    ride = info.ride_time.to_numpy()[order]
    same = (rover[1:] == rover[:-1]) & (date[1:] == date[:-1]) & (ride[1:] == ride[:-1])
    dt = (ts[1:] - ts[:-1]) / 1e9
    dt = dt[same]
    bins = (0.5, 2, 5, 10, 30, 60)
    counts = {f"le_{b}s": int(np.count_nonzero(dt <= b)) for b in bins}
    counts["pairs"] = int(dt.size)
    counts["median_s"] = float(np.median(dt)) if dt.size else None
    counts["frames_with_neighbor"] = {}
    neighbor = {limit: np.zeros(len(info), bool) for limit in (2, 5, 10)}
    pair_pos = np.flatnonzero(same)
    for limit, flags in neighbor.items():
        close = pair_pos[dt <= limit]
        flags[order[close]] = True
        flags[order[close + 1]] = True
        counts["frames_with_neighbor"][f"le_{limit}s"] = int(flags.sum())
    if grids is None or dt.size == 0:
        return counts
    left = order[:-1][same]
    right = order[1:][same]
    pair_dt = (info.ts.to_numpy()[right] - info.ts.to_numpy()[left]) / 1e9
    ious = []
    for a, b, gap in zip(left, right, pair_dt):
        if gap > 10:
            continue
        ga, gb = grids[a], grids[b]
        both = ((ga == 0) | (ga == 1)) & ((gb == 0) | (gb == 1))
        occ_a, occ_b = (ga == 1) & both, (gb == 1) & both
        inter = int(np.count_nonzero(occ_a & occ_b))
        union = int(np.count_nonzero(occ_a | occ_b))
        ious.append((gap, inter / union if union else None, int(both.sum())))
    grouped = {}
    for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 10)):
        chosen = [item for item in ious if lo < item[0] <= hi or (lo == 0 and item[0] <= hi)]
        valid = [item[1] for item in chosen if item[1] is not None]
        grouped[f"{lo}-{hi}s"] = {
            "pairs": len(chosen),
            "mean_iou": float(np.mean(valid)) if valid else None,
            "median_shared_cells": float(np.median([item[2] for item in chosen])) if chosen else None,
        }
    counts["gt_iou_without_motion"] = grouped
    identical = int(sum(np.array_equal(grids[a], grids[b]) for a, b, gap in zip(left, right, pair_dt) if gap <= 2))
    counts["identical_grids_within_2s"] = identical
    return counts


def duplicate_grids(grids):
    hashes = {}
    for i, grid in enumerate(grids):
        digest = hashlib.sha1(grid.tobytes()).digest()
        hashes.setdefault(digest, []).append(i)
    groups = [ids for ids in hashes.values() if len(ids) > 1]
    nonempty = [ids for ids in groups if np.any(grids[ids[0]] != 255)]
    return {
        "duplicate_groups": len(groups),
        "frames_in_duplicate_groups": int(sum(map(len, groups))),
        "nonempty_duplicate_groups": len(nonempty),
    }


def hour_bucket(hour):
    if hour < 5:
        return "00-05"
    if hour < 10:
        return "05-10"
    if hour < 16:
        return "10-16"
    if hour < 21:
        return "16-21"
    return "21-24"


def composition(info, grids, roles):
    report = {}
    for role in ("overlap", "select", "calibrate", "audit", "all"):
        mask = np.ones(len(info), bool) if role == "all" else roles == role
        part = grids[mask]
        meta = info.iloc[np.flatnonzero(mask)]
        years = meta.year.value_counts().sort_index()
        hours = pd.Series([hour_bucket(h) for h in meta.hour]).value_counts()
        occupied = int(np.count_nonzero(part == 1))
        valid = int(np.count_nonzero((part == 0) | (part == 1)))
        item = {
            "frames": int(mask.sum()),
            "groups": int(meta.groupby(["rover", "ride_date"]).ngroups),
            "rovers": int(meta.rover.nunique()),
            "empty_frames": int(np.count_nonzero(~np.any((part == 0) | (part == 1), axis=(1, 2)))),
            "occupied_among_valid": occupied / max(1, valid),
            "years": {str(k): int(v) for k, v in years.items()},
            "year_2024_2025_fraction": float(meta.year.ge(2024).mean()) if len(meta) else None,
            "hour_buckets": {str(k): int(v) for k, v in hours.items()},
        }
        _, y, bands = zone_slices()
        for lo, hi in LATERAL:
            sub = part[:, :, (y >= lo) & (y < hi)]
            occ = int(np.count_nonzero(sub == 1))
            labelled = int(np.count_nonzero((sub == 0) | (sub == 1)))
            item[f"lateral_{lo}_{hi}"] = {
                "occupied": occ,
                "valid": labelled,
                "occupied_among_valid": occ / max(1, labelled),
                "occupied_share": occ / max(1, occupied),
            }
        for (lo, hi), rows in zip(ZONES, bands):
            stats = band_counts(part, rows)
            item[f"occupied_share_{lo}-{hi}"] = stats["occupied"] / max(1, occupied)
            item[f"valid_{lo}-{hi}"] = stats["valid"]
            item[f"occupied_{lo}-{hi}"] = stats["occupied"]
        report[role] = item
    return report


def calibration(folder, info):
    fx = {cam: [] for cam in CAMERAS}
    cy_offset = {cam: [] for cam in CAMERAS}
    cx_offset = {cam: [] for cam in CAMERAS}
    sizes = {cam: {} for cam in CAMERAS}
    baseline = []
    last_col = 0.0
    axis = {cam: [] for cam in CAMERAS}
    for _, row in info.iterrows():
        poses = []
        for cam in CAMERAS:
            intrinsic = np.load(resolve(folder, row[f"{cam}/intrinsic_params"]))
            extrinsic = np.load(resolve(folder, row[f"{cam}/car_to_cam"]))
            height, width = png_size(resolve(folder, row[cam]))
            k = intrinsic[:, :3]
            last_col = max(last_col, float(np.max(np.abs(intrinsic[:, 3]))))
            fx[cam].append(float(k[0, 0]))
            cx_offset[cam].append(float(k[0, 2] - (width - 1) / 2))
            cy_offset[cam].append(float(k[1, 2] - (height - 1) / 2))
            sizes[cam][f"{width}x{height}"] = sizes[cam].get(f"{width}x{height}", 0) + 1
            cam_to_car = np.linalg.inv(extrinsic)
            poses.append(cam_to_car[:3, 3])
            axis[cam].append(cam_to_car[:3, 2])
        baseline.append([
            float(np.linalg.norm(poses[1] - poses[0])),
            float(np.linalg.norm(poses[2] - poses[0])),
            float(np.linalg.norm(poses[3] - poses[0])),
        ])
    baseline = np.asarray(baseline)
    summary = {"max_abs_k_last_column": last_col, "frames": int(len(info))}
    for i, cam in enumerate(CAMERAS):
        summary[cam] = {
            "fx_median": float(np.median(fx[cam])),
            "fx_min": float(np.min(fx[cam])),
            "fx_max": float(np.max(fx[cam])),
            "cx_minus_center_median_px": float(np.median(cx_offset[cam])),
            "cy_minus_center_median_px": float(np.median(cy_offset[cam])),
            "cy_minus_center_p05_p95": [float(np.quantile(cy_offset[cam], 0.05)), float(np.quantile(cy_offset[cam], 0.95))],
            "sizes": sizes[cam],
            "optical_axis_median": np.median(np.asarray(axis[cam]), axis=0).round(4).tolist(),
        }
    names = ("middle_far_m", "middle_left_m", "middle_right_m")
    summary["baseline_median_m"] = {name: float(np.median(baseline[:, i])) for i, name in enumerate(names)}
    # Metres per feature column at 150 m, stride 8, using median fx and a 1024-wide image mapped to 80 columns.
    # Model resizes to 640x320 and takes stride 8, so a feature column spans width/80 original pixels.
    summary["metres_per_feature_column_at_150m_640_input"] = {
        cam: float((1024 / 80) * 150 / np.median(fx[cam])) for cam in CAMERAS
    }
    summary["far_cy_offset_abs_gt_80px"] = int(np.count_nonzero(np.abs(cy_offset[CAMERAS[1]]) > 80))
    return summary


def visibility(folder, info, grids):
    """Project every BEV cell centre into the four cameras. One height per pass."""
    x = (np.arange(ROWS) + 0.5) * (150 / ROWS)
    y = (np.arange(COLS) + 0.5) * (100 / COLS) - 50
    rr, cc = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    xy = np.stack([x[rr], y[cc]], axis=0).reshape(2, -1)
    ones = np.ones(xy.shape[1], np.float64)
    _, _, bands = zone_slices()
    band_idx = np.zeros(ROWS, int)
    for i, rows in enumerate(bands):
        band_idx[rows] = i
    band_flat = np.broadcast_to(band_idx[:, None], (ROWS, COLS)).reshape(-1)
    heights = (0.0, 0.5, 1.5, 3.0)
    occupied = grids == 1
    valid = (grids == 0) | (grids == 1)
    ignore = grids == 255
    seen_occ = {h: np.zeros(3, np.int64) for h in heights}
    seen_ign = {h: np.zeros(3, np.int64) for h in heights}
    vert_above = np.zeros((4, 3), np.int64)
    vert_below = np.zeros((4, 3), np.int64)
    horiz_ok = np.zeros((4, 3), np.int64)
    any_occ = {h: np.zeros(3, np.int64) for h in heights}
    occ_zone = np.zeros(3, np.int64)
    ign_zone = np.zeros(3, np.int64)
    for position in range(len(info)):
        row = info.iloc[position]
        grid = grids[position]
        occ = (grid == 1).reshape(-1)
        ign = (grid == 255).reshape(-1)
        val = ((grid == 0) | (grid == 1)).reshape(-1)
        for zone in range(3):
            sel = band_flat == zone
            occ_zone[zone] += int(np.count_nonzero(occ & sel))
            ign_zone[zone] += int(np.count_nonzero(ign & sel))
        ks, ts, hw = [], [], []
        for cam in CAMERAS:
            intrinsic = np.load(resolve(folder, row[f"{cam}/intrinsic_params"]))
            ks.append(intrinsic[:, :3].astype(np.float64))
            ts.append(np.load(resolve(folder, row[f"{cam}/car_to_cam"])).astype(np.float64))
            hw.append(png_size(resolve(folder, row[cam])))
        any_at = {h: np.zeros(xy.shape[1], bool) for h in heights}
        for cam, (k, t, (height, width)) in enumerate(zip(ks, ts, hw)):
            for z in heights:
                pts = np.vstack([xy, np.full(xy.shape[1], z), ones])
                cam_pts = t @ pts
                proj = k @ cam_pts[:3]
                depth = proj[2]
                u = proj[0] / depth
                v = proj[1] / depth
                positive = depth > 0.5
                inside_u = positive & (u >= -0.5) & (u <= width - 0.5)
                inside = inside_u & (v >= -0.5) & (v <= height - 0.5)
                any_at[z] |= inside
                if z == 0.5:
                    for zone in range(3):
                        sel = (band_flat == zone) & occ
                        horiz_ok[cam, zone] += int(np.count_nonzero(inside_u & sel))
                        vert_above[cam, zone] += int(np.count_nonzero(inside_u & (v < -0.5) & sel))
                        vert_below[cam, zone] += int(np.count_nonzero(inside_u & (v > height - 0.5) & sel))
        for z in heights:
            for zone in range(3):
                sel = band_flat == zone
                seen_occ[z][zone] += int(np.count_nonzero(any_at[z] & occ & sel))
                any_occ[z][zone] += int(np.count_nonzero(any_at[z] & occ & sel))
                seen_ign[z][zone] += int(np.count_nonzero(any_at[z] & ign & sel))
    def pack(counts, denom):
        return {f"{lo}-{hi}": float(counts[i] / max(1, denom[i])) for i, (lo, hi) in enumerate(ZONES)}
    return {
        "frames": int(len(info)),
        "occupied_visible_any_camera": {str(z): pack(seen_occ[z], occ_zone) for z in heights},
        "ignore_visible_any_camera_at_0.5m": pack(seen_ign[0.5], ign_zone),
        "occupied_horizontal_in_but_above": {
            cam: pack(vert_above[i], occ_zone) for i, cam in enumerate(CAMERAS)
        },
        "occupied_horizontal_in_but_below": {
            cam: pack(vert_below[i], occ_zone) for i, cam in enumerate(CAMERAS)
        },
        "occupied_positive_depth_and_u_inside": {
            cam: pack(horiz_ok[i], occ_zone) for i, cam in enumerate(CAMERAS)
        },
    }


def depth_grids():
    log96 = torch.logspace(0, float(np.log10(160)), 96)
    linear96 = torch.linspace(1, 160, 96)
    linear128 = torch.linspace(1, 160, 128)
    # CaDDN LID edges, denser near the camera.
    bin_size = 2 * (160 - 1) / (96 * 97)
    index = torch.arange(96)
    lid96 = 1 + bin_size * index * (index + 1) / 2
    step = torch.arange(0.8, 160.01, 0.8)
    return {
        "log96": log96,
        "linear96": linear96,
        "linear128": linear128,
        "lid96": lid96,
        "step0.8": step,
    }


def coverage(folder, info, grids, n=32):
    rng = np.random.default_rng(0)
    groups = info.groupby(["rover", "ride_date"]).indices
    keys = list(groups)
    # Spread the sample across years.
    years = info.groupby(["rover", "ride_date"])["year"].first()
    chosen_keys = []
    for year in sorted(years.unique()):
        pool = [key for key in keys if int(years.loc[key]) == int(year)]
        take = max(1, round(n * len(pool) / len(keys)))
        pick = rng.choice(len(pool), size=min(take, len(pool)), replace=False)
        chosen_keys.extend(pool[i] for i in np.atleast_1d(pick))
    chosen_keys = chosen_keys[:n]
    indices = [int(rng.choice(groups[key])) for key in chosen_keys]
    schemes = depth_grids()
    resolutions = ((40, 80), (48, 96))
    x, _, bands = zone_slices()
    results = {}
    for name, depths in schemes.items():
        for height, width in resolutions:
            if name != "log96" and (height, width) != (40, 80):
                continue
            if name == "linear128" and (height, width) == (40, 80):
                pass
            key = f"{name}@{height}x{width}"
            hits = np.zeros(3, np.int64)
            total = np.zeros(3, np.int64)
            for index in indices:
                row = info.iloc[index]
                k, t, hw = [], [], []
                for cam in CAMERAS:
                    intrinsic = np.load(resolve(folder, row[f"{cam}/intrinsic_params"]))
                    k.append(intrinsic[:, :3])
                    t.append(np.load(resolve(folder, row[f"{cam}/car_to_cam"])))
                    hw.append(png_size(resolve(folder, row[cam])))
                k = torch.tensor(np.stack(k), dtype=torch.float64).unsqueeze(0)
                t = torch.tensor(np.stack(t), dtype=torch.float32).unsqueeze(0)
                hw = torch.tensor(hw, dtype=torch.float32).unsqueeze(0)
                _view, _depth, _pixel, flat = projection(k, t, hw, height, width, depths)
                mask = np.zeros(ROWS * COLS, bool)
                mask[flat.numpy()] = True
                mask = mask.reshape(ROWS, COLS)
                occupied = grids[index] == 1
                for zone, rows in enumerate(bands):
                    hits[zone] += int(np.count_nonzero(mask[rows] & occupied[rows]))
                    total[zone] += int(np.count_nonzero(occupied[rows]))
            results[key] = {
                "frames": len(indices),
                "D": int(depths.numel()),
                "gap_at_30_60_150_m": gaps_at(depths.numpy()),
                "occupied_hit_fraction": {
                    f"{lo}-{hi}": float(hits[i] / max(1, total[i])) for i, (lo, hi) in enumerate(ZONES)
                },
                "occupied_cells": {f"{lo}-{hi}": int(total[i]) for i, (lo, hi) in enumerate(ZONES)},
            }
    results["sample_years"] = info.iloc[indices].year.value_counts().sort_index().astype(int).to_dict()
    results["sample_years"] = {str(k): int(v) for k, v in results["sample_years"].items()}
    return results


def gaps_at(depths):
    out = {}
    for meter in (30, 60, 150):
        index = int(np.argmin(np.abs(depths - meter)))
        nxt = min(index + 1, len(depths) - 1)
        gap = abs(float(depths[nxt] - depths[index]))
        out[str(meter)] = {"gap_m": gap, "gap_cells": gap / (150 / ROWS)}
    return out


def prior_and_postprocess(train_grids, val_grids, roles):
    labelled = (train_grids == 0) | (train_grids == 1)
    occupied = train_grids == 1
    n1 = occupied.sum(axis=0).astype(np.float64)
    n0 = ((train_grids == 0) & labelled).sum(axis=0).astype(np.float64)
    # Same smoother as EXPERIMENT_REPORT: (n1 + 16 q) / (n0 + n1 + 16).
    q = float(n1.sum() / max(1, (n0 + n1).sum()))
    prior = (n1 + 16 * q) / (n0 + n1 + 16)
    x, y, bands = zone_slices()
    lateral = [(y >= lo) & (y < hi) for lo, hi in LATERAL]

    def counts_by_mask(mask_rows, mask_cols=None):
        table = []
        region = np.zeros((ROWS, COLS), bool)
        if mask_cols is None:
            region[mask_rows] = True
        else:
            region[np.ix_(np.flatnonzero(mask_rows), np.flatnonzero(mask_cols))] = True
        for threshold in THRESHOLDS:
            pred = np.broadcast_to(prior >= threshold, val_grids.shape) & region
            gt = np.where(region, val_grids, 255)
            table.append(iou_counts(pred, gt))
        return np.asarray(table)

    # Per-frame role masks applied by summing frame subsets.
    def counts_for(frame_mask, cell_mask):
        table = np.zeros((len(THRESHOLDS), 3), np.int64)
        pred_full = prior[None] >= THRESHOLDS[:, None, None]
        gt = val_grids[frame_mask]
        cell = cell_mask
        pos = gt == 1
        neg = gt == 0
        for i, pred in enumerate(pred_full):
            table[i, 0] = np.count_nonzero(pred & pos[:, cell] if False else (pred[None] & pos)[:, cell])
            table[i, 1] = np.count_nonzero((pred[None] & neg)[:, cell])
            table[i, 2] = np.count_nonzero((~pred[None] & pos)[:, cell])
        return table

    def best_global(frame_mask):
        table = counts_for(frame_mask, np.ones((ROWS, COLS), bool))
        scores = table[:, 0] / np.maximum(1, table.sum(1))
        index = int(scores.argmax())
        return float(THRESHOLDS[index]), table[index], float(scores[index])

    report = {"prior_global_q": q}
    for role in ("calibrate", "audit", "select", "overlap", "all"):
        mask = np.ones(len(roles), bool) if role == "all" else roles == role
        threshold, counts, score = best_global(mask)
        report[f"oracle_threshold_on_{role}"] = {
            "threshold": threshold,
            "iou": score,
            "tp": int(counts[0]),
            "fp": int(counts[1]),
            "fn": int(counts[2]),
        }
    # Protocol: choose on calibrate, score audit. Also the v2 grid 0.20-0.45.
    cal = roles == "calibrate"
    aud = roles == "audit"
    threshold, _, _ = best_global(cal)
    audit_table = counts_for(aud, np.ones((ROWS, COLS), bool))
    index = int(np.argmin(np.abs(THRESHOLDS - threshold)))
    report["prior_calibrate_threshold_on_audit"] = {
        "threshold": threshold,
        "audit_iou": float(audit_table[index, 0] / max(1, audit_table[index].sum())),
        "tp": int(audit_table[index, 0]),
        "fp": int(audit_table[index, 1]),
        "fn": int(audit_table[index, 2]),
    }

    def search_piecewise(frame_mask, pieces):
        tables = [counts_for(frame_mask, piece) for piece in pieces]
        best_score, best_idx = -1.0, None
        ranges = [range(len(THRESHOLDS)) for _ in pieces]
        # Independent zone thresholds. 31^3 is fine; 31^3 = 29791.
        from itertools import product
        for choice in product(*ranges):
            total = np.zeros(3, np.int64)
            for table, i in zip(tables, choice):
                total += table[i]
            score = total[0] / max(1, total.sum())
            if score > best_score:
                best_score = float(score)
                best_idx = choice
        return best_idx, best_score

    zone_masks = [np.zeros((ROWS, COLS), bool) for _ in ZONES]
    for mask, rows in zip(zone_masks, bands):
        mask[rows] = True
    lateral_masks = []
    for cols in lateral:
        mask = np.zeros((ROWS, COLS), bool)
        mask[:, cols] = True
        lateral_masks.append(mask)
    zone_choice, zone_score = search_piecewise(cal, zone_masks)
    lat_choice, lat_score = search_piecewise(cal, lateral_masks)
    def apply_choice(frame_mask, pieces, choice):
        total = np.zeros(3, np.int64)
        for piece, i in zip(pieces, choice):
            total += counts_for(frame_mask, piece)[i]
        return {
            "thresholds": [float(THRESHOLDS[i]) for i in choice],
            "iou": float(total[0] / max(1, total.sum())),
            "tp": int(total[0]),
            "fp": int(total[1]),
            "fn": int(total[2]),
        }
    report["distance_thresholds"] = {
        "calibrate": {**apply_choice(cal, zone_masks, zone_choice), "iou_check": zone_score},
        "audit_at_calibrate_choice": apply_choice(aud, zone_masks, zone_choice),
    }
    report["lateral_thresholds"] = {
        "bands_m": [list(item) for item in LATERAL],
        "calibrate": apply_choice(cal, lateral_masks, lat_choice),
        "audit_at_calibrate_choice": apply_choice(aud, lateral_masks, lat_choice),
    }
    # Temperature scaling of one map is monotone, so a fresh threshold sweep cannot gain.
    # Tails are clipped at 1e-4, which is why the three temperatures differ by ~1e-5.
    logits = np.log(prior.clip(1e-4, 1 - 1e-4) / (1 - prior.clip(1e-4, 1 - 1e-4)))
    base = report["oracle_threshold_on_audit"]["iou"]
    tempered = {}
    gt = val_grids[aud]
    for temperature in (0.5, 1.0, 2.0):
        scaled = 1 / (1 + np.exp(-logits / temperature))
        scores = []
        for cut in THRESHOLDS:
            tp, fp, fn = iou_counts(np.broadcast_to(scaled >= cut, gt.shape), gt)
            scores.append(iou_of(tp, fp, fn))
        tempered[str(temperature)] = float(max(scores))
    report["temperature_best_iou_on_audit_after_resweep"] = tempered
    report["temperature_max_abs_delta_vs_unscaled"] = float(max(abs(value - base) for value in tempered.values()))

    # Morphology is chosen on calibrate and scored on audit.
    chosen = float(report["oracle_threshold_on_calibrate"]["threshold"])
    binary = prior >= chosen
    report["prior_cells_above_calibrate_threshold"] = int(np.count_nonzero(binary))
    ops = {
        "identity": binary,
        "open3": ndimage.binary_opening(binary, iterations=1),
        "close3": ndimage.binary_closing(binary, iterations=1),
        "close_then_open": ndimage.binary_opening(ndimage.binary_closing(binary, iterations=1)),
    }
    morph = {}
    for name, pred_map in ops.items():
        row = {}
        for role, mask in (("calibrate", cal), ("audit", aud)):
            tp, fp, fn = iou_counts(np.broadcast_to(pred_map, val_grids[mask].shape), val_grids[mask])
            row[role] = {"iou": iou_of(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn}
        morph[name] = row
    report["morphology_on_prior"] = morph
    return report


def gt_thickness(grids, roles):
    occupied = grids == 1
    kernel = np.array([[[0, 1, 0], [1, 1, 1], [0, 1, 0]]], bool)
    kept = ndimage.binary_erosion(occupied, structure=kernel, iterations=1)
    # Opening on the occupied mask, then score against GT. This describes label thickness, not a model.
    opened = ndimage.binary_opening(occupied, structure=np.ones((1, 3, 3), bool))
    closed = ndimage.binary_closing(occupied, structure=np.ones((1, 3, 3), bool))
    dilated = ndimage.binary_dilation(occupied, structure=kernel) & ((grids == 0) | occupied)
    _, _, bands = zone_slices()
    out = {}
    for role in ("audit", "all"):
        mask = np.ones(len(grids), bool) if role == "all" else roles == role
        part_occ = occupied[mask]
        item = {}
        for (lo, hi), rows in zip(ZONES, bands):
            base = int(part_occ[:, rows].sum())
            item[f"{lo}-{hi}_survives_cross_erosion"] = int(kept[mask][:, rows].sum()) / max(1, base)
        pred_open = opened[mask]
        pred_dil = dilated[mask]
        gt = grids[mask]
        item["opening_iou"] = iou_of(*iou_counts(pred_open, gt))
        item["closing_iou"] = iou_of(*iou_counts(closed[mask], gt))
        item["one_pixel_dilation_into_free_or_occ_iou"] = iou_of(*iou_counts(pred_dil, gt))
        # Undo dilation by erosion.
        restored = ndimage.binary_erosion(pred_dil, structure=kernel)
        item["erosion_after_dilation_iou"] = iou_of(*iou_counts(restored, gt))
        out[role] = item
    return out


def crop_and_bda_checks():
    # Pixel-centre resize used by static_bev_v2.resize_crop_matrix.
    width, height, scale, left, top = 1024, 540, 1.12, 17, 9
    scaled_w, scaled_h = round(768 * scale), round(384 * scale)
    sx, sy = scaled_w / width, scaled_h / height
    affine = np.array([[sx, 0, (sx - 1) / 2 - left], [0, sy, (sy - 1) / 2 - top], [0, 0, 1]])
    u, v = 100.0, 80.0
    expected_u = (u + 0.5) * sx - 0.5 - left
    expected_v = (v + 0.5) * sy - 0.5 - top
    got = affine @ np.array([u, v, 1.0])
    crop_ok = abs(got[0] - expected_u) < 1e-9 and abs(got[1] - expected_v) < 1e-9

    # BDA: rotate ego points, set T_new = T_old @ R^{-1}, image pixel stays put.
    yaw = np.deg2rad(8.0)
    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw), 0, 0],
        [np.sin(yaw), np.cos(yaw), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], float)
    point = np.array([40.0, -6.0, 0.5, 1.0])
    k = np.array([[800.0, 0, 512.0], [0, 800.0, 270.0], [0, 0, 1.0]])
    t = np.eye(4)
    t[:3, 3] = np.array([1.5, 0.2, 1.4])
    pixel = k @ (t @ point)[:3]
    pixel = pixel[:2] / pixel[2]
    moved = rotation @ point
    t_new = t @ np.linalg.inv(rotation)
    pixel_new = k @ (t_new @ moved)[:3]
    pixel_new = pixel_new[:2] / pixel_new[2]
    forgotten = k @ (t @ moved)[:3]
    forgotten = forgotten[:2] / forgotten[2]
    return {
        "resize_crop_matches_pixel_centers": bool(crop_ok),
        "bda_pixel_error_with_extrinsic_update": float(np.max(np.abs(pixel_new - pixel))),
        "bda_pixel_error_if_gt_rotates_and_extrinsic_does_not": float(np.max(np.abs(forgotten - pixel))),
        "note": "BDA is not implemented in kaggle_lss or static_bev_v2. kaggle_lss augment is mirror only. static_bev_v2 adds crop, photometric jitter and 8% camera dropout.",
    }


def organizer_predictions(folder, info, grids, roles):
    column = "predicted_occupancy_grid"
    if column not in info.columns:
        return {"present": False}
    sample = np.load(resolve(folder, info.iloc[0][column]))
    preds = load_grids(folder, info, column)
    unique = np.unique(preds)
    aud = roles == "audit"
    # These files are binary maps, so the only threshold is the stored 0/1.
    tp, fp, fn = iou_counts(preds[aud] == 1, grids[aud])
    tp_a, fp_a, fn_a = iou_counts(preds == 1, grids)
    return {
        "present": True,
        "shape": list(sample.shape),
        "dtype": str(sample.dtype),
        "unique_values": [int(v) for v in unique[:8]],
        "audit_iou": iou_of(tp, fp, fn),
        "all_val_iou": iou_of(tp_a, fp_a, fn_a),
        "identical_to_gt_frames": int(sum(np.array_equal(preds[i], grids[i]) for i in range(len(grids)))),
    }


def meta_overlap(train, val, test):
    def groups(frame, cols):
        return set(map(tuple, frame[list(cols)].to_numpy()))
    out = {}
    for name, cols in (("rover_date", ("rover", "ride_date")), ("rover_date_time", ("rover", "ride_date", "ride_time"))):
        tr, va, te = groups(train, cols), groups(val, cols), groups(test, cols)
        out[name] = {
            "train": len(tr),
            "val": len(va),
            "test": len(te),
            "train_val": len(tr & va),
            "train_test": len(tr & te),
            "val_test": len(va & te),
            "train_val_test": len(tr & va & te),
        }
    def frames_in(frame, keys):
        pairs = list(zip(frame.rover, frame.ride_date))
        return int(sum(pair in keys for pair in pairs))
    tr_date = groups(train, ("rover", "ride_date"))
    out["frames_on_shared_rover_date"] = {
        "val_in_train": frames_in(val, tr_date),
        "test_in_train": frames_in(test, tr_date),
        "test_in_val": frames_in(test, groups(val, ("rover", "ride_date"))),
    }
    out["shared_rovers"] = {
        "train_val": len(set(train.rover) & set(val.rover)),
        "train_test": len(set(train.rover) & set(test.rover)),
        "val_test": len(set(val.rover) & set(test.rover)),
        "train_only": int(len(set(train.rover) - set(val.rover) - set(test.rover))),
    }
    return out


def convert(value):
    if isinstance(value, dict):
        return {str(k): convert(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [convert(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def main():
    started = time.time()
    print("load tables", flush=True)
    train_dir, train = load_info("train")
    val_dir, val = load_info("val")
    test_dir, test = load_info("test")
    roles = roles_for(train, val)
    print("load grids", flush=True)
    train_grids = load_grids(train_dir, train, "gt_occupancy_grid")
    val_grids = load_grids(val_dir, val, "gt_occupancy_grid")
    print("labels and splits", flush=True)
    report = {
        "seconds_setup": time.time() - started,
        "split_protocol": "static_bev_v2: drop (rover, ride_date) seen in train; fresh groups hashed; roles select,calibrate,select,audit",
        "role_frames": {role: int(np.count_nonzero(roles == role)) for role in ("overlap", "select", "calibrate", "audit")},
        "overlap": meta_overlap(train, val, test),
        "train_labels": summarize_split(train_grids),
        "val_labels": summarize_split(val_grids),
        "composition_val": composition(val, val_grids, roles),
        "duplicates_train": duplicate_grids(train_grids),
        "duplicates_val": duplicate_grids(val_grids),
        "temporal_train": temporal(train, train_grids),
        "temporal_val": temporal(val, val_grids),
        "temporal_test": temporal(test, None),
        "pose_columns_present": [c for c in train.columns if any(s in c.lower() for s in ("pose", "odom", "ego", "yaw", "lat", "lon"))],
        "weather_column_present": any("weather" in c.lower() or "rain" in c.lower() for c in train.columns),
    }
    print("prior", flush=True)
    report["postprocess"] = prior_and_postprocess(train_grids, val_grids, roles)
    report["gt_thickness"] = gt_thickness(val_grids, roles)
    report["geometry_formulas"] = crop_and_bda_checks()
    print("organizer predictions", flush=True)
    report["organizer_val_predictions"] = organizer_predictions(val_dir, val, val_grids, roles)
    print("calibration val", flush=True)
    report["calibration_val"] = calibration(val_dir, val)
    print("visibility audit frames", flush=True)
    audit_info = val.iloc[np.flatnonzero(roles == "audit")]
    audit_grids = val_grids[roles == "audit"]
    report["visibility_audit"] = visibility(val_dir, audit_info, audit_grids)
    print("depth coverage", flush=True)
    report["depth_coverage"] = coverage(val_dir, val, val_grids, n=32)
    report["seconds_total"] = time.time() - started
    out = ROOT / "research" / "diagnostics" / "v3_audit.json"
    out.write_text(json.dumps(convert(report), indent=2))
    print("wrote", out, "in", round(report["seconds_total"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
