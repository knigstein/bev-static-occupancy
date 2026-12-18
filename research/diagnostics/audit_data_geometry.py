"""Measure labels, axes, camera coverage and depth-bin spacing.

Reads train/val labels and calibrations. Does not read test images and does
not train. Coverage uses the geometric frustum, not a trained depth head.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle_lss"))

from model import COLS, ROWS, Config, projection, row_centers  # noqa: E402

CAMERAS = (
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
)
ZONES = ((0, 30), (30, 60), (60, 150))


def split_dir(name):
    path = ROOT / f"autonomy_yandex_dataset_{name}"
    return path if path.is_dir() else ROOT / name


def resolve(folder, relative):
    path = Path(relative)
    return folder / path.parent.name / path.name


def load_split(name):
    folder = split_dir(name)
    info = pd.read_csv(folder / "info.csv", index_col=0)
    return folder, info


def label_audit(folder, info):
    counts = np.zeros(256, dtype=np.int64)
    empty = 0
    zone_valid = np.zeros(3, dtype=np.int64)
    zone_occupied = np.zeros(3, dtype=np.int64)
    band_valid = np.zeros(4, dtype=np.int64)
    band_occupied = np.zeros(4, dtype=np.int64)
    centers = row_centers().numpy()
    zone_rows = [(centers >= lo) & (centers < hi) for lo, hi in ZONES]
    for relative in info.gt_occupancy_grid:
        grid = np.load(resolve(folder, relative))
        if grid.shape != (1, ROWS, COLS):
            raise ValueError(f"unexpected grid {relative}: {grid.shape}")
        flat = grid.reshape(-1)
        counts += np.bincount(flat.astype(np.int32), minlength=256)
        valid = (grid[0] == 0) | (grid[0] == 1)
        occupied = grid[0] == 1
        if not valid.any():
            empty += 1
        for zone, rows in enumerate(zone_rows):
            zone_valid[zone] += int(valid[rows].sum())
            zone_occupied[zone] += int(occupied[rows].sum())
        transition = np.zeros_like(valid)
        for shifted, source in (
            (valid[:, 1:] & valid[:, :-1] & (occupied[:, 1:] != occupied[:, :-1]), (slice(None), slice(1, None))),
            (valid[1:, :] & valid[:-1, :] & (occupied[1:, :] != occupied[:-1, :]), (slice(1, None), slice(None))),
        ):
            marked = np.zeros_like(valid)
            marked[source] = shifted
            transition |= marked
            opposite = np.zeros_like(valid)
            if source[1].start == 1:
                opposite[:, :-1] = shifted
            else:
                opposite[:-1, :] = shifted
            transition |= opposite
        distance = np.full(valid.shape, 99, dtype=np.int16)
        distance[transition & valid] = 0
        frontier = transition & valid
        for radius in range(1, 4):
            grown = frontier.copy()
            grown[:, 1:] |= frontier[:, :-1]
            grown[:, :-1] |= frontier[:, 1:]
            grown[1:, :] |= frontier[:-1, :]
            grown[:-1, :] |= frontier[1:, :]
            grown &= valid & (distance > radius)
            distance[grown] = radius
            frontier = frontier | grown
        for radius in range(4):
            selected = valid & (distance <= radius)
            band_valid[radius] += int(selected.sum())
            band_occupied[radius] += int((selected & occupied).sum())
    return {
        "frames": int(len(info)),
        "empty_frames": empty,
        "values": {str(i): int(counts[i]) for i in range(256) if counts[i]},
        "zones": {
            f"{lo}-{hi}": {
                "valid": int(zone_valid[i]),
                "occupied": int(zone_occupied[i]),
                "grid_cells_per_frame": int(zone_rows[i].sum() * COLS),
            }
            for i, (lo, hi) in enumerate(ZONES)
        },
        "boundary_band_valid": band_valid.tolist(),
        "boundary_band_occupied": band_occupied.tolist(),
    }


def shift_iou(folder, info):
    """Occupied IoU of the ground truth against itself shifted by one cell."""
    totals = {key: np.zeros(3, dtype=np.int64) for key in ("row", "col")}
    for relative in info.gt_occupancy_grid:
        grid = np.load(resolve(folder, relative))[0]
        valid = (grid == 0) | (grid == 1)
        for axis, key in ((0, "row"), (1, "col")):
            moved = np.roll(grid, 1, axis=axis)
            both = valid & np.roll(valid, 1, axis=axis)
            both &= (moved == 0) | (moved == 1)
            pred = moved == 1
            truth = grid == 1
            totals[key][0] += int(np.count_nonzero(pred & truth & both))
            totals[key][1] += int(np.count_nonzero(pred & ~truth & both))
            totals[key][2] += int(np.count_nonzero(~pred & truth & both))
    out = {}
    for key, counts in totals.items():
        tp, fp, fn = (int(v) for v in counts)
        out[key] = {"tp": tp, "fp": fp, "fn": fn, "occupied_iou": tp / max(1, tp + fp + fn)}
    return out


def constant_metrics(folder, info):
    from metrics import summarize

    grids = []
    for relative in info.gt_occupancy_grid:
        grids.append(np.load(resolve(folder, relative)))
    target = np.stack(grids)
    ones = np.ones_like(target)
    report = summarize(ones, target, thresholds=(0.5,))["thresholds"]["0.5"]
    report.pop("frames")
    return report


def calibration_audit(folder, info, limit):
    stats = {camera: [] for camera in CAMERAS}
    y_hits = {camera: {"positive_y": 0, "negative_y": 0, "positive_in": 0, "negative_in": 0} for camera in CAMERAS}
    sample = info.iloc[:limit]
    for _, row in sample.iterrows():
        grid = np.load(resolve(folder, row.gt_occupancy_grid))[0]
        occupied = grid == 1
        for camera in CAMERAS:
            intrinsic = np.load(resolve(folder, row[f"{camera}/intrinsic_params"]))
            extrinsic = np.load(resolve(folder, row[f"{camera}/car_to_cam"]))
            k = intrinsic[:, :3]
            stats[camera].append({
                "k_shape": list(intrinsic.shape),
                "t_shape": list(extrinsic.shape),
                "k_last_col_abs": float(np.abs(intrinsic[:, 3]).max()) if intrinsic.shape[1] == 4 else 0.0,
                "fx": float(k[0, 0]),
                "fy": float(k[1, 1]),
                "cx": float(k[0, 2]),
                "cy": float(k[1, 2]),
                "forward_xyz": np.linalg.inv(extrinsic)[:3, 2].tolist(),
                "right_xyz": np.linalg.inv(extrinsic)[:3, 0].tolist(),
            })
        rows_idx, cols_idx = np.nonzero(occupied)
        if len(rows_idx) == 0:
            continue
        choice = np.linspace(0, len(rows_idx) - 1, num=min(400, len(rows_idx)), dtype=int)
        rows_idx, cols_idx = rows_idx[choice], cols_idx[choice]
        x = (rows_idx + 0.5) * (150 / ROWS)
        y = (cols_idx + 0.5) * (100 / COLS) - 50
        points = np.stack([x, y, np.full_like(x, 0.5), np.ones_like(x)], axis=0)
        for camera in CAMERAS:
            intrinsic = np.load(resolve(folder, row[f"{camera}/intrinsic_params"]))
            extrinsic = np.load(resolve(folder, row[f"{camera}/car_to_cam"]))
            projected = intrinsic[:, :3] @ (extrinsic @ points)[:3]
            visible = projected[2] > 0
            positive = y > 0
            y_hits[camera]["positive_y"] += int(positive.sum())
            y_hits[camera]["negative_y"] += int((~positive).sum())
            y_hits[camera]["positive_in"] += int(np.count_nonzero(visible & positive))
            y_hits[camera]["negative_in"] += int(np.count_nonzero(visible & ~positive))
    summary = {}
    for camera, rows in stats.items():
        fx = np.array([row["fx"] for row in rows])
        forward = np.array([row["forward_xyz"] for row in rows])
        right = np.array([row["right_xyz"] for row in rows])
        summary[camera] = {
            "frames": len(rows),
            "k_shape": rows[0]["k_shape"],
            "t_shape": rows[0]["t_shape"],
            "max_abs_k_last_column": max(row["k_last_col_abs"] for row in rows),
            "fx_median": float(np.median(fx)),
            "fy_median": float(np.median([row["fy"] for row in rows])),
            "cx_median": float(np.median([row["cx"] for row in rows])),
            "cy_median": float(np.median([row["cy"] for row in rows])),
            "optical_axis_median_xyz": forward.mean(0).tolist(),
            "camera_right_median_xyz": right.mean(0).tolist(),
            "positive_depth_rate_y_pos": y_hits[camera]["positive_in"] / max(1, y_hits[camera]["positive_y"]),
            "positive_depth_rate_y_neg": y_hits[camera]["negative_in"] / max(1, y_hits[camera]["negative_y"]),
        }
    return summary


def coverage_audit(folder, info, limit):
    cfg = Config()
    depths = torch.logspace(0, float(np.log10(cfg.DEPTH_MAX)), cfg.D)
    centers = row_centers()
    zone_rows = [(centers >= lo) & (centers < hi) for lo, hi in ZONES]
    camera_zone = np.zeros((4, 3), dtype=np.int64)
    any_zone = np.zeros(3, dtype=np.int64)
    labelled = np.zeros((4, 3), dtype=np.int64)
    occupied_hits = np.zeros((4, 3), dtype=np.int64)
    free_hits = np.zeros((4, 3), dtype=np.int64)
    valid_zone = np.zeros(3, dtype=np.int64)
    occupied_zone = np.zeros(3, dtype=np.int64)
    windows = {
        "[-1,3)": 0,
        "[-2,2)": 0,
        "[0,2)": 0,
        "[-1,5)": 0,
    }
    window_occupied = {key: 0 for key in windows}
    occupied_total = 0
    sample = info.iloc[:limit]
    for _, row in sample.iterrows():
        k, t, hw = [], [], []
        for camera in CAMERAS:
            intrinsic = np.load(resolve(folder, row[f"{camera}/intrinsic_params"]))
            k.append(intrinsic[:, :3])
            t.append(np.load(resolve(folder, row[f"{camera}/car_to_cam"])))
            from PIL import Image
            with Image.open(resolve(folder, row[camera])) as image:
                hw.append((image.height, image.width))
        k = torch.tensor(np.stack(k), dtype=torch.float64).unsqueeze(0)
        t = torch.tensor(np.stack(t), dtype=torch.float32).unsqueeze(0)
        hw = torch.tensor(hw, dtype=torch.float32).unsqueeze(0)
        view, _depth, _pixel, index = projection(k, t, hw, 40, 80, depths)
        grid = np.load(resolve(folder, row.gt_occupancy_grid))[0]
        valid = (grid == 0) | (grid == 1)
        occupied = grid == 1
        occupied_total += int(occupied.sum())
        per_camera = []
        for cam in range(4):
            mask = torch.zeros(ROWS * COLS, dtype=torch.bool)
            selected = index[view % 4 == cam]
            mask[selected] = True
            per_camera.append(mask.view(ROWS, COLS).numpy())
        union = np.zeros((ROWS, COLS), dtype=bool)
        for cam, mask in enumerate(per_camera):
            union |= mask
            for zone, rows in enumerate(zone_rows):
                camera_zone[cam, zone] += int(mask[rows].sum())
                labelled[cam, zone] += int((mask & valid)[rows].sum())
                occupied_hits[cam, zone] += int((mask & occupied)[rows].sum())
                free_hits[cam, zone] += int((mask & (grid == 0))[rows].sum())
        for zone, rows in enumerate(zone_rows):
            any_zone[zone] += int(union[rows].sum())
            valid_zone[zone] += int(valid[rows].sum())
            occupied_zone[zone] += int(occupied[rows].sum())
        # Height-window sensitivity reuses the unfiltered ray set from a local copy.
        for name, z0, z1 in (("[-1,3)", -1, 3), ("[-2,2)", -2, 2), ("[0,2)", 0, 2), ("[-1,5)", -1, 5)):
            hits = _z_mask(k[0], t[0], hw[0], depths, z0, z1)
            windows[name] += int(hits.sum())
            window_occupied[name] += int((hits & occupied).sum())
    frames = len(sample)
    return {
        "frames": frames,
        "feature_grid": [40, 80],
        "depths": cfg.D,
        "camera_cells_by_zone": {
            camera: {f"{lo}-{hi}": int(camera_zone[i, j]) for j, (lo, hi) in enumerate(ZONES)}
            for i, camera in enumerate(CAMERAS)
        },
        "union_cells_by_zone": {f"{lo}-{hi}": int(any_zone[j]) for j, (lo, hi) in enumerate(ZONES)},
        "valid_cells_by_zone": {f"{lo}-{hi}": int(valid_zone[j]) for j, (lo, hi) in enumerate(ZONES)},
        "occupied_cells_by_zone": {f"{lo}-{hi}": int(occupied_zone[j]) for j, (lo, hi) in enumerate(ZONES)},
        "covered_valid_by_camera": {
            camera: {f"{lo}-{hi}": int(labelled[i, j]) for j, (lo, hi) in enumerate(ZONES)}
            for i, camera in enumerate(CAMERAS)
        },
        "covered_occupied_by_camera": {
            camera: {f"{lo}-{hi}": int(occupied_hits[i, j]) for j, (lo, hi) in enumerate(ZONES)}
            for i, camera in enumerate(CAMERAS)
        },
        "covered_free_by_camera": {
            camera: {f"{lo}-{hi}": int(free_hits[i, j]) for j, (lo, hi) in enumerate(ZONES)}
            for i, camera in enumerate(CAMERAS)
        },
        "height_window_cell_hits": windows,
        "height_window_occupied_hits": window_occupied,
        "occupied_cells": occupied_total,
    }


def _z_mask(k, t, hw, depths, z_min, z_max):
    height, width = 20, 40  # coarser than the model grid; used only for window comparison
    mask = np.zeros((ROWS, COLS), dtype=bool)
    for cam in range(k.shape[0]):
        v, u = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        uu = (u.flatten() + 0.5) * (hw[cam, 1] / width) - 0.5
        vv = (v.flatten() + 0.5) * (hw[cam, 0] / height) - 0.5
        uv1 = torch.stack((uu, vv, torch.ones_like(uu)))
        rays = torch.linalg.solve(k[cam].float(), uv1.float())
        cam_to_car = torch.linalg.inv(t[cam].float())
        direction = cam_to_car[:3, :3] @ rays
        xyz = direction[:, None, :] * depths[None, :, None] + cam_to_car[:3, 3, None, None]
        x, y, z = xyz.unbind(0)
        keep = (z >= z_min) & (z < z_max)
        row = torch.floor(x * (ROWS / 150)).long()
        col = torch.floor((y + 50) * (COLS / 100)).long()
        keep &= (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS)
        rr = row[keep].numpy()
        cc = col[keep].numpy()
        mask[rr, cc] = True
    return mask


def depth_table():
    depths = torch.logspace(0, float(np.log10(160)), 96).numpy()
    gaps = np.diff(depths)
    points = [1, 10, 30, 60, 100, 150]
    table = []
    for meter in points:
        index = int(np.argmin(np.abs(depths - meter)))
        gap = float(gaps[min(index, len(gaps) - 1)])
        table.append({"meters": meter, "bin_center": float(depths[index]), "gap_to_next_m": gap, "gap_in_cells": gap / (150 / ROWS)})
    linear = np.linspace(1, 160, 96)
    return {"log_endpoints": [float(depths[0]), float(depths[-1])], "log_gaps": table,
            "linear_gap_m": float(linear[1] - linear[0]),
            "cell_m": 150 / ROWS}


def main():
    out = ROOT / "research" / "diagnostics" / "geometry_audit.json"
    val_folder, val_info = load_split("val")
    train_folder, train_info = load_split("train")
    print("labels val", flush=True)
    val_labels = {
        "values_empty_zones_bands": label_audit(val_folder, val_info),
        "shift_iou": shift_iou(val_folder, val_info),
        "all_occupied": constant_metrics(val_folder, val_info),
    }
    print("labels train sample for value support", flush=True)
    train_values = label_audit(train_folder, train_info.iloc[:200])
    print("calibration", flush=True)
    calibration = calibration_audit(val_folder, val_info, limit=30)
    print("coverage", flush=True)
    coverage = coverage_audit(val_folder, val_info, limit=20)
    report = {
        "val": val_labels,
        "train_first_200_value_support": train_values["values"],
        "calibration_first_30_val": calibration,
        "coverage_first_20_val": coverage,
        "depth_bins": depth_table(),
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
