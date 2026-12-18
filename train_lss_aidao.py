"""Train and evaluate four-camera LSS and build an audited AIDAO submission."""
import argparse
import io
import json
import logging
import random
import time
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image
from torch.amp import autocast, GradScaler
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

# Columns of info.csv. Every frame carries four views plus their calibration.
CAMERA_NAMES = [
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
]
INTRINSICS_NAMES = [f"{cam}/intrinsic_params" for cam in CAMERA_NAMES]
CAR2CAM_NAMES = [f"{cam}/car_to_cam" for cam in CAMERA_NAMES]
GRID_NAME = "gt_occupancy_grid"

PROJECT = Path(__file__).resolve().parent
PREDICTION_COLUMN = "predicted_occupancy_grid"
GRID_SHAPE = (1, 188, 126)
SPLIT_COUNTS = {"train": 4000, "val": 1000, "test": 2000}
ZONES = (("0_30_m", 0, 30), ("30_60_m", 30, 60), ("60_150_m", 60, 150))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
class AutonomyDataset(Dataset):
    """Frames of four calibrated cameras with an optional BEV occupancy target."""

    def __init__(self, root_dir: Path, mode: str = "train", img_size: tuple[int, int] = (256, 512)):
        assert mode in ("train", "val", "test")
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.img_size = img_size

        csv_path = self.root_dir / "info.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"info.csv not found at {csv_path}")
        self.info = pd.read_csv(csv_path, index_col=0)

        self.img_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.info)

    def _resolve_path(self, raw: str) -> Path:
        """info.csv paths come in several flavours; try them in order of specificity."""
        path = Path(raw)
        if path.is_absolute():
            return path
        if path.parts[0] in (self.root_dir.name, self.mode, f"autonomy_yandex_dataset_{self.mode}"):
            path = Path(*path.parts[1:])
        return self.root_dir / path

    def _load_cameras(self, row: pd.Series) -> tuple[torch.Tensor, torch.Tensor]:
        images, original_hw = [], []
        for cam in CAMERA_NAMES:
            with Image.open(self._resolve_path(row[cam])) as raw:
                image = raw.convert("RGB")
                width, height = image.size
                original_hw.append([height, width])
                images.append(self.img_transform(image))
        return torch.stack(images), torch.tensor(original_hw, dtype=torch.float32)

    def _load_calibration(self, row: pd.Series) -> tuple[torch.Tensor, torch.Tensor]:
        intrinsics, car2cams = [], []
        for intr_col, c2c_col in zip(INTRINSICS_NAMES, CAR2CAM_NAMES):
            intrinsics.append(torch.from_numpy(np.load(self._resolve_path(row[intr_col]))).float())
            car2cams.append(torch.from_numpy(np.load(self._resolve_path(row[c2c_col]))).float())
        return torch.stack(intrinsics), torch.stack(car2cams)

    def _load_grid(self, row: pd.Series) -> torch.Tensor:
        grid = np.load(self._resolve_path(row[GRID_NAME]))
        if grid.shape != GRID_SHAPE:
            raise ValueError(f"Unexpected target shape {grid.shape} in {row[GRID_NAME]}")
        return torch.from_numpy(grid.astype(np.uint8))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.info.iloc[idx]
        images, original_hw = self._load_cameras(row)
        intrinsics, car2cams = self._load_calibration(row)

        sample = {
            "images": images,            # cams x 3 x H x W
            "intrinsics": intrinsics,    # cams x 3 x 4
            "car2cams": car2cams,        # cams x 4 x 4
            "orig_hw": original_hw,      # cams x 2, needed to rescale the intrinsics
            "idx": idx,
        }
        if self.mode != "test":
            sample["grid"] = self._load_grid(row)
        return sample


def photometric_augment_gpu(images: torch.Tensor) -> torch.Tensor:
    """Brightness / contrast / noise jitter, shared across the cameras of one sample."""
    images = images if images.is_floating_point() else images.float()
    device = images.device
    batch = images.shape[0]

    if torch.rand(1, device=device) < 0.8:
        brightness = 0.1 * (2 * torch.rand(batch, 1, 1, 1, 1, device=device) - 1.0)
        images = images + brightness

    if torch.rand(1, device=device) < 0.8:
        contrast = 1.0 + 0.1 * (2 * torch.rand(batch, 1, 1, 1, 1, device=device) - 1.0)
        images = images * contrast

    if torch.rand(1, device=device) < 0.5:
        images = images + torch.randn_like(images) * 0.05

    return images
@dataclass
class LSSConfig:
    H_img: int = 320
    W_img: int = 640
    downsample: int = 8  # backbone stride -> 40 x 80 feature map

    X_MIN: float = 0.0
    X_MAX: float = 150.0
    Y_MIN: float = -50.0
    Y_MAX: float = 50.0
    H_bev: int = 188
    W_bev: int = 126

    D: int = 64
    DEPTH_MIN: float = 1.0
    DEPTH_MAX: float = 120.0
    use_log_depth: bool = False

    Z_MIN: float = -1.0
    Z_MAX: float = 3.0

    @property
    def RES_X(self) -> float:
        return (self.X_MAX - self.X_MIN) / self.H_bev

    @property
    def RES_Y(self) -> float:
        return (self.Y_MAX - self.Y_MIN) / self.W_bev


def extract_K_from_intrinsics(intrinsics: torch.Tensor) -> torch.Tensor:
    """Accept both 3x4 and 3x3 intrinsics, return the 3x3 block."""
    if intrinsics.shape[-1] == 4:
        return intrinsics[..., :3]
    if intrinsics.shape[-1] == 3:
        return intrinsics
    raise ValueError(f"unexpected intrinsics shape: {intrinsics.shape}")


class SEBlock(nn.Module):
    """Squeeze-and-excitation over BEV channels."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(self.pool(x))


class ResidualBlock2D(nn.Module):
    """Conv-BN-ReLU-Conv-BN with a skip connection and optional dilation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        norm_layer=nn.BatchNorm2d,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn1 = norm_layer(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn2 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                norm_layer(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet50Backbone(nn.Module):
    """ImageNet ResNet-50 truncated at layer3, with an FPN merge of /8 and /16."""

    def __init__(self, out_channels: int = 64, weights_path: Path | None = None, pretrained: bool = True):
        super().__init__()
        if not pretrained:
            base = models.resnet50(weights=None)
        elif weights_path is not None:
            base = models.resnet50(weights=None)
            base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        else:
            base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3

        self.lateral_8 = nn.Conv2d(512, out_channels, kernel_size=1)
        self.lateral_16 = nn.Conv2d(1024, out_channels, kernel_size=1)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(self.stem(x))
        feat_8 = self.layer2(x)
        feat_16 = self.layer3(feat_8)

        merged = self.lateral_8(feat_8) + F.interpolate(
            self.lateral_16(feat_16),
            size=feat_8.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return merged


class DepthHead(nn.Module):
    """Categorical depth distribution per feature pixel, with a learned temperature."""

    def __init__(self, feat_channels: int, num_bins: int):
        super().__init__()
        self.conv1 = nn.Conv2d(feat_channels, feat_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(feat_channels)
        self.conv2 = nn.Conv2d(feat_channels, feat_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(feat_channels)
        self.relu = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(feat_channels, num_bins, kernel_size=1)
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.relu(self.bn1(self.conv1(feat)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + feat)

        logits = self.proj(out)
        temperature = torch.exp(self.log_temp).clamp(0.3, 3.0)
        return torch.softmax(logits / temperature, dim=1), logits


class LSSOccupancyModel(nn.Module):
    """Lift-Splat-Shoot with per-frame calibration.

    Shared backbone over the cameras -> depth distribution -> scatter into BEV using
    this frame's calibration -> max/mean fusion across cameras -> dilated decoder.
    """

    def __init__(self, cfg: LSSConfig, weights_path: Path | None, pretrained: bool = True,
                 feat_channels: int = 64, cpu_inverse: bool = False):
        super().__init__()
        self.cfg = cfg
        self.n_cams = len(CAMERA_NAMES)
        self.cpu_inverse = cpu_inverse

        self.backbone = ResNet50Backbone(
            out_channels=feat_channels,
            weights_path=weights_path,
            pretrained=pretrained,
        )
        self.depth_head = DepthHead(feat_channels, cfg.D)

        h_feat = cfg.H_img // cfg.downsample
        w_feat = cfg.W_img // cfg.downsample
        rows, cols = torch.meshgrid(
            torch.arange(h_feat, dtype=torch.float32),
            torch.arange(w_feat, dtype=torch.float32),
            indexing="ij",
        )
        # Pixel centres of the feature map, in resized-image coordinates.
        self.register_buffer("u_resized_flat", ((cols + 0.5) * cfg.downsample).view(1, -1))
        self.register_buffer("v_resized_flat", ((rows + 0.5) * cfg.downsample).view(1, -1))

        self.bev_fusion = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat_channels),
            nn.ReLU(inplace=True),
        )
        self.bev_se = SEBlock(feat_channels)
        self.bev_context = nn.Sequential(
            ResidualBlock2D(feat_channels, 128, dilation=2),
            ResidualBlock2D(128, feat_channels, dilation=4),
        )
        self.bev_decoder = nn.Sequential(
            ResidualBlock2D(feat_channels, 128),
            ResidualBlock2D(128, 128),
            nn.Dropout2d(p=0.1),
            ResidualBlock2D(128, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def _inverse(self, matrix: torch.Tensor) -> torch.Tensor:
        return torch.inverse(matrix.cpu()).to(matrix.device) if self.cpu_inverse else torch.inverse(matrix)

    @torch.no_grad()
    def _compute_bev_indices_for_cam(
        self,
        intrinsics: torch.Tensor,
        car2cam: torch.Tensor,
        orig_hw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map every (feature pixel, depth bin) pair to a flat BEV cell index.

        Invalid pairs — outside the grid or outside the height band — get index -1.
        """
        cfg = self.cfg
        device = intrinsics.device
        batch = intrinsics.shape[0]

        k_inv = self._inverse(extract_K_from_intrinsics(intrinsics))

        # The intrinsics belong to the original image, the feature grid to the resized
        # one, so undo the resize before casting rays.
        orig_h = orig_hw[:, 0:1]
        orig_w = orig_hw[:, 1:2]
        scale_x = cfg.W_img / torch.clamp(orig_w, min=1.0)
        scale_y = cfg.H_img / torch.clamp(orig_h, min=1.0)

        u = self.u_resized_flat.to(device).expand(batch, -1) / scale_x
        v = self.v_resized_flat.to(device).expand(batch, -1) / scale_y
        pixels = torch.stack([u, v, torch.ones_like(u)], dim=1)  # B x 3 x N
        rays = torch.bmm(k_inv, pixels)

        if cfg.use_log_depth:
            depths = torch.logspace(
                math.log10(cfg.DEPTH_MIN), math.log10(cfg.DEPTH_MAX), cfg.D, device=device
            )
        else:
            depths = torch.linspace(cfg.DEPTH_MIN, cfg.DEPTH_MAX, cfg.D, device=device)

        num_pixels = pixels.shape[-1]
        points_cam = rays.view(batch, 3, 1, num_pixels) * depths.view(1, cfg.D, 1)
        points_cam = torch.cat(
            [points_cam, torch.ones((batch, 1, cfg.D, num_pixels), device=device)], dim=1
        )

        cam2car = self._inverse(car2cam)
        points_car = torch.bmm(cam2car, points_cam.view(batch, 4, -1)).view(batch, 4, cfg.D, num_pixels)
        x_car, y_car, z_car = points_car[:, 0], points_car[:, 1], points_car[:, 2]

        col = torch.floor((x_car - cfg.X_MIN) / cfg.RES_X).long()
        row = torch.floor((y_car - cfg.Y_MIN) / cfg.RES_Y).long()
        valid = (
            (z_car >= cfg.Z_MIN) & (z_car <= cfg.Z_MAX)
            & (col >= 0) & (col < cfg.H_bev)
            & (row >= 0) & (row < cfg.W_bev)
        )

        bev_index = col * cfg.W_bev + row
        bev_index[~valid] = -1

        h_feat = cfg.H_img // cfg.downsample
        w_feat = cfg.W_img // cfg.downsample
        shape = (batch, cfg.D, h_feat, w_feat)
        return (
            bev_index.view(shape).permute(0, 2, 3, 1).contiguous(),
            valid.view(shape).permute(0, 2, 3, 1).contiguous(),
        )

    def lift_splat_single_cam(
        self,
        feat: torch.Tensor,
        depth_prob: torch.Tensor,
        bev_indices: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Weight features by depth probability and sum them into their BEV cells."""
        batch, channels, h_feat, w_feat = feat.shape
        num_bins = depth_prob.shape[1]
        num_cells = self.cfg.H_bev * self.cfg.W_bev

        # Materialize only ray/bin pairs that land inside the BEV.
        features = feat.flatten(2).transpose(1, 2)
        depths = depth_prob.flatten(2).transpose(1, 2).float()
        bev = []
        for b in range(batch):
            selected = valid_mask[b].flatten().nonzero().flatten()
            pixels = selected // num_bins
            weights = depths[b, pixels, selected % num_bins]
            values = features[b, pixels].float() * weights.unsqueeze(1)
            cells = bev_indices[b].flatten()[selected]
            pooled = values.new_zeros((num_cells, channels))
            pooled.index_add_(0, cells, values)
            bev.append(pooled)
        return torch.stack(bev).transpose(1, 2).reshape(
            batch, channels, self.cfg.H_bev, self.cfg.W_bev
        )

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor,
        car2cams: torch.Tensor,
        orig_hw: torch.Tensor,
    ) -> torch.Tensor:
        batch, n_cams = images.shape[:2]
        assert n_cams == self.n_cams, f"expected {self.n_cams} cameras, got {n_cams}"

        bev_per_cam = []
        for cam in range(n_cams):
            feat = self.backbone(images[:, cam])
            depth_prob, _ = self.depth_head(feat)
            with autocast(images.device.type, enabled=False) if images.is_cuda else nullcontext():
                bev_indices, valid_mask = self._compute_bev_indices_for_cam(
                    intrinsics[:, cam], car2cams[:, cam], orig_hw[:, cam]
                )
            bev_per_cam.append(self.lift_splat_single_cam(feat, depth_prob, bev_indices, valid_mask))

        stacked = torch.stack(bev_per_cam, dim=1)
        # Max keeps the most confident camera, mean keeps agreement between them.
        fused = self.bev_fusion(torch.cat([stacked.max(dim=1).values, stacked.mean(dim=1)], dim=1))
        fused = self.bev_se(fused)
        return self.bev_decoder(self.bev_context(fused))
def soft_miou_loss(logits: torch.Tensor, grid: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable stand-in for the mean IoU, masked to the labelled cells."""
    valid = grid != 255

    probs = torch.sigmoid(logits).squeeze(1)
    target = (grid == 1).float().squeeze(1)
    mask = valid.float().squeeze(1)

    inter_pos = (mask * probs * target).sum()
    union_pos = (mask * (probs + target - probs * target)).sum() + eps

    neg_probs, neg_target = 1.0 - probs, 1.0 - target
    inter_neg = (mask * neg_probs * neg_target).sum()
    union_neg = (mask * (neg_probs + neg_target - neg_probs * neg_target)).sum() + eps

    return 1.0 - 0.5 * (inter_pos / union_pos + inter_neg / union_neg)




def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_device(name: str) -> tuple[torch.device, bool]:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process")

    matrix = torch.eye(4, device=device).expand(2, -1, -1).contiguous()
    cpu_inverse = False
    try:
        torch.testing.assert_close(torch.inverse(matrix), matrix)
    except (RuntimeError, NotImplementedError):
        if name != "mps":
            raise
        cpu_inverse = True

    values = torch.ones((3, 2), device=device, requires_grad=True)
    output = values.new_zeros((2, 2)).index_add_(0, torch.tensor([0, 0, 1], device=device), values)
    output.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))
    logging.info("device=%s inverse=%s index_add=forward/backward OK", device, "cpu" if cpu_inverse else device)
    return device, cpu_inverse


def make_loader(dataset, args, device, *, shuffle=False, seed=None):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        pin_memory=device.type == "cuda", generator=generator,
        persistent_workers=bool(args.workers),
    )


def inputs_for(batch, device):
    return tuple(batch[key].to(device, non_blocking=True) for key in (
        "images", "intrinsics", "car2cams", "orig_hw",
    ))


def autocast_for(device):
    return autocast("cuda") if device.type == "cuda" else nullcontext()


def class_balance(dataset, device):
    positive = negative = 0
    for split in dataset.datasets if isinstance(dataset, ConcatDataset) else (dataset,):
        for path in split.info[GRID_NAME]:
            grid = np.load(split._resolve_path(path))
            positive += int(np.count_nonzero(grid == 1))
            negative += int(np.count_nonzero(grid == 0))
    if not positive or not negative:
        raise ValueError("Training split must contain both free and occupied cells")
    logging.info("training labels free=%d occupied=%d pos_weight=%.6f", negative, positive, negative / positive)
    return torch.tensor(negative / positive, dtype=torch.float32, device=device)


def compute_loss(logits, grid, pos_weight):
    valid = grid != 255
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), (grid == 1).float(), weight=valid.float(), pos_weight=pos_weight,
        reduction="sum",
    ) / valid.sum().clamp_min(1)
    return bce + 0.3 * soft_miou_loss(logits.float(), grid)


def zone_grid(cfg):
    x = cfg.X_MIN + (np.arange(cfg.H_bev) + 0.5) * cfg.RES_X
    rows = [np.flatnonzero((x >= low) & (x < high)) for _, low, high in ZONES]
    zones = np.full(GRID_SHAPE, -1, dtype=np.int8)
    for zone, indices in enumerate(rows):
        zones[:, indices, :] = zone
    return zones


def sanity_check(model, dataset, device, zones, pos_weight):
    for idx in range(len(dataset)):
        sample = dataset[idx]
        if (sample["grid"] != 255).any():
            break
    else:
        raise ValueError("No labelled frame for sanity check")
    batch = {key: value.unsqueeze(0) for key, value in sample.items() if key != "idx"}
    inputs = inputs_for(batch, device)
    coverage = np.zeros(zones.size, dtype=bool)
    per_camera = {}
    for cam, name in enumerate(CAMERA_NAMES):
        cells, valid_mask = model._compute_bev_indices_for_cam(*(tensor[:, cam] for tensor in inputs[1:]))
        valid = valid_mask.cpu().numpy()
        indices = cells.cpu().numpy()[valid]
        if not indices.size or not np.all((indices >= 0) & (indices < coverage.size)):
            raise RuntimeError(f"Invalid BEV projection for {name}")
        coverage[indices] = True
        per_camera[name] = {"valid_pairs": int(indices.size), "unique_cells": int(np.unique(indices).size)}
    by_zone = {}
    for zone, (name, _, _) in enumerate(ZONES):
        mask = zones.flatten() == zone
        covered = int(np.count_nonzero(coverage[mask]))
        if not covered:
            raise RuntimeError(f"Empty BEV coverage in {name}")
        by_zone[name] = {"covered_cells": covered, "total_cells": int(mask.sum())}

    model.train()
    # Keep running statistics from the sanity sample out of the training run.
    buffers = [(value, value.clone()) for value in model.buffers()]
    with autocast_for(device):
        logits = model(*inputs)
        loss = compute_loss(logits, batch["grid"].to(device), pos_weight)
    if logits.shape != (1, *GRID_SHAPE) or not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError("Invalid logits or loss on sanity batch")
    loss.backward()
    for module in (model.backbone, model.depth_head, model.bev_decoder):
        grad = next(module.parameters()).grad
        if grad is None or not torch.isfinite(grad).all() or not torch.any(grad != 0):
            raise RuntimeError(f"Invalid gradient for {type(module).__name__}")
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for value, initial in buffers:
            value.copy_(initial)
    return {"frame_index": idx, "loss": float(loss.detach()), "cameras": per_camera, "zones": by_zone}


def counts_for(pred, occupied, mask):
    tp = int(np.count_nonzero(pred & occupied & mask))
    fp = int(np.count_nonzero(pred & ~occupied & mask))
    fn = int(np.count_nonzero(~pred & occupied & mask))
    return np.array((tp, fp, fn), dtype=np.int64)


def batch_counts(pred, grid, zones):
    occupied = grid == 1
    valid = grid != 255
    masks = [valid] + [valid & (zones == zone) for zone in range(len(ZONES))]
    return np.stack([counts_for(pred, occupied, mask) for mask in masks])


def metric_report(counts):
    report = {}
    for name, (tp, fp, fn) in zip(("global", *(zone[0] for zone in ZONES)), counts.tolist()):
        union = tp + fp + fn
        report[name] = {"iou": tp / union if union else 0.0, "tp": tp, "fp": fp, "fn": fn}
    return report


def best_threshold_for(prob, occupied):
    """Exact sweep of the finite float32 probabilities with the rule prob >= threshold."""
    if not len(prob) or not occupied.any() or not np.isfinite(prob).all():
        raise ValueError("Invalid or empty labelled validation predictions")
    order = np.argsort(prob)[::-1]
    sorted_prob = prob[order]
    ends = np.flatnonzero(np.r_[sorted_prob[1:] != sorted_prob[:-1], True])
    tp = np.cumsum(occupied[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    scores = tp / (int(occupied.sum()) + fp)
    # Among tied optima prefer the more conservative threshold.
    return float(sorted_prob[ends[int(scores.argmax())]])


@torch.inference_mode()
def evaluate(model, loader, device, zones):
    model.eval()
    all_prob, all_occupied, all_zones = [], [], []
    for step, batch in enumerate(loader, 1):
        with autocast_for(device):
            logits = model(*inputs_for(batch, device))
        grid = batch["grid"].numpy()
        valid = grid != 255
        all_prob.append(logits.float().sigmoid().cpu().numpy()[valid])
        all_occupied.append(grid[valid] == 1)
        all_zones.append(np.broadcast_to(zones, grid.shape)[valid])
        if step % 100 == 0:
            logging.info("validation batch %d/%d", step, len(loader))
    prob, occupied, zone_ids = map(np.concatenate, (all_prob, all_occupied, all_zones))
    threshold = best_threshold_for(prob, occupied)
    pred = prob >= threshold
    masks = [np.ones_like(occupied)] + [zone_ids == zone for zone in range(len(ZONES))]
    counts = np.stack([counts_for(pred, occupied, mask) for mask in masks])
    return {"best_threshold": threshold, **metric_report(counts)}


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_checkpoint(path, value):
    temp = path.with_suffix(".pt.tmp")
    torch.save(value, temp)
    temp.replace(path)


def train_stage(model, dataset, val_dataset, args, device, zones, pos_weight, run_dir, stage, threshold=0.5):
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-4},
        {"params": [parameter for name, parameter in model.named_parameters()
                    if not name.startswith("backbone.")], "lr": 5e-4},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * 2)
    scaler = GradScaler("cuda") if device.type == "cuda" else None
    last_path = run_dir / f"{stage}_latest.pt"
    best_path = run_dir / "train_best.pt"
    history = []
    best_score = -1.0
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        expected = {"epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed, "size": len(dataset)}
        if state["configuration"] != expected:
            raise ValueError(f"Cannot resume {stage} with changed settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        history, best_score = state["history"], state["best_score"]
        del state
        logging.info("resuming %s after epoch %d", stage, len(history))

    val_loader = make_loader(val_dataset, args, device) if val_dataset is not None else None
    for epoch in range(len(history) + 1, args.epochs + 1):
        epoch_start = time.monotonic()
        seed_everything(args.seed + epoch)
        loader = make_loader(dataset, args, device, shuffle=True, seed=args.seed + epoch)
        model.train()
        counts = np.zeros((1 + len(ZONES), 3), dtype=np.int64)
        total_loss = updates = 0
        for step, batch in enumerate(loader, 1):
            if (batch["grid"] != 255).any():
                images, *geometry = inputs_for(batch, device)
                grid = batch["grid"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast_for(device):
                    logits = model(photometric_augment_gpu(images), *geometry)
                    loss = compute_loss(logits, grid, pos_weight)
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                total_loss += float(loss.detach())
                updates += 1
                pred = logits.detach().float().sigmoid().ge(threshold).cpu().numpy()
                counts += batch_counts(pred, batch["grid"].numpy(), zones)
            if step == 1 or step % 100 == 0:
                logging.info("%s epoch %d/%d batch %d/%d loss=%.5f elapsed=%.1fs",
                             stage, epoch, args.epochs, step, len(loader), total_loss / max(updates, 1),
                             time.monotonic() - epoch_start)
        del loader
        training_seconds = time.monotonic() - epoch_start
        entry = {"epoch": epoch, "training_seconds": training_seconds,
                 "train_loss": total_loss / updates, "train_threshold": threshold,
                 "train": metric_report(counts)}
        if val_loader is not None:
            entry["val"] = evaluate(model, val_loader, device, zones)
            score = entry["val"]["global"]["iou"]
            if score > best_score:
                best_score = score
                save_checkpoint(best_path, {"model": model.state_dict(), "validation_epoch": entry})
        entry["epoch_seconds"] = time.monotonic() - epoch_start
        history.append(entry)
        logging.info("%s epoch result %s", stage, json.dumps(entry))
        scheduler.step()
        save_checkpoint(last_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "history": history, "best_score": best_score,
            "configuration": {"epochs": args.epochs, "batch_size": args.batch_size,
                              "seed": args.seed, "size": len(dataset)},
        })
        write_json(run_dir / f"{stage}_history.json", history)
    return history


def prediction_names(info):
    if PREDICTION_COLUMN not in info or len(info) != SPLIT_COUNTS["test"]:
        raise ValueError(f"Expected {PREDICTION_COLUMN} for exactly {SPLIT_COUNTS['test']} test rows")
    names = []
    for raw in info[PREDICTION_COLUMN]:
        if not isinstance(raw, str):
            raise ValueError(f"Invalid prediction path {raw!r}")
        name = Path(raw).name
        if not name.endswith(".npy") or "\\" in name:
            raise ValueError(f"Invalid prediction filename {name!r}")
        names.append(f"predicted_static_grids/{name}")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate prediction filenames")
    return names


def audit_submission(path, csv_path, names):
    occupied = 0
    with zipfile.ZipFile(path) as archive:
        entries = archive.namelist()
        if len(entries) != len(names) + 1 or set(entries) != {"info.csv", *names}:
            raise ValueError("ZIP entries differ from test/info.csv")
        if archive.read("info.csv") != csv_path.read_bytes():
            raise ValueError("ZIP info.csv differs from the original")
        for name in names:
            grid = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
            if grid.shape != GRID_SHAPE or grid.dtype != np.int32 or not np.all((grid == 0) | (grid == 1)):
                raise ValueError(f"Invalid predicted grid {name}: shape={grid.shape}, dtype={grid.dtype}")
            occupied += int(np.count_nonzero(grid))
    return {"passed": True, "files": len(names), "shape": list(GRID_SHAPE), "dtype": "int32",
            "values_allowed": [0, 1], "occupied_cells": occupied,
            "occupied_fraction": occupied / (len(names) * int(np.prod(GRID_SHAPE)))}


@torch.inference_mode()
def make_submission(model, dataset, names, args, device, threshold, run_dir):
    model.eval()
    csv_path = dataset.root_dir / "info.csv"
    path = run_dir / "submission.zip"
    temp = path.with_suffix(".zip.tmp")
    loader = make_loader(dataset, args, device)
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.write(csv_path, "info.csv")
        for step, batch in enumerate(loader, 1):
            with autocast_for(device):
                logits = model(*inputs_for(batch, device))
            prob = logits.float().sigmoid().cpu().numpy()
            if not np.isfinite(prob).all():
                raise ValueError(f"Non-finite test probabilities in batch {step}")
            for idx, grid in zip(batch["idx"].tolist(), (prob >= threshold).astype(np.int32)):
                buffer = io.BytesIO()
                np.save(buffer, grid, allow_pickle=False)
                archive.writestr(names[idx], buffer.getvalue())
            if step % 100 == 0:
                logging.info("test batch %d/%d", step, len(loader))
    report = audit_submission(temp, csv_path, names)
    temp.replace(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT)
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "runs/lss_aidao")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--refit", action="store_true", help="Train a fresh model on train+val after validation")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive and workers must be nonnegative")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")],
    )
    cfg = LSSConfig()
    datasets = {}
    for split, expected in SPLIT_COUNTS.items():
        if args.audit_only and split != "test":
            continue
        root = args.data_root / split
        if not (root / "info.csv").is_file():
            root = args.data_root / f"autonomy_yandex_dataset_{split}"
        datasets[split] = AutonomyDataset(root, mode=split, img_size=(cfg.H_img, cfg.W_img))
        if len(datasets[split]) != expected:
            raise ValueError(f"Expected {expected} {split} frames, got {len(datasets[split])}")
    test = datasets["test"]
    names = prediction_names(test.info)
    logging.info("test column=%s files=%d example=%s", PREDICTION_COLUMN, len(names), names[0])
    if args.audit_only:
        report = audit_submission(run_dir / "submission.zip", test.root_dir / "info.csv", names)
        write_json(run_dir / "submission_audit.json", report)
        logging.info("submission audit %s", json.dumps(report))
        return
    if not (args.resume or args.sanity_only) and (run_dir / "train_latest.pt").exists():
        parser.error("Existing training checkpoint. Use --resume or a different --run-dir.")

    torch.set_num_threads(4)
    torch.hub.set_dir(str(run_dir / "torch_hub"))
    seed_everything(args.seed)
    device, cpu_inverse = configure_device(args.device)
    weights_path = args.data_root / "resnet50_imagenet1k_default.pth"
    weights_path = weights_path if weights_path.is_file() else None

    def make_model(pretrained=True):
        return LSSOccupancyModel(cfg, weights_path, pretrained, cpu_inverse=cpu_inverse).to(
            device, memory_format=torch.channels_last
        )

    model = make_model()
    zones = zone_grid(cfg)
    train = datasets["train"]
    pos_weight = class_balance(train, device)
    sanity = sanity_check(model, train, device, zones, pos_weight)
    write_json(run_dir / "sanity.json", {"device": str(device), "seed": args.seed, **sanity})
    logging.info("sanity %s", json.dumps(sanity))
    if args.sanity_only:
        return

    history = train_stage(model, train, datasets["val"], args, device, zones, pos_weight, run_dir, "train")
    best = torch.load(run_dir / "train_best.pt", map_location="cpu", weights_only=True)
    selected = best["validation_epoch"]
    threshold = selected["val"]["best_threshold"]
    model.load_state_dict(best["model"])
    del best
    report = {
        "device": str(device), "seed": args.seed, "batch_size": args.batch_size, "epochs": args.epochs,
        "training_seconds": sum(entry["training_seconds"] for entry in history),
        "training_and_validation_seconds": sum(entry["epoch_seconds"] for entry in history),
        "best_epoch": selected["epoch"], **selected["val"],
    }
    write_json(run_dir / "validation.json", report)
    logging.info("selected validation %s", json.dumps(report))

    if args.refit:
        seed_everything(args.seed)
        model = make_model()
        combined = ConcatDataset([train, datasets["val"]])
        final_history = train_stage(model, combined, None, args, device, zones,
                                    class_balance(combined, device), run_dir, "refit", threshold)
        report["refit_training_seconds"] = sum(entry["training_seconds"] for entry in final_history)
        write_json(run_dir / "validation.json", report)

    audit = make_submission(model, test, names, args, device, threshold, run_dir)
    audit.update({"best_threshold": threshold, "model_stage": "refit" if args.refit else "train"})
    write_json(run_dir / "submission_audit.json", audit)
    logging.info("submission audit %s", json.dumps(audit))


if __name__ == "__main__":
    main()
