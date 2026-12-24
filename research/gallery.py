"""Signed residual transfer for the C68 gallery stage.

Use precomputed C59 scores, frozen visual descriptors and anonymized trip
metadata. Pass only eligible donors. Slice queries into batches to bound
pairwise memory. No query labels are accepted by the prediction API.
"""

from dataclasses import dataclass

import cv2
import numpy as np

THRESHOLD = np.float32(0.36)
GRID = (188, 126)
TILES = (10, 9)


@dataclass(frozen=True)
class Scenes:
    scores: np.ndarray
    visual: np.ndarray
    rgb: np.ndarray
    vehicle: np.ndarray
    trip: np.ndarray
    phase: np.ndarray
    days: np.ndarray

    def __post_init__(self):
        n = len(self.scores)
        if (
            not n
            or self.scores.shape != (n, *GRID)
            or not np.isfinite(self.scores).all()
        ):
            raise ValueError("Expected finite scores on a batch of 188 by 126 grids")
        for x in (self.visual, self.rgb):
            if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
                raise ValueError("Each scene needs two finite descriptor vectors")
        if not self.visual.any(axis=1).all():
            raise ValueError(
                "Missing visual descriptor: refusing a zero-filled cache row"
            )
        for x in (self.vehicle, self.trip, self.phase, self.days):
            if x.shape != (n,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
                raise ValueError("Use aligned numeric IDs, phases and day offsets")


def _pool(x):
    return np.stack(
        [cv2.resize(row, TILES[::-1], interpolation=cv2.INTER_AREA) for row in x]
    )


def _features(scenes):
    p = scenes.scores.astype("f", copy=False)
    center = _pool(p.clip(0, 1))
    planes = np.stack(
        [
            center,
            _pool((p - THRESHOLD) ** 2),
            _pool((p >= THRESHOLD).astype("f")),
            np.stack([cv2.Sobel(row, -1, 1, 0) / 8 for row in center]),
            np.stack([cv2.Sobel(row.T, -1, 1, 0).T / 8 for row in center]),
        ],
        axis=-1,
    )
    padded = np.pad(planes, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    # The central tile is deliberately counted twice in the distance.
    offsets = ((0, 1), (1, 0), (1, 2), (2, 1), (1, 1), (1, 1))
    patches = np.concatenate(
        [padded[:, i : i + 10, j : j + 9] for i, j in offsets], axis=-1
    )
    return center.reshape(len(p), -1), patches


def _residuals(p, labels):
    if labels.shape != p.shape or not np.isin(labels, (0, 1, 255)).all():
        raise ValueError("Expected aligned donor labels in {0, 1, 255}")
    w = (1 - abs(p - THRESHOLD) / 0.22).clip(0) * (labels != 255)
    num = _pool(w * ((labels == 1) - p - 0.033))
    den = _pool(w)
    mean = num.sum((1, 2)) / den.sum((1, 2)).clip(0.001)
    error = (num / den.clip(0.001)).clip(-0.35, 0.35)
    mass = den.clip(0, 0.18)
    return np.stack((mass * error, mass * (error - mean[:, None, None]), mass), axis=-1)


def _cosine(x, y):
    center = y.mean(0)

    def norm(a):
        z = a - center
        return z / np.linalg.norm(z, axis=1, keepdims=True).clip(0.01)

    return norm(x) @ norm(y).T


def correction(query: Scenes, donors: Scenes, donor_labels: np.ndarray) -> np.ndarray:
    """Return one additive score field per eligible query, bounded by ±0.055.

    Use a shared ID namespace. Training and evaluation partitions, calendar
    eligibility and protection of exceptional dates belong to the caller.
    """
    qmap, qpatch = _features(query)
    dmap, dpatch = _features(donors)
    bank = _residuals(donors.scores.astype("f", copy=False), donor_labels)
    allowed = (query.vehicle[:, None] != donors.vehicle) & (
        query.trip[:, None] != donors.trip
    )
    sync = allowed & (query.phase[:, None] == donors.phase)
    gap = abs(query.days.astype("d")[:, None] - donors.days).astype("f")
    visual = _cosine(query.visual, donors.visual)
    color = _cosine(query.rgb, donors.rgb)
    layout = _cosine(qmap, dmap)

    def affinity(x, scale):
        return np.exp(scale * (x - 0.4).clip(-1, 0.5))

    # Each tuple selects a source field and its contribution to the mixture.
    kernels = [
        (sync * affinity((visual + color) / 2, 9) * np.exp(-gap / 15), 0, 0.4),
        (allowed * affinity((visual + layout) / 2, 10), 0, 0.3),
        (sync * affinity(visual, 7) * np.exp(-gap / 90), 1, 0.3),
    ]
    coarse = np.zeros((len(qmap), *TILES), "f")
    for i, j in np.ndindex(TILES):
        a, b = qpatch[:, i, j], dpatch[:, i, j]
        scale = b.std(0).clip(0.04) * np.sqrt(b.shape[1])
        a, b = a / scale, b / scale
        dist = (a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * (a @ b.T)
        sim = np.exp(-1.8 * dist.clip(0, 10))
        for w, channel, share in kernels:
            sums = (w.astype("f") * sim) @ bank[:, i, j]
            coarse[:, i, j] += share * (sums[:, channel] / (sums[:, 2] + 0.05))
    return (0.4 * np.stack([cv2.resize(m, GRID[::-1]) for m in coarse])).clip(
        -0.055, 0.055
    )
