"""Rigid map registration. Pose maps source (later frame or train) to target."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

H, W = 188, 126
DX, DY = 150 / H, 100 / W
# Map pixel (column, row) to (x forward, y left), including cell centers.
METRIC = np.array([[0, DX, DX / 2], [DY, 0, DY / 2 - 50], [0, 0, 1.0]])
PIXEL = np.linalg.inv(METRIC)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float  # degrees
    score: float = 0.0
    margin: float = 0.0

    def matrix(self):
        a = math.radians(self.yaw)
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, self.x], [s, c, self.y], [0.0, 0.0, 1.0]])

    def inverse(self):
        x, y = np.linalg.inv(self.matrix())[:2, 2]
        return Pose(float(x), float(y), -self.yaw, self.score, self.margin)


def warp(a, pose):
    return cv2.warpAffine(a, (PIXEL @ pose.matrix() @ METRIC)[:2], (W, H))


def feature(p, valid):
    # Normalized convolutions do not invent free-space edges at the 255 mask.
    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

    def smooth(sigma):
        return blur(p * valid, sigma) / np.maximum(blur(valid, sigma), 1e-5)

    return ((smooth(1.35) - 0.8 * smooth(7) - 0.1) * valid).astype("f4")


def register(target, source, *, dt=None, rerank=None):
    """Masked cosine correlation in a rigid pose window, independent of target GT.

    dt in seconds enforces forward motion. With dt=None, source is a train
    grid with ignored cells and the search allows translations of either sign.
    """
    temporal = dt is not None
    valid = (source != 255).astype("f4")
    # Use the best observed strip near the reference trajectory for matching.
    if temporal:
        valid[:, :34] = valid[:, -34:] = 0
        valid[112:] = 0
    if valid.sum() < 800:
        return None
    a = feature(target, np.ones_like(valid))
    b = feature(source, valid)
    if np.sum(b * b) < 2:
        return None
    ypad = 22
    back = 1 if temporal else 42
    ahead = min(92, math.ceil((dt * 35 + 1) / DX)) if temporal else 42
    pad = ((back, ahead), (ypad, ypad))
    # Rotate target about the car into the source axes. A match at offset
    # (u,v) hence means source origin = R(yaw) @ (u*DX,v*DY) in target.
    ux = np.arange(-back, ahead + 1)[:, None] * DX
    vy = np.arange(-ypad, ypad + 1)[None, :] * DY
    surfaces = {}

    def evaluate(angle):
        t = math.radians(angle)
        c, s = math.cos(t), math.sin(t)
        x, y = c * ux - s * vy, s * ux + c * vy
        # Pad before rotation so that no valid near-field cells are cropped.
        trans = np.array([[1, 0, ypad], [0, 1, back], [0, 0, 1.0]])
        m = trans @ PIXEL @ Pose(0, 0, -angle).matrix() @ METRIC
        size = (W + sum(pad[1]), H + sum(pad[0]))
        ar = cv2.warpAffine(a, m[:2], size)
        mask = cv2.warpAffine(np.ones_like(a), m[:2], size)

        def corr(im, template):
            return cv2.matchTemplate(im, template, cv2.TM_CCORR)

        energy = corr(ar * ar, valid) * corr(mask, b * b)
        support = corr(mask, valid) / valid.sum()
        scores = corr(ar, b) / np.sqrt(np.maximum(energy, 1e-5))
        scores -= 0.16 * (1 - support)
        scores[support < 0.62] = -2
        if temporal:
            # A circular arc ends at y = x*tan(yaw/2). Allow lane changes.
            err = np.abs(y - x * math.tan(t / 2))
            scores -= 0.025 * err / (1 + 0.035 * np.maximum(x, 0))
            scores[(x < -0.85) | (err > 2.2 + 0.11 * x)] = -2
        surfaces[angle] = (scores, x, y)

    def peak():
        ang = max(surfaces, key=lambda k: surfaces[k][0].max())
        z, x, y = surfaces[ang]
        idx = np.unravel_index(z.argmax(), z.shape)
        return Pose(float(x[idx]), float(y[idx]), float(ang), float(z[idx]))

    for angle in range(-12, 13, 2):
        evaluate(angle)
    best = peak()
    for offset in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
        evaluate(best.yaw + offset)
    best = peak()
    if rerank is not None:
        return rerank(surfaces)
    # Distinct rival peaks far from the winner at the car or at 60 m.
    rival = -2.0
    for angle, (z, x, y) in surfaces.items():
        lateral = (y - best.y) + 60 * math.radians(angle - best.yaw)
        other = (abs(x - best.x) > 6) | (abs(y - best.y) > 2) | (abs(lateral) > 2)
        rival = max(rival, float(z[other].max(initial=-2)))
    return Pose(best.x, best.y, best.yaw, best.score, best.score - rival)


def acceptable(pose, temporal):
    if pose is None or abs(pose.yaw) >= 13:
        return False
    if temporal:
        return pose.score >= 0.53 and pose.margin >= 0.035
    return pose.score >= 0.40 and pose.margin >= 0.035


def fuse(target, neighbors):
    """Each (source, pose, is_temporal) is raw, never previously fused."""
    total = np.zeros_like(target, dtype="f4")
    mass = np.zeros_like(total)
    x = (np.arange(H, dtype="f4")[:, None] + 0.5) * DX
    y = (np.arange(W, dtype="f4")[None, :] + 0.5) * DY - 50
    for src, pose, temporal in neighbors:
        if not acceptable(pose, temporal):
            continue
        valid = (src != 255).astype("f4")
        support = warp(valid, pose)
        q = warp(src * valid, pose) / np.maximum(support, 1e-5)
        reliability = np.clip((pose.margin + 0.02) / 0.14, 0.35, 1.0)
        if temporal:
            # Prefer the closer view. Reduce impact of the unobserved sides.
            proximity = np.exp((x - warp(x * valid, pose)) / 60).clip(0.25, 2.5)
            central = warp(valid * np.clip((36 - abs(y)) / 16, 0, 1), pose)
            weight = 0.85 * proximity * central * reliability
        else:
            weight = 1.5 * support * reliability
        weight *= support > 0.99
        # Strong contradictions suggest motion, occlusion or a pose error.
        weight *= np.clip((1.0 - abs(q - target)) * 2, 0.1, 1.0)
        total += weight * (q - target)
        mass += weight
    return target + total / (1 + mass)
