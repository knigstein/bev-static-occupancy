"""Ground/vertical-column image statistics for the lightweight error model."""

import cv2
import numpy as np
from .data import ROOT
from .geometry import DX, DY
from .places import MIDDLE, SIDES


def projected_features(row, mask):
    r, c = np.where(mask)
    X = (r + 0.5) * DX
    Y = (c + 0.5) * DY - 50
    best = np.zeros(len(X))
    result = np.zeros((len(X), 13), "f4")
    for cam in (MIDDLE, "/camera/inner/frontal/far", *SIDES):
        K = np.load(ROOT / row[cam + "/intrinsic_params"])[:3, :3]
        T = np.load(ROOT / row[cam + "/car_to_cam"])
        # Project the base and two points of a vertical column in the same camera.
        M = K @ T[:3]
        pts = M[:, 0, None] * X + M[:, 1, None] * Y + M[:, 3, None]
        uvw = (
            pts[:, None, :]
            + M[:, 2, None, None] * np.array([0.0, 0.65, 1.75])[None, :, None]
        )
        u, v = uvw[:2] / np.maximum(uvw[2], 0.01)
        score = K[0, 0] / np.maximum(pts[2], 0.01)
        consider = (score > best) & (pts[2] > 1)
        if not consider.any():
            continue
        im = cv2.imread(str(ROOT / row[cam]))
        if im is None:
            raise FileNotFoundError(row[cam])
        h, w = im.shape[:2]
        good = (
            consider
            & (u.min(0) > 6)
            & (u.max(0) < w - 6)
            & (v.min(0) > 6)
            & (v.max(0) < h - 6)
        )
        if not good.any():
            continue
        best[good] = score[good]
        x = np.rint(u[:, good]).astype("i4")
        y = np.rint(v[:, good]).astype("i4")
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f4") / 255
        light = cv2.blur(gray, (7, 7))
        mean = light[y, x]
        var = np.maximum(cv2.blur(gray**2, (7, 7))[y, x] - mean**2, 0)
        gx = cv2.blur(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)), (7, 7))[y, x]
        gy = cv2.blur(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)), (7, 7))[y, x]
        b, g, r = im[y, x].astype("f4").transpose(2, 0, 1)
        green = (2 * g - b - r) / (2 * g + b + r + 16.0)
        scale = max(gray.std(), 0.04)
        result[good] = np.stack(
            [
                *((mean - gray.mean()) / scale),
                *(np.sqrt(var) / scale),
                *(gx / (gx + gy + 0.01)),
                *green,
                np.abs(mean[0] - mean[2]) / scale,
            ],
            1,
        )
    return result
