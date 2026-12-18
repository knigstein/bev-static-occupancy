"""Local image and visibility cues sampled at priority-camera projections."""

import cv2
import numpy as np
from .geometry import DX, DY
from .data import ROOT, gt
from .places import MIDDLE, SIDES
from .search import OUT


def sample(row, a, m, cam):
    x, y = np.where(m)
    X, Y = (x + 0.5) * DX, (y + 0.5) * DY - 50
    out = np.zeros((len(x), 13), "f4")
    for k, name in enumerate([MIDDLE, "/camera/inner/frontal/far", *SIDES]):
        sel = cam[:, 0] == k
        if not sel.any():
            continue
        T = np.load(ROOT / row[name + "/car_to_cam"])
        M = np.load(ROOT / row[name + "/intrinsic_params"]) @ T
        ox, oy = np.linalg.inv(T)[:2, 3]
        f = np.array([0.3, 0.55, 0.75, 0.9, 0.97], dtype="f4")[:, None]
        xx = ox + (X[sel] - ox) * f
        yy = oy + (Y[sel] - oy) * f
        z = cv2.remap(
            a,
            ((yy + 50) / DY - 0.5).astype("f4"),
            (xx / DX - 0.5).astype("f4"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out[sel, :5] = np.column_stack(
            [z.max(0), z.mean(0), z[-1], z[-2], (z > 0.5).mean(0)]
        )
        im = cv2.imread(str(ROOT / row[name]))
        if im is None:
            raise FileNotFoundError(row[name])
        h, w = im.shape[:2]
        pts = M[:, 0, None] * X[sel] + M[:, 1, None] * Y[sel] + M[:, 3, None]
        uv = (
            pts[:, None, :]
            + M[:, 2, None, None] * np.array([0.1, 0.65, 1.4])[None, :, None]
        )
        u, v = np.rint(uv[:2] / uv[2]).astype(int)
        u = u.clip(0, w - 1)
        v = v.clip(0, h - 1)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f4") / 255
        avg = cv2.blur(g, (5, 5))
        light = avg[v, u]
        scale = max(g.std(), 0.04)
        contrast = (
            np.sqrt(np.maximum(cv2.blur(g * g, (5, 5))[v, u] - light**2, 0)) / scale
        )
        gx = cv2.blur(abs(cv2.Sobel(g, 5, 1, 0)), (5, 5))[v, u]
        gy = cv2.blur(abs(cv2.Sobel(g, 5, 0, 1)), (5, 5))[v, u]
        b, green, r = im[v, u].astype("f4").transpose(2, 0, 1)
        out[sel, 5:] = np.column_stack(
            [
                (light.mean(0) - g.mean()) / scale,
                (light[0] - light[2]) / scale,
                contrast.mean(0),
                contrast.max(0),
                (gx / (gx + gy + 0.01)).mean(0),
                ((2 * green - r - b) / (2 * green + r + b + 16)).mean(0),
                gx.mean(0) / scale,
                gy.mean(0) / scale,
            ]
        )
    return out


def prepare():
    from .priority import inputs, camera

    _, v, fit, ids, d, raw, *_ = inputs()
    folder = OUT / "views"
    folder.mkdir(exist_ok=True)
    for j, i in enumerate(fit + ids):
        a = raw[i] if i in fit else d[i]
        m = gt(v[i]) != 255 if i in fit else (a >= 0.1) & (a <= 0.7)
        data = sample(v[i], a, m, camera(v[i], m, True))
        np.savez(folder / f"{i}.npz", mask=m, data=data)
        if j % 100 == 0:
            print(j, flush=True)


def cached(i, m, mode):
    with np.load(OUT / "views" / f"{i}.npz") as z:
        valid = z["mask"]
        if np.any(m & ~valid):
            raise ValueError("uncached cell")
        a = z["data"][m[valid]]
    if "photo" not in mode:
        return a[:, :5]
    return a if "origin" in mode else a[:, 5:]


if __name__ == "__main__":
    cv2.setNumThreads(1)
    prepare()
