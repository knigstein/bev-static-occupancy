"""Estimate confidence from a hard ensemble decision and continuous v2 scores.

This approximates the two-model validation proxy, not the missing E2 scores.
"""

import io
import zipfile
import zlib
import struct
from pathlib import Path
import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .data import ROOT, check, local_members


def v2_test(info):
    path = ROOT / "export_probs.zip"
    name, a, b, m, ok = next(
        r for r in local_members(path) if r[0] == "lss_v2/test_probabilities_tta.npz"
    )
    if m or not ok:
        raise ValueError("Missing v2 test")
    with path.open("rb") as f:
        f.seek(a - 30 - len(name))
        header = struct.unpack("<4s5H3I2H", f.read(30))
        f.seek(a)
        data = f.read(b - a)
        if zlib.crc32(data) != header[6]:
            raise ValueError("v2 CRC")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        arr = check(archive["prob"].astype("f4"))
    if arr.shape != (len(info), 1, 188, 126):
        raise ValueError(arr.shape)
    with zipfile.ZipFile(ROOT / "submissions/submission_lss_v2_57.20.zip") as z:
        for i, r in enumerate(info):
            ref = np.load(
                io.BytesIO(
                    z.read(
                        "predicted_static_grids/"
                        + Path(r["predicted_occupancy_grid"]).name
                    )
                )
            )
            diff = ref != (arr[i] >= 0.325)
            if np.any(diff & (np.abs(arr[i] - 0.325) > 0.0002)):
                raise ValueError(("v2 order", i))
    return dict(enumerate(arr[:, 0]))


def hard_test(folder, info):
    expected = (ROOT / "autonomy_yandex_dataset_test/info.csv").read_bytes()
    if (folder / "info.csv").read_bytes() != expected:
        raise ValueError("test CSV")
    result = {}
    for i, r in enumerate(info):
        a = np.load(
            folder
            / "predicted_static_grids"
            / Path(r["predicted_occupancy_grid"]).name,
            allow_pickle=False,
        )
        if (
            a.shape != (1, 188, 126)
            or a.dtype != np.int32
            or not ((a == 0) | (a == 1)).all()
        ):
            raise ValueError(i)
        result[i] = a[0].astype(bool)
    return result


def confidence_features(p, b, sel):
    m = b.astype("f4")
    x, y = np.where(sel)
    features = [p, m]
    for s in (1.0, 3.0, 9.0):
        mean = cv2.GaussianBlur(p, (0, 0), s)
        avg = cv2.GaussianBlur(m, (0, 0), s)
        diff = cv2.GaussianBlur(m - (p >= 0.365).astype("f4"), (0, 0), s)
        features.extend([mean, avg, diff])
    grad = np.hypot(*np.gradient(p))
    features.append(grad)
    return np.column_stack([f[sel] for f in features] + [x, abs(y - 62.5)]).astype("f4")


def decoder(fit, v2, raw):
    rng = np.random.default_rng(45)
    X = []
    Y = []
    for i in fit:
        select = rng.random(raw[i].shape) < 0.022
        X.append(confidence_features(v2[i], raw[i] >= 0.365, select))
        Y.append(raw[i][select] - v2[i][select])
    reg = HistGradientBoostingRegressor(
        max_iter=50,
        max_leaf_nodes=14,
        min_samples_leaf=120,
        learning_rate=0.15,
        early_stopping=False,
        random_state=45,
    )
    reg.fit(np.concatenate(X), np.concatenate(Y))
    return reg


def estimate(reg, v2, b):
    # Most confident pixels can retain v2. Restore uncertainty near contours.
    p = v2.copy()
    sel = ((p > 0.08) & (p < 0.77)) | (b != (p >= 0.365))
    if np.any(sel):
        p[sel] += reg.predict(confidence_features(v2, b, sel))
    q = (
        np.where(b, np.maximum(p, 0.365), np.minimum(p, 0.36499))
        .clip(0, 1)
        .astype("f4")
    )
    if not np.array_equal(q >= 0.365, b):
        raise ValueError("mask not preserved")
    return q


def decode(fit, ids, v2, raw, hard):
    reg = decoder(fit, v2, raw)
    return {i: estimate(reg, v2[i], hard[i]) for i in ids}


def check_folder(folder):
    from .data import rows
    from .search import OUT
    import json

    info = rows("test")
    p = v2_test(info)
    b = hard_test(folder, info)
    n = sum(int(np.count_nonzero((p[i] >= 0.325) != b[i])) for i in b)
    print("Verified", len(p), "test rows. Differences v2 vs hard", n)
    (OUT / "inputs_checked.json").write_text(
        json.dumps(
            dict(
                rows=len(p),
                binary_vs_v2_differences=n,
                v2_crc=True,
                v2_order=True,
                info_csv=True,
            )
        )
    )


if __name__ == "__main__":
    check_folder(ROOT / "submission_v2_fb_e2_45_25_30_0365")
