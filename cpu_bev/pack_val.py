"""Run standalone in Kaggle only when needed. Reads saved NPZs, no inference."""

from pathlib import Path
import csv
import io
import zipfile
import argparse
import numpy as np

WEIGHTS = (0.45, 0.25, 0.30)
MODELS = ("lss_v2", "lss_v2_fb", "lss_v2_depth_distill/E2")


def pack(root, out, n=1000, test=False):
    filename = "test_probabilities_tta.npz" if test else "val_probabilities.npz"
    result = np.zeros((n, 188, 126), "f4")
    frames = labels = None
    if test:
        with zipfile.ZipFile(root / "submission_v2_fb_e2_45_25_30_0365.zip") as z:
            info = list(
                csv.DictReader(io.StringIO(z.read("info.csv").decode("utf-8-sig")))
            )
        frames = np.asarray([int(r["header_ts"]) for r in info])
        if len(frames) != n:
            raise ValueError("reference count")
    for model, weight in zip(MODELS, WEIGHTS, strict=True):
        with np.load(root / model / filename, allow_pickle=False) as z:
            p = next(
                (
                    z[k]
                    for k in ("prob", "probs", "probabilities", "p", "arr_0")
                    if k in z
                ),
                None,
            )
            if p is None or p.shape not in ((n, 188, 126), (n, 1, 188, 126)):
                raise ValueError(
                    (model, z.files, "expected probabilities in CSV order")
                )
            if (
                p.dtype.kind != "f"
                or not np.isfinite(p).all()
                or p.min() < 0
                or p.max() > 1
            ):
                raise ValueError(model + " invalid probabilities")
            ref = next(
                (
                    z[k]
                    for k in ("grid", "gt", "targets", "labels", "target", "grids")
                    if k in z
                ),
                None,
            )
            if ref is not None:
                ref = ref.reshape(n, 188, 126)
            if model == MODELS[0] and not test:
                frames = z["frame"]
                labels = ref
            if "frame" in z:
                if frames.shape != (n,) or not np.array_equal(frames, z["frame"]):
                    raise ValueError(model + " frame order")
            elif not test and (ref is None or labels is None):
                raise ValueError(
                    model + " lacks frame or GT. Re-export with original row IDs."
                )
            if (
                ref is not None
                and labels is not None
                and not np.array_equal(labels, ref)
            ):
                raise ValueError(model + " GT order")
            result += weight * p.reshape(n, 188, 126).astype("f4")
    if test:
        with zipfile.ZipFile(root / "submission_v2_fb_e2_45_25_30_0365.zip") as z:
            for i, r in enumerate(info):
                name = (
                    "predicted_static_grids/" + Path(r["predicted_occupancy_grid"]).name
                )
                target = np.load(io.BytesIO(z.read(name)), allow_pickle=False)[0]
                wrong = (result[i] >= 0.365) != target
                if np.any(wrong & (np.abs(result[i] - 0.365) > 0.001)):
                    raise ValueError("Reference disagreement beyond rounding: " + name)
    # Keep float32 for exact validation and threshold selection.
    with out.open("xb") as f:
        np.savez_compressed(f, prob=result, frame=frames, weights=WEIGHTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    out = args.out or args.root / ("test_452530.npz" if args.test else "val_452530.npz")
    pack(args.root, out, 2000 if args.test else 1000, args.test)
    print(out, out.stat().st_size)
