"""Build a local submission only for a validated three-model CPU refinement."""

import argparse
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .align import propose, pick
from .correct import boost, scene
from .data import ensemble, rows, roles, gt, ROOT
from .refine import registered, temporal, compose
from .search import OUT


def verify_report(report):
    if report["control"] != "45/25/30" or not report.get("overlap_oof"):
        raise ValueError("A proxy result cannot qualify the three-model submission")
    if report["all_val"]["delta"] < 0.003 or not report["clears_minimum"]:
        raise ValueError("Below the all_val gain floor")
    if report["audit"]["delta"] <= 0 or report["all_val"]["beyond_calibration"] <= 0:
        raise ValueError("No gain on audit or versus the recalibrated baseline")
    if not 0.315 <= report["threshold"] <= 0.415:
        raise ValueError("Unexpected threshold")


def names(test):
    return [
        "predicted_static_grids/" + Path(r["predicted_occupancy_grid"]).name
        for r in test
    ]


def verify_source(p, info, path):
    # Test NPZ files may lack frame IDs. Verify against the known 45/25/30 binary result.
    with zipfile.ZipFile(path) as z:
        if (
            z.read("info.csv")
            != (ROOT / "autonomy_yandex_dataset_test/info.csv").read_bytes()
        ):
            raise ValueError("Reference CSV mismatch")
        mismatches = 0
        for i, name in enumerate(names(info)):
            mask = np.load(io.BytesIO(z.read(name)), allow_pickle=False)[0]
            diff = (p[i] >= 0.365) != mask
            if np.any(diff & (np.abs(p[i] - 0.365) > 0.001)):
                raise ValueError("Baseline differs beyond float16 rounding for " + name)
            mismatches += int(diff.sum())
    return mismatches


def write_checked(dest, csv_bytes, info, q, threshold):
    paths = names(info)
    if len(paths) != len(set(paths)) or len(q) != len(info):
        raise ValueError("Invalid manifest")
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as z:
        z.writestr("info.csv", csv_bytes)
        for i, name in enumerate(paths):
            if q[i].shape != (188, 126) or not np.isfinite(q[i]).all():
                raise ValueError(name)
            buffer = io.BytesIO()
            np.save(buffer, (q[i][None] >= threshold).astype("i4"), allow_pickle=False)
            z.writestr(name, buffer.getvalue())
    with zipfile.ZipFile(tmp) as z:
        if z.read("info.csv") != csv_bytes or z.namelist() != ["info.csv", *paths]:
            raise ValueError("Invalid CSV or manifest")
        for i, name in enumerate(paths):
            a = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
            if (
                a.shape != (1, 188, 126)
                or a.dtype != np.int32
                or not np.array_equal(a[0], q[i] >= threshold)
            ):
                raise ValueError(name)
    tmp.rename(dest)


def run(args):
    report = json.loads(args.report.read_text())
    verify_report(report)
    tr, v, t = rows("train"), rows("val"), rows("test")
    if len(t) != 2000:
        raise ValueError("Test row count")
    fit = [i for i, r in enumerate(roles(tr, v)) if r == "overlap"]
    ids = list(range(len(t)))
    val_p = ensemble(args.archive, v, "val", fit)
    test_p = ensemble(args.test_archive or args.archive, t, "test", ids)
    print(
        "Baseline differences from rounding:",
        verify_source(
            test_p, t, ROOT / "export_code/submission_v2_fb_e2_45_25_30_0365.zip"
        ),
    )
    generate(tr, v, t, fit, val_p, test_p, report, args.out)


def generate(
    tr,
    v,
    t,
    fit,
    val_p,
    test_p,
    report,
    out,
    wait_seconds=0,
    *,
    fit_correct=None,
    geometry_p=None,
):
    import time

    ids = list(range(len(t)))
    # Use disjoint row IDs for the overlap training set and the test predictions.
    info = v + t
    offset = len(v)
    test_ids = [offset + i for i in ids]
    p = {**val_p, **{offset + i: q for i, q in test_p.items()}}
    z = np.load(OUT / "visual_remaining.npz")
    zt = np.load(OUT / "visual_test.npz")
    by_id = dict(zip(z["ids"], z["q"]))
    if not np.array_equal(zt["ids"], ids):
        raise ValueError("Test feature order")
    queries = np.concatenate([np.stack([by_id[i] for i in fit]), zt["q"]])
    priors = dict(zip(fit + test_ids, scene(queries), strict=True))
    meta = np.concatenate([np.load(OUT / (s + "_meta.npy")) for s in ("val", "test")])
    truth = {i: gt(v[i]) for i in fit}
    if fit_correct is None:
        alt = boost(fit, test_ids, p, truth, priors, info, meta, report["kind"])
    else:
        alt = fit_correct(fit, test_ids, p, truth, priors, info, meta)
    h = {i: alt[offset + i] for i in ids}
    geometry = test_p if geometry_p is None else geometry_p
    adjacent = temporal(test_p, registered(geometry, t, ids), report["mode"])
    print("Corrector and temporal fusion finished", flush=True)
    until = time.monotonic() + wait_seconds
    while not (OUT / "candidates_test.json").exists() and time.monotonic() < until:
        time.sleep(2)
    cache = {
        int(k): x
        for k, x in json.loads((OUT / "candidates_test.json").read_text()).items()
    }
    if sorted(cache) != ids:
        raise ValueError("Test candidates missing")
    places = pick(propose(tr, t, geometry, cache))
    print("Place references:", len(places), flush=True)
    q = compose(test_p, h, adjacent, tr, places)
    if out is None:
        return q
    write_checked(
        out,
        (ROOT / "autonomy_yandex_dataset_test/info.csv").read_bytes(),
        t,
        q,
        report["threshold"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-archive", type=Path)
    for k in ["out", "archive", "report"]:
        parser.add_argument("--" + k, type=Path, required=True)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        run(parser.parse_args())
