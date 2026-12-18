"""Audit probability inputs and replay the recorded CPU submission in memory."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile
import zlib

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .data import ROOT, gt, local_members, rows
from .local_run import build, validation
from .partial_e2 import recover
from .reconstruct import v2_test
from .search import OUT
from .submit import names

ARCHIVE = ROOT / "export_probs.zip"
MASK = ROOT / "submission_v2_fb_e2_45_25_30_0365"
ORIGINAL = ROOT / "submissions/submission_v2_fb_e2_45_25_30_0365_58.16.zip"
RECORD = ROOT / "submissions/submission_cpu_v2_mask_refined.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def member(path, name):
    _, start, end, method, complete = next(
        r for r in local_members(path) if r[0] == name
    )
    if method != 0 or not complete:
        raise ValueError(name)
    with path.open("rb") as f:
        f.seek(start - len(name) - 30)
        header = struct.unpack("<4s5H3I2H", f.read(30))
        f.seek(start)
        data = f.read(end - start)
    if zlib.crc32(data) != header[6]:
        raise ValueError(f"Outer CRC mismatch for {name}")
    return data


def verify_npz(source, key, info, split):
    with zipfile.ZipFile(source) as archive:
        invalid = archive.testzip()
        if invalid is not None:
            raise ValueError(invalid)
    if isinstance(source, io.BytesIO):
        source.seek(0)
    with np.load(source, allow_pickle=False) as data:
        p = data[key]
        n = len(info)
        if p.shape not in ((n, 188, 126), (n, 1, 188, 126)):
            raise ValueError(p.shape)
        if (
            p.dtype.kind != "f"
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError("Invalid probabilities")
        order = {}
        if "frame" in data:
            if not np.array_equal(
                data["frame"], [int(row["header_ts"]) for row in info]
            ):
                raise ValueError("Frame order")
            order["frame_ids"] = n
        if split == "val":
            label = next((k for k in ("grid", "targets") if k in data), None)
            if label is None:
                if "frame_ids" not in order:
                    raise ValueError("Validation export has neither row IDs nor GT")
                return dict(shape=p.shape, dtype=str(p.dtype), crc=True, order=order)
            labels = data[label].reshape(n, 188, 126)
            if any(
                not np.array_equal(a, gt(r)) for a, r in zip(labels, info, strict=True)
            ):
                raise ValueError("GT order")
            order.update(gt=n, unique_gt=len({sha(a) for a in labels}))
        return dict(shape=p.shape, dtype=str(p.dtype), crc=True, order=order)


def inventory():
    val, test = rows("val"), rows("test")
    report = {}
    for split, info, name in [
        ("val", val, "lss_v2/val_probabilities.npz"),
        ("test", test, "lss_v2/test_probabilities_tta.npz"),
    ]:
        data = member(ARCHIVE, name)
        report[f"v2/{split}"] = dict(
            source=f"{ARCHIVE}!/{name}",
            sha256=sha(data),
            **verify_npz(io.BytesIO(data), "prob", info, split),
        )
    v2_test(test)
    report["v2/test"]["order"]["binary_reference_with_rounding"] = len(test)
    folder = Path.home() / "Downloads"
    fb = folder / "val_probabilities_v2_fb.npz"
    report["FB/val"] = dict(
        source=str(fb),
        sha256=file_sha(fb),
        tta="field probs, not probs_tta",
        **verify_npz(fb, "probs", val, "val"),
    )
    unknown = folder / "val_probabilities.npz"
    candidates = {}
    if unknown.is_file():
        digest = file_sha(unknown)
        candidates[str(unknown)] = dict(
            sha256=digest,
            model="unidentified",
            **verify_npz(unknown, "prob", val, "val"),
        )
        for name, _, _, method, complete in local_members(ARCHIVE):
            if name.endswith("val_probabilities.npz") and method == 0 and complete:
                if sha(member(ARCHIVE, name)) == digest:
                    candidates[str(unknown)]["matching_archive_member"] = name
                    break
    report["other_local_npz"] = candidates
    part = recover(ARCHIVE)
    report["E2/test"] = dict(
        source=str(ARCHIVE),
        complete=False,
        crc=False,
        shape=part.shape,
        dtype=str(part.dtype),
        decoded_array_sha256=sha(part),
    )
    report["E2/val"] = report["FB/test"] = dict(complete=False, located=False)
    report["outer_archive_sha256"] = file_sha(ARCHIVE)
    report["info_sha256"] = {
        split: file_sha(ROOT / f"autonomy_yandex_dataset_{split}/info.csv")
        for split in ("val", "test")
    }
    (OUT / "baseline_inputs.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def compare_zip(predict, path):
    test = rows("test")
    with zipfile.ZipFile(path) as archive:
        if (
            archive.read("info.csv")
            != (ROOT / "autonomy_yandex_dataset_test/info.csv").read_bytes()
        ):
            raise ValueError("CSV mismatch")
        changed, added, removed = 0, 0, 0
        for i, name in enumerate(names(test)):
            a = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
            if (
                a.shape != (1, 188, 126)
                or a.dtype != np.int32
                or not np.isin(a, [0, 1]).all()
            ):
                raise ValueError(name)
            want = predict(i, name)
            added += int(np.count_nonzero(want & (a[0] == 0)))
            removed += int(np.count_nonzero(~want & (a[0] == 1)))
            changed += int(np.any(want != a[0]))
    return dict(
        frames=len(test),
        changed_frames=changed,
        added=added,
        removed=removed,
        changed_cells=added + removed,
        archive_sha256=file_sha(path),
    )


def replay():
    report = {
        "input_mask": compare_zip(
            lambda i, name: np.load(MASK / name, allow_pickle=False)[0].astype(bool),
            ORIGINAL,
        )
    }
    threshold = json.loads((OUT / "local_mask_full.json").read_text())["threshold"]
    q = build(MASK, None)
    report["replay"] = compare_zip(lambda i, name: q[i] >= threshold, RECORD)
    report["threshold"] = threshold
    (OUT / "baseline_replay.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def ensemble_replay(fb_path, e2_path):
    test = rows("test")
    blend = np.stack(list(v2_test(test).values())) * 0.45
    inputs = {}
    for name, path, weight in [("FB", fb_path, 0.25), ("E2", e2_path, 0.30)]:
        with np.load(path, allow_pickle=False) as data:
            key = next(
                k for k in ("prob", "probs", "probabilities", "p", "arr_0") if k in data
            )
        info = verify_npz(path, key, test, "test")
        with np.load(path, allow_pickle=False) as data:
            blend += weight * data[key].reshape(len(test), 188, 126).astype("f4")
        inputs[name] = dict(source=str(path), sha256=file_sha(path), **info)
    report = compare_zip(lambda i, name: blend[i] >= 0.365, ORIGINAL)
    distance = []
    with zipfile.ZipFile(ORIGINAL) as archive:
        for i, name in enumerate(names(test)):
            mask = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)[0]
            diff = (blend[i] >= 0.365) != mask
            if diff.any():
                distance.append(np.abs(blend[i][diff] - 0.365))
    report.update(inputs=inputs, threshold=0.365)
    if distance:
        gaps = np.concatenate(distance)
        report.update(
            max_distance=float(gaps.max()), cells_beyond_001=int((gaps > 0.001).sum())
        )
    (OUT / "baseline_ensemble_replay.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["inventory", "replay", "proxy", "direct", "ensemble"]
    )
    parser.add_argument("--fb-test", type=Path)
    parser.add_argument("--e2-test", type=Path)
    parser.add_argument("--e2-val", type=Path)
    parser.add_argument("--e2-key", default="prob")
    parser.add_argument("--disagreement", action="store_true")
    args = parser.parse_args()
    if args.stage == "ensemble" and (args.fb_test is None or args.e2_test is None):
        parser.error("ensemble requires --fb-test and --e2-test")
    if args.e2_val and args.stage != "direct":
        parser.error("--e2-val is only used by direct")
    if args.disagreement and not args.e2_val:
        parser.error("--disagreement requires --e2-val")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=3):
        if args.stage == "inventory":
            inventory()
        elif args.stage == "replay":
            replay()
        elif args.stage == "ensemble":
            ensemble_replay(args.fb_test, args.e2_test)
        else:
            compare_direct = args.stage == "direct"
            name = (
                "baseline_direct_full.json"
                if compare_direct
                else "baseline_proxy_rerun.json"
            )
            ensemble_val = None
            direct_correct = None
            if args.e2_val:
                from .baseline_ablation import load_blend, stack

                val = rows("val")
                arrays, _, ensemble_val, _ = load_blend(
                    val, list(range(len(val))), args.e2_val, args.e2_key
                )
                name = "baseline_direct_full_452530.json"
                if args.disagreement:
                    name = "baseline_disagreement_full_452530.json"

                    def direct_correct(fit, ids, full, truth, priors, info, meta):
                        return stack(fit, ids, full, truth, priors, info, meta, arrays)

            report = validation(
                "mask",
                True,
                compare_direct=compare_direct,
                ensemble_val=ensemble_val,
                direct_correct=direct_correct,
            )
            (OUT / name).write_text(json.dumps(report, indent=2))
