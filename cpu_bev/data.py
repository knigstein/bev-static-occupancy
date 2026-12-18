"""Strictly local data access. No torch, network, training, or test labels."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path
import struct
import zipfile

import numpy as np

from .geometry import H, W

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("lss_v2", "lss_v2_fb", "lss_v2_depth_distill/E2")
WEIGHTS = (0.45, 0.25, 0.30)


def rows(split):
    with (ROOT / f"autonomy_yandex_dataset_{split}" / "info.csv").open() as f:
        return list(csv.DictReader(f))


def roles(train, val):
    def key(r):
        return r["rover"], r["ride_date"]

    fresh = sorted(
        set(map(key, val)) - set(map(key, train)),
        key=lambda k: hashlib.sha256(repr(k).encode()).digest(),
    )
    mapping = {
        k: ("select", "calibrate", "select", "audit")[i % 4]
        for i, k in enumerate(fresh)
    }
    result = [mapping.get(key(r), "overlap") for r in val]
    if Counter(result) != dict(overlap=265, select=344, calibrate=179, audit=212):
        raise ValueError("Unexpected validation split")
    return result


def adjacent(info, ids, seconds):
    groups = defaultdict(list)
    for i in ids:
        r = info[i]
        groups[r["rover"], r["ride_date"], r["ride_time"]].append(
            (int(r["message_ts"]), i)
        )
    pairs = []
    for group in groups.values():
        group.sort()
        for (t, i), (u, j) in zip(group, group[1:]):
            dt = (u - t) / 1e9
            if 0 < dt <= seconds:
                pairs.append((dt, i, j))
    return sorted(pairs)


def gt(row):
    a = np.load(ROOT / row["gt_occupancy_grid"], allow_pickle=False)
    if a.shape != (1, H, W) or not ((a == 0) | (a == 1) | (a == 255)).all():
        raise ValueError(row["gt_occupancy_grid"])
    return a[0].astype("u1")


def local_members(path, offset=0, limit=None):
    """Scan sequential ZIP_STORED entries, even if central directory is missing.

    Only used for read-only, partial previews of this specific export. No
    extraction or writes. Full evaluation always requires an intact archive.
    """
    if limit is None:
        limit = path.stat().st_size
    with path.open("rb") as f:
        f.seek(offset)
        while f.tell() + 30 <= limit:
            h = struct.unpack("<4s5H3I2H", f.read(30))
            if h[0] != b"PK\x03\x04" or h[2] & 9:
                break
            name = f.read(h[-2]).decode()
            extra = f.read(h[-1])
            size = h[7]
            if size == 0xFFFFFFFF:
                if extra[:4] != b"\x01\x00\x10\x00":
                    raise ValueError("Unsupported ZIP64 extra field")
                size = struct.unpack_from("<Q", extra, 12)[0]
            end = f.tell() + size
            yield name, f.tell(), end, h[3], end <= limit
            if end > limit:
                break
            f.seek(end)


def stored_arrays(path, entries):
    def view(name, shape, dtype):
        start, stop = entries[name + ".npy"]
        with path.open("rb") as f:
            f.seek(start)
            if np.lib.format.read_magic(f) != (1, 0):
                raise ValueError(name)
            actual, fortran, kind = np.lib.format.read_array_header_1_0(f)
            if (
                fortran
                or kind != np.dtype(dtype)
                or actual != shape
                or f.tell() + np.prod(shape) * kind.itemsize != stop
            ):
                raise ValueError(name)
            return np.memmap(path, dtype, "r", f.tell(), shape)

    return view


def proxy(folder, info, ids):
    """Previously calibrated 65/35 control. Only mmap selected rows."""

    def reader(name):
        path = folder / name
        with zipfile.ZipFile(path) as z:
            if any(i.compress_type != 0 for i in z.infolist()):
                raise ValueError("Expected uncompressed proxy files")
        return stored_arrays(
            path, {n: (a, b) for n, a, b, m, ok in local_members(path) if ok and m == 0}
        )

    v = reader("val_probabilities_v2.npz")
    f = reader("val_probabilities_v2_fb.npz")
    n = len(info)
    if not np.array_equal(v("frame", (n,), "<i8"), [int(r["header_ts"]) for r in info]):
        raise ValueError("v2 order")
    p = v("prob", (n, 1, H, W), "<f4")
    q = f("probs", (n, H, W), "<f2")
    labels = f("targets", (n, 1, H, W), "u1")
    ref = v("grid", (n, 1, H, W), "u1")
    result = {}
    for i in ids:
        if not np.array_equal(labels[i], ref[i]):
            raise ValueError("FB order")
        result[i] = 0.65 * check(p[i, 0]) + 0.35 * check(q[i]).astype("f4")
    return result


def preview_v2(path, info, ids):
    """Read just selected v2 rows through memmap. Not a full CRC check."""
    outer = list(local_members(path))
    key = MODELS[0] + "/val_probabilities.npz"
    begin, end = next((a, b) for n, a, b, m, ok in outer if n == key and ok and m == 0)
    entries = {
        n: (a, b) for n, a, b, m, ok in local_members(path, begin, end) if ok and m == 0
    }
    view = stored_arrays(path, entries)
    frames = view("frame", (len(info),), "<i8")
    if not np.array_equal(frames, [int(r["header_ts"]) for r in info]):
        raise ValueError("frame order")
    maps = view("prob", (len(info), 1, H, W), "<f4")
    return {i: check(maps[i, 0]) for i in ids}


def check(p):
    if (
        p.shape[-2:] != (H, W)
        or p.dtype.kind != "f"
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
    ):
        raise ValueError("Bad probability data")
    return p


def ensemble(path, info, split, ids):
    """Full three-model export (ZIP or directory). Verify available ordering keys."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["frame"], [int(r["header_ts"]) for r in info]):
                raise ValueError("Combined export frame order")
            maps = z["prob"]
            if maps.shape != (len(info), H, W) or not np.allclose(
                z["weights"], WEIGHTS
            ):
                raise ValueError("Expected 45/25/30 export")
            return dict(zip(ids, check(maps[ids].astype("f4")), strict=True))
    if not path.is_dir() and not zipfile.is_zipfile(path):
        raise ValueError(
            "Incomplete export. Use --proxy-dir for select or supply the full ensemble."
        )
    result = np.zeros((len(ids), H, W), "f4")
    for model, weight in zip(MODELS, WEIGHTS, strict=True):
        name = model + (
            "/val_probabilities.npz"
            if split == "val"
            else "/test_probabilities_tta.npz"
        )
        if path.is_dir():
            file = path / name
        else:
            with zipfile.ZipFile(path) as z:
                if name not in z.namelist():
                    raise ValueError("Incomplete export, missing " + name)
                file = io.BytesIO(z.read(name))
        with np.load(file, allow_pickle=False) as z:
            key = next(k for k in ("prob", "probs", "probabilities", "arr_0") if k in z)
            p = z[key]
            if p.shape not in ((len(info), 1, H, W), (len(info), H, W)):
                raise ValueError((name, p.shape))
            result += weight * check(p.reshape(-1, H, W)[ids].astype("f4"))
            if "frame" in z:
                if not np.array_equal(z["frame"], [int(r["header_ts"]) for r in info]):
                    raise ValueError(name + " frame order")
            elif split == "val":
                target = next(
                    (z[k] for k in ("grid", "targets", "gt", "labels") if k in z), None
                )
                if target is None:
                    raise ValueError(name + " requires frame IDs or GT for ordering")
                for i in ids:
                    if not np.array_equal(target[i].reshape(H, W), gt(info[i])):
                        raise ValueError(name + " GT order")
    return dict(zip(ids, result, strict=True))


if __name__ == "__main__":
    for name, start, end, method, complete in local_members(ROOT / "export_probs.zip"):
        print(name, "present" if complete else "truncated", start, end)
    for split in ["val", "test"]:
        info = rows(split)
        partition = (
            roles(rows("train"), info) if split == "val" else ["test"] * len(info)
        )
        for role in dict.fromkeys(partition):
            ids = [i for i, r in enumerate(partition) if r == role]
            print(
                role,
                len(ids),
                {
                    s: len({i for _, a, b in adjacent(info, ids, s) for i in (a, b)})
                    for s in (2, 5, 10)
                },
            )
