"""Recover complete rows from a truncated E2 export for diagnostics only."""

import io
import json
import zlib
import numpy as np
from .data import local_members, ROOT, rows
from .search import OUT
from .reconstruct import v2_test, hard_test


def recover(path):
    key = "lss_v2_depth_distill/E2/test_probabilities_tta.npz"
    _, a, b, method, complete = next(x for x in local_members(path) if x[0] == key)
    if method != 0 or complete:
        raise ValueError("Expected truncated stored member")
    name, start, end, m, ok = next(local_members(path, a, min(b, path.stat().st_size)))
    if name != "prob.npy" or m != 8 or ok:
        raise ValueError("Unexpected inner archive")
    with path.open("rb") as f:
        f.seek(start)
        data = zlib.decompressobj(-15).decompress(f.read(end - start), 95000000)
    buf = io.BytesIO(data)
    if np.lib.format.read_magic(buf) != (1, 0):
        raise ValueError("NPY version")
    shape, order, dt = np.lib.format.read_array_header_1_0(buf)
    if shape != (2000, 1, 188, 126) or order or dt != np.dtype("<f2"):
        raise ValueError("NPY layout")
    n = (len(data) - buf.tell()) // (188 * 126 * 2)
    p = np.frombuffer(data, dt, n * 188 * 126, buf.tell()).reshape(n, 188, 126)
    if not n or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("invalid probabilities")
    return p


def main():
    a = recover(ROOT / "export_probs.zip")
    info = rows("test")
    v = v2_test(info)
    hard = hard_test(ROOT / "submission_v2_fb_e2_45_25_30_0365", info)

    def conflicts(offset):
        total = 0
        for i in range(len(a)):
            low = 0.45 * v[i] + 0.30 * a[(i + offset) % len(a)].astype("f4")
            total += int(
                np.count_nonzero(
                    (hard[i] & (low + 0.25 < 0.3645)) | (~hard[i] & (low > 0.3655))
                )
            )
        return total

    r = dict(
        rows=len(a),
        missing=len(info) - len(a),
        crc_verified=False,
        conflicts=conflicts(0),
        shifted=conflicts(1),
    )
    print(r)
    (OUT / "partial_e2.json").write_text(json.dumps(r, indent=2))
    if not r["conflicts"]:
        np.save(OUT / "partial_e2_unverified.npy", a)


if __name__ == "__main__":
    main()
