"""Audit the final archive against the test manifest and the supplied binary maps."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .data import rows, ROOT


def check_zip(path, folder):
    info = rows("test")
    expected = (ROOT / "autonomy_yandex_dataset_test/info.csv").read_bytes()
    if expected != (folder / "info.csv").read_bytes():
        raise ValueError("Reference info.csv changed")
    members = [
        "predicted_static_grids/" + Path(r["predicted_occupancy_grid"]).name
        for r in info
    ]
    if len(set(members)) != 2000 or len(members) != 2000:
        raise ValueError("Test count")
    added = removed = before = after = 0
    per_frame = []
    with zipfile.ZipFile(path) as z:
        if (
            sorted(z.namelist()) != sorted(["info.csv", *members])
            or z.read("info.csv") != expected
        ):
            raise ValueError("Archive contents or CSV differ")
        damaged = z.testzip()
        if damaged:
            raise ValueError("Damaged " + damaged)
        for name in members:
            old = np.load(folder / name, allow_pickle=False)
            new = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
            for x in (old, new):
                if (
                    x.shape != (1, 188, 126)
                    or x.dtype != np.int32
                    or x.min() < 0
                    or x.max() > 1
                ):
                    raise ValueError(name)
            added += int(np.count_nonzero(new > old))
            removed += int(np.count_nonzero(new < old))
            before += int(old.sum())
            after += int(new.sum())
            per_frame.append(int(np.count_nonzero(old != new)))
    total = 2000 * 188 * 126
    if (
        before + added - removed != after
        or added + removed != sum(per_frame)
        or added + removed == 0
    ):
        raise ValueError("Unexpected map difference counts")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        file=path.name,
        sha256=digest,
        bytes=path.stat().st_size,
        grids=len(members),
        zip_crc_ok=True,
        original_csv_identical=True,
        shape=[1, 188, 126],
        dtype="int32",
        labels=[0, 1],
        changed_frames=int(np.count_nonzero(per_frame)),
        added=added,
        removed=removed,
        changed_cells=added + removed,
        changed_fraction=(added + removed) / total,
        changed_cells_percentiles_0_50_95_100=np.percentile(
            per_frame, [0, 50, 95, 100]
        ).tolist(),
        original_fraction_occupied=before / total,
        final_fraction_occupied=after / total,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--folder", type=Path, default=ROOT / "submission_v2_fb_e2_45_25_30_0365"
    )
    args = parser.parse_args()
    print(json.dumps(check_zip(args.archive, args.folder), indent=2))
