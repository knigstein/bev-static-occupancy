"""Build the test image correspondences with an in-memory SIFT cache."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from .search import OUT
from .data import rows
from .places import (
    MIDDLE,
    SIDES,
    matches,
    descriptors,
    raw_sift,
    root_sift,
    match_arrays,
    hashes,
    shortlist,
)


def main():
    cv2.setNumThreads(1)
    tic = time.monotonic()
    train, info = rows("train"), rows("test")
    path = OUT / "candidates_test.json"
    if path.exists():
        raise FileExistsError(path)
    with np.load(OUT / "visual_test.npz") as z:
        assert np.array_equal(z["ids"], np.arange(len(info)))
        scores = z["sims"].mean(0)

    def prepare(j):
        return np.unique(hashes(train[j])) * len(train) + j, raw_sift(train[j][MIDDLE])

    with ThreadPoolExecutor(max_workers=6) as pool:
        idx = []
        raw = []
        for j, (codes, features) in enumerate(pool.map(prepare, range(len(train)))):
            idx.append(codes)
            raw.append(features)
            if (j + 1) % 400 == 0:
                print("reference", j + 1, round(time.monotonic() - tic, 1), flush=True)
        keys = np.concatenate(idx)
        del idx
        keys.sort()

        def process(i):
            row = info[i]
            left = descriptors(row[MIDDLE])
            orb = shortlist(keys, len(train), row)
            other = [int(j) for j in np.argsort(-scores[i])[:10] if j not in orb]
            found = []
            for j in orb + other:
                mid = match_arrays(left, root_sift(raw[j]), screen=True)
                if len(mid[0]) < 14:
                    continue
                xy = [mid] + [matches(row, train[j], c) for c in SIDES]
                found.append(
                    dict(
                        j=j, n=len(mid[0]), xy=[[x.tolist(), y.tolist()] for x, y in xy]
                    )
                )
            return i, found

        result = {}
        for i, items in pool.map(process, range(len(info))):
            result[i] = items
            if (i + 1) % 50 == 0:
                print(
                    "query",
                    i + 1,
                    "pairs",
                    sum(map(len, result.values())),
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(result))
    tmp.rename(path)


if __name__ == "__main__":
    main()
