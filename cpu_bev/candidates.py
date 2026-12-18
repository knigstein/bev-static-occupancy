"""Build image matches without touching validation labels or ensemble probabilities."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import cv2
import numpy as np
from .data import roles, rows
from .search import discover, OUT


def candidates(split):
    train = rows("train")
    v = rows("test" if split == "test" else "val")
    ids = (
        list(range(len(v)))
        if split == "test"
        else [
            i
            for i, r in enumerate(roles(train, v))
            if (r == "select") == (split == "select")
        ]
    )
    with np.load(OUT / f"visual_{split}.npz") as z:
        assert np.array_equal(z["ids"], ids)
        scores = z["sims"].mean(0)
    path = OUT / f"candidates_{split}.json"
    if path.exists():
        raise FileExistsError(path)
    with ThreadPoolExecutor(max_workers=5) as pool:
        first = discover(train, v, ids, pool)
        by_image = {
            i: [
                int(j)
                for j in np.argsort(-sim)[:10]
                if j not in {k["j"] for k in first[i]}
            ]
            for i, sim in zip(ids, scores)
        }
        second = discover(train, v, ids, pool, by_image)
    for i in ids:
        first[i].extend(second[i])
    path.write_text(json.dumps(first))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["select", "remaining", "test"])
    candidates(parser.parse_args().split)
