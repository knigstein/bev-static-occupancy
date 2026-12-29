"""Prepare drivable-mask distances in a local cache. No map coordinates enter the model."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

cv2.setNumThreads(1)

WORK = Path(os.environ["HIDDEN_WORK"])
META = WORK / "v1.0-trainval"


def files():
    locations = {
        r["token"]: r["location"] for r in json.loads((META / "log.json").read_text())
    }
    for raw in json.loads((META / "map.json").read_text()):
        cities = {locations[token] for token in raw["log_tokens"] if token in locations}
        assert len(cities) == 1
        yield cities.pop(), WORK / raw["filename"]


def process():
    # The largest of the four public nuScenes PNGs is 32286 x 36871.
    Image.MAX_IMAGE_PIXELS = 1_200_000_000
    for city, p in files():
        with Image.open(p) as im:
            assert im.mode == "L" and im.size[0] * im.size[1] <= 1_200_000_000
            # Downsample by 5. Keep a consistent bottom-left origin.
            w, h = im.size
            out = np.asarray(
                im.resize((w // 5, h // 5), resample=Image.Resampling.NEAREST)
            )
            binary = np.ascontiguousarray((out[::-1] > 0).astype("u1"))
        a = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        b = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
        signed = np.clip(np.rint((a - b) * 5), -120, 120).astype("i1")
        np.savez(
            WORK / (city + ".npz"),
            dist=signed,
            scale=[10 * (w // 5) / w, 10 * (h // 5) / h],
        )
        print(city, w, h, round(binary.mean(), 3), flush=True)
        del a, b, signed, binary


def load():
    out = {}
    for city, _ in files():
        with np.load(WORK / (city + ".npz")) as f:
            out[city] = (f["dist"], f["scale"])
    return out


if __name__ == "__main__":
    process()
