"""Recreate small local arrays used by the CPU corrector."""

import numpy as np
from .data import gt, rows, ROOT
from .places import MIDDLE
from .search import OUT


def metadata(info):
    out = []
    for r in info:
        t = np.linalg.inv(np.load(ROOT / r[MIDDLE + "/car_to_cam"]))
        k = np.load(ROOT / r[MIDDLE + "/intrinsic_params"])
        out.append([*t[:3, 3], t[1, 2], t[2, 2], k[0, 0], k[0, 2], k[1, 2]])
    return np.asarray(out)


def main():
    OUT.mkdir(exist_ok=True)
    for split in ["train", "val", "test"]:
        info = rows(split)
        np.save(OUT / f"{split}_meta.npy", metadata(info))
        if split == "train":
            np.save(OUT / "train_grids.npy", np.stack([gt(r) for r in info]))


if __name__ == "__main__":
    main()
