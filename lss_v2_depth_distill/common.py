import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lss_v2_bda"))
import bda as bda  # noqa: E402
import data as data  # noqa: E402
import evaluation as evaluation  # noqa: E402
import model  # noqa: E402,F401

ROOT = Path(os.getenv("UD_DATA", "/kaggle/temp/lss_data"))
OUT = Path(os.getenv("UD_OUT", "/kaggle/working/lss_v2_depth_distill"))
CACHE = Path(os.getenv("UD_CACHE", OUT / "cache"))


def digest(s):
    return hashlib.sha256(s).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(x, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(p)


def roles(train, val):
    seen = set(zip(train.rover, train.ride_date))
    keys = list(zip(val.rover, val.ride_date))
    fresh = sorted(set(keys) - seen, key=lambda k: digest(repr(k).encode()))
    mapping = {
        k: ("select", "calibrate", "select", "audit")[i % 4]
        for i, k in enumerate(fresh)
    }
    return np.array([mapping.get(k, "overlap") for k in keys])


def transform(k, src, dst, offset=(0, 0)):
    sy, sx = dst[0] / src[0], dst[1] / src[1]
    return (
        k.new_tensor(
            [
                [sx, 0, (sx - 1) / 2 + offset[0]],
                [0, sy, (sy - 1) / 2 + offset[1]],
                [0, 0, 1],
            ]
        )
        @ k
    )


def rays(k, h, w, src=(384, 768)):
    y, x = torch.meshgrid(
        torch.arange(h, device=k.device),
        torch.arange(w, device=k.device),
        indexing="ij",
    )
    return torch.linalg.solve(
        transform(k, src, (h, w)),
        torch.stack([x, y, torch.ones_like(x)]).float().flatten(1),
    )


def cloud(d, k, t):
    inv = torch.linalg.inv(t)
    return (inv[:, :3, :3] @ rays(k, *d.shape[-2:])) * d.flatten(1)[:, None] + inv[
        :, :3, 3:
    ]
