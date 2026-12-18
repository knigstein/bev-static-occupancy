import json
import os
import time
import zipfile
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from common import bda, cloud, data, digest, read, write
from targets import consistency, prior
from teacher import SIZE, native


def manifest(path, meta):
    from common import HERE

    code = digest(
        b"".join(
            (HERE / f).read_bytes()
            for f in ("teacher.py", "cache.py", "targets.py", "common.py")
        )
    )
    m = dict(
        teacher=meta,
        cameras=list(data.CAMERAS),
        preprocessing=digest((json.dumps(meta, sort_keys=True) + code).encode()),
    )
    p = path / "manifest.json"
    if p.exists() and read(p) != m:
        raise ValueError("incompatible cache")
    if not p.exists():
        write(p, m)
    return m


class Cache:
    def __init__(self, path):
        self.path = path
        self.m = read(path / "manifest.json")
        if self.m["teacher"]["format"] != 3 or self.m["cameras"] != list(data.CAMERAS):
            raise ValueError("version or cameras")

    def key(self, ds, i, sample):
        row = ds.info.iloc[i]
        ids = [str(row[c]) for c in data.CAMERAS]
        key = digest(json.dumps(ids).encode())
        cal = digest(sample["k"].numpy().tobytes() + sample["t"].numpy().tobytes())
        return self.path / key[:2] / (key + ".npz"), json.dumps(
            dict(sample_id=key, ids=ids, calibration=cal, manifest=self.m),
            sort_keys=True,
        )

    def get(self, key):
        p, info = key
        with np.load(p, allow_pickle=False) as f:
            if f["meta"].item() != info:
                raise ValueError("stale entry")
            d, c, x, m = (f[k] for k in ("depth", "conf", "cross", "valid"))
            if (
                d.shape != (4, *SIZE)
                or d.shape != c.shape
                or d.shape != x.shape
                or d.dtype != np.float16
                or c.dtype != np.uint8
                or x.dtype != np.uint8
                or not np.isfinite(d).all()
                or ((d != 0) & ((d < 1) | (d > 155))).any()
                or not np.array_equal(np.packbits(d > 0), m)
            ):
                raise ValueError("invalid cache")
            return dict(
                depth=torch.from_numpy(d).float(),
                conf=torch.from_numpy(c).float() / 255,
                cross=torch.from_numpy(x).float().sub(1).div(254),
            )

    def ok(self, key):
        try:
            self.get(key)
            return True
        except (
            zlib.error,
            OSError,
            ValueError,
            KeyError,
            EOFError,
            zipfile.BadZipFile,
        ):
            return False

    def put(self, key, d, c, x):
        p, meta = key
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        z = d.detach().cpu().numpy().astype("f2")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                meta=meta,
                depth=z,
                valid=np.packbits(z > 0),
                conf=(255 * c.clamp(0, 1)).round().byte().cpu().numpy(),
                cross=(1 + 254 * x).clamp(0, 255).round().byte().cpu().numpy(),
            )
        tmp.replace(p)


def reflect(batch):
    out = data.mirror(batch)
    for key in ("depth", "conf", "cross"):
        if key in batch:
            out[key] = batch[key][:, [0, 1, 3, 2]].flip(-1)
    return out


class Cached(torch.utils.data.Dataset):
    def __init__(self, ds, cache=None, augment=True, yaw=False):
        self.ds, self.cache, self.augment, self.yaw = ds, cache, augment, yaw
        self.epoch = 0

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        a = self.ds[i]
        if self.cache:
            a.update(self.cache.get(self.cache.key(self.ds, i, a)))
        g = torch.Generator().manual_seed(42 + self.epoch * len(self) + i)
        a = {k: v[None] for k, v in a.items()}
        if self.augment and torch.rand((), generator=g) < 0.5:
            a = reflect(a)
        if self.yaw:
            a = bda.apply_bda(a, generator=g)
        return {k: v[0] for k, v in a.items()}


@torch.inference_mode()
def generate(ds, i, cache, teacher, pilot=False):
    a = ds[i]
    key = cache.key(ds, i, a)
    if not pilot and cache.ok(key):
        return
    images, K = native(ds, i)
    start = time.perf_counter()
    d = teacher.predict(images, K).depth_meters
    if d.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    k, t = a["k"].to(d), a["t"].to(d)
    x = consistency(d, k, t)

    def stability(other):
        return torch.where(
            (other > 0) & (d > 0),
            torch.exp(-((other + 0.01).log() - (d + 0.01).log()).abs() / 0.15),
            0.0,
        )

    if pilot or teacher.meta.get("flip"):
        reflected = K.clone()
        for j, im in enumerate(images):
            reflected[j, 0, 2] = im.shape[-1] - 1 - K[j, 0, 2]
        flip = stability(
            teacher.predict(
                [im.flip(-1) for im in images], reflected
            ).depth_meters.flip(-1)
        )
    log = d.clamp_min(1).log()
    edge = F.max_pool2d(log, 3, 1, 1) - log
    c = (d > 0) * (0.6 + 0.4 * torch.exp(-edge * 3))
    if teacher.meta.get("flip"):
        c *= 0.25 + 0.75 * flip
    cache.put(key, d, c, x)
    if pilot:
        alt = stability(teacher.predict(images, K, (504, 896)).depth_meters)
        pts = cloud(d, k, t)
        road = (
            (pts[:, 0] > 5)
            & (pts[:, 0] < 30)
            & (pts[:, 1].abs() < 1.6)
            & (d.flatten(1) > 0)
        )
        bev = prior(d, k, t, c)[0] > 0
        gt = a["grid"][0].to(d)

        def avg(z):
            return z.float().mean().item() if z.numel() else 0.0

        return dict(
            index=int(i),
            seconds=elapsed,
            bytes=key[0].stat().st_size,
            coverage=[avg(z > 0) for z in d],
            quantiles=torch.quantile(d[d > 0], d.new_tensor([0.1, 0.5, 0.9])).tolist()
            if (d > 0).any()
            else [0] * 3,
            far=avg(d > 60),
            far_stability=avg(alt[d > 60]),
            resolution=avg(alt[d > 0]),
            flip=avg(flip[d > 0]),
            overlap=avg(x >= 0),
            agreement=avg(x[x >= 0]),
            road_abs_z=avg(pts[:, 2][road].abs()),
            road_points=int(road.sum()),
            bev_precision=avg(gt[bev & (gt != 255)] == 1),
            confidence_hist=torch.histc(c, 5, 0, 1).tolist(),
        )
