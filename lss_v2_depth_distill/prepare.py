import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import psutil
import torch

from common import HERE, OUT, ROOT, data, digest, roles, write
from teacher import BASE, DA, source
from train_ud import Student, init_weights, restore

INPUT = Path("/kaggle/input")
G = 2**30
REPOS = {
    "Metric3D": ("YvanYin", "eb5b6fac0dc155e4e52f576e304fbf11655ff339"),
    "Depth-Anything-3": ("ByteDance-Seed", "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"),
}


def install(name):
    folder = source(name)
    owner, rev = REPOS[folder.name]
    BASE.mkdir(exist_ok=True, parents=True)
    if not folder.exists():
        subprocess.run(["git", "init", "-q", str(folder)], check=True)
    if not (folder / "hubconf.py" if name != DA else folder / "src").exists():
        subprocess.run(
            [
                "git",
                "-C",
                str(folder),
                "fetch",
                "--depth=1",
                f"https://github.com/{owner}/{folder.name}.git",
                rev,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(folder), "checkout", "--detach", rev], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
        ).strip()
        != rev
    ):
        raise ValueError("teacher revision")
    if name == DA:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(HERE / "da3.txt")],
            check=True,
        )


def space(path, need):
    free = shutil.disk_usage(path).free
    if free < need:
        raise OSError(f"{path} needs {need / G:.2f} GiB, free {free / G:.2f}")
    return round(free / G, 3)


def extract(split):
    dest = ROOT / split
    if (
        (dest / "info.csv").is_file()
        and all((dest / k).is_dir() for k in ("images", "matrices"))
        and not (dest / ".ud-extract").exists()
    ):
        return
    if (ROOT / f"autonomy_yandex_dataset_{split}" / "info.csv").exists():
        return
    raw = [
        p.parent
        for p in INPUT.rglob("info.csv")
        if p.parent.name in (split, "autonomy_yandex_dataset_" + split)
        and (p.parent / "images").is_dir()
    ]
    if len(raw) == 1 and not dest.exists():
        dest.symlink_to(raw[0], target_is_directory=True)
        return
    names = (
        ["lss-test-%d-of-3.zip.bin" % i for i in range(1, 4)]
        if split == "test"
        else [f"lss-{split}.zip.bin"]
    )
    parts = []
    for name in names:
        hits = list(INPUT.rglob(name))
        if len(hits) != 1:
            raise FileNotFoundError((name, hits))
        parts.append(hits[0])
    if dest.exists() and not (dest / ".ud-extract").exists():
        raise FileExistsError(dest)
    dest.mkdir(exist_ok=True)
    marker = dest / ".ud-extract"
    marker.touch()
    if not all(map(zipfile.is_zipfile, parts)):
        joined = dest / ".joined"
        space(dest, sum(p.stat().st_size for p in parts) + G)
        with joined.open("wb") as f:
            for p in parts:
                with p.open("rb") as src:
                    shutil.copyfileobj(src, f, 8 << 20)
        parts = [joined]
    seen = {}
    for p in parts:
        with zipfile.ZipFile(p) as z:
            space(dest, sum(m.file_size for m in z.infolist()) + G)
            for m in z.infolist():
                path = Path(m.filename)
                if m.is_dir() or "__MACOSX" in path.parts or path.name.startswith("."):
                    continue
                if path.name == "info.csv":
                    target = dest / path.name
                elif path.parent.name in ("images", "matrices", "static_grids"):
                    target = dest / path.parent.name / path.name
                else:
                    continue
                if target in seen and seen[target] != m.CRC:
                    raise ValueError(target)
                seen[target] = m.CRC
                target.parent.mkdir(exist_ok=True)
                tmp = target.with_suffix(".partial")
                with z.open(m) as src, tmp.open("wb") as f:
                    shutil.copyfileobj(src, f)
                tmp.replace(target)
    if parts[0] == dest / ".joined":
        parts[0].unlink()
    marker.unlink()


def discover():
    OUT.mkdir(exist_ok=True, parents=True)
    if any(OUT.iterdir()) and not (OUT / ".ud-v1").exists():
        raise FileExistsError(OUT)
    (OUT / ".ud-v1").touch()
    ROOT.mkdir(exist_ok=True, parents=True)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("T4 x2 required")
    gpu = [torch.cuda.mem_get_info(i)[0] / G for i in range(2)]
    ram = psutil.virtual_memory().available / G
    print(f"Free GiB: GPU={gpu}, RAM={ram:.2f}", flush=True)
    if ram < 7:
        raise MemoryError(f"Available CPU RAM {ram:.2f} GiB < 7 GiB")
    if min(gpu) < 12:
        print(
            "Low free VRAM. Capacity will be tested by the real smoke run.", flush=True
        )
    report = dict(
        free_gpu=gpu,
        free_ram=ram,
        free_disk=space(OUT, 2 * G),
        torch=str(torch.__version__),
        datasets={},
        artifacts=[p.name for p in OUT.parent.iterdir()],
    )
    for split, n in [("train", 4000), ("val", 1000), ("test", 2000)]:
        extract(split)
        ds = data.Frames(ROOT, split)
        if len(ds) != n:
            raise ValueError(split)
        if split == "train":
            train = ds
        if split == "val":
            vals, nums = np.unique(roles(train.info, ds.info), return_counts=True)
            if dict(zip(vals, nums)) != dict(
                overlap=265, select=344, calibrate=179, audit=212
            ):
                raise ValueError("split")
        keys = [
            c + s
            for c in data.CAMERAS
            for s in ("", "/intrinsic_params", "/car_to_cam")
        ]
        if split != "test":
            keys += ["gt_occupancy_grid"]
        for col in keys:
            for name in ds.info[col]:
                p = ds.path / Path(name).parent.name / Path(name).name
                if not p.is_file():
                    raise FileNotFoundError(p)
        for i in (0, n // 2, n - 1):
            a = ds[i]
            k, t = a["k"], a["t"]
            if not (
                torch.isfinite(k).all()
                and torch.isfinite(t).all()
                and (k[:, [0, 1], [0, 1]] > 0).all()
                and torch.allclose(torch.linalg.det(t), torch.ones(4), atol=0.002)
                and k[1, 0, 0] > k[0, 0, 0]
                and t[2, 2, 1] > 0 > t[3, 2, 1]
            ):
                raise ValueError("calibration")
        report["datasets"][split] = dict(
            path=str(ds.path), n=n, sha=digest((ds.path / "info.csv").read_bytes())
        )
    report["source"], report["inventory"] = checkpoints()
    write(OUT / "discovery.json", report)
    print(report, flush=True)
    return report


def checkpoints():
    inventory = {}
    good = []
    template = Student({})
    for directory in (
        OUT.parent / "lss_v2",
        OUT.parent / "lss_v2_bda",
        OUT.parent / "lss_v2_fb",
        OUT.parent,
    ):
        for p in sorted(directory.glob("*.pt")):
            try:
                s = restore(p)
                record = dict(
                    stage=s.get("stage"),
                    epoch=s.get("epoch"),
                    keys=list(s)[:20],
                    size=p.stat().st_size,
                    mtime=p.stat().st_mtime_ns,
                )
                inventory[str(p)] = record
                # Fixed training endpoint or explicit select-only provenance. No all-val winners.
                endpoint = (
                    s.get("stage") == "validate"
                    and ("optimizer" in s or "opt" in s)
                    and s.get("epoch", 0) > 0
                    and s.get("epoch") == s.get("epochs")
                )
                clean = endpoint or (
                    s.get("stage") == "select" and s.get("train_split") == "train"
                )
                record["eligible"] = clean
                if not clean:
                    continue
                init_weights(template, s)
                record["compatible"] = True
                if directory.name != "lss_v2_fb":
                    good.append(str(p))
            except Exception as e:
                inventory.setdefault(str(p), {})["rejected"] = str(e)[:250]
    return (good[0] if good else None), inventory
