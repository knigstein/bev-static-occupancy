"""Read the nuScenes trainval tables once. No labels enter either sensor stream."""

import json
from pathlib import Path
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

start = time.time()


def progress(*args):
    print(int(time.time() - start), *args, flush=True)


def records(path):
    # nuScenes table files are JSON arrays, sometimes many GB.
    decoder = json.JSONDecoder()
    buf = ""
    with path.open() as f:
        while chunk := f.read(2**20):
            buf += chunk
            pos = 0
            while pos < len(buf):
                if buf[pos] in "[,] \r\t\n":
                    pos += 1
                    continue
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                yield row
            buf = buf[pos:]
    assert not buf.strip(), (path, len(buf))


def transform(r):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(np.roll(r["rotation"], -1)).as_matrix()
    m[:3, 3] = r["translation"]
    return m


def radar(path):
    # nuScenes PCD records, packed little endian. Same initial validity filters as devkit.
    with path.open("rb") as f:
        header = {}
        for line in f:
            parts = line.decode().strip().split()
            if parts:
                header[parts[0]] = parts[1:]
                if parts[0] == "DATA":
                    break
        assert header["DATA"] == ["binary"]
        dtype = np.dtype(
            [
                (k, t.lower() + n)
                for k, n, t in zip(header["FIELDS"], header["SIZE"], header["TYPE"])
            ]
        )
        a = np.frombuffer(f.read(), dtype=dtype, count=int(header["WIDTH"][0]))
    ok = (
        (a["invalid_state"] == 0)
        & (a["ambig_state"] == 3)
        & (a["dyn_prop"] < 7)
        & (a["dyn_prop"] >= 0)
        & np.isfinite(a["x"])
    )
    return np.column_stack([a[k][ok] for k in ("x", "y", "z")])


def project(x, m):
    return x @ m[:3, :3].T + m[:3, 3]


def withheld(job):
    base, scene, step, sensor_rows, poses, calib, boxes = job
    lidar_file, pose, sensor, stamp = sensor_rows["LIDAR_TOP"]
    ego = np.linalg.inv(poses[pose])
    p = np.fromfile(base / lidar_file, "<f4").reshape(-1, 5)
    p = p[~np.isin(p[:, 4], [14, 15, 18, 19, 20, 21, 22, 23])]
    xyz = project(p[:, :3].astype(float), calib[sensor])
    ok = (
        (np.abs(xyz[:, :2]) < 40).all(axis=1)
        & (xyz[:, 2] >= 0.30)
        & (xyz[:, 2] <= 2.50)
    )
    points = xyz[ok]
    tree = cKDTree(points)
    hits = []
    for ann, instance, cat, parked in boxes:
        m = ego @ transform(ann)
        w, length, h = ann["size"]
        half = np.array([length, w, h]) / 2
        center = m[:3, 3]
        neighbors = points[tree.query_ball_point(center, np.linalg.norm(half))]
        local = (neighbors - center) @ m[:3, :3]
        q = neighbors[(np.abs(local) <= half).all(axis=1)]
        x = np.floor((q[:, 0] + 40) / 4).astype(int)
        y = np.floor((q[:, 1] + 40) / 2).astype(int)
        ids, counts = np.unique(x * 40 + y, return_counts=True)
        hits.extend((instance, idx, n) for idx, n in zip(ids, counts))
    return scene, step, stamp, np.array(hits, dtype="<i4").reshape(-1, 3)


def save_frame(job):
    base, scene, step, sensor_rows, poses, calib, boxes = job
    lidar_file, pose, sensor, stamp = sensor_rows["LIDAR_TOP"]
    p = np.fromfile(base / lidar_file, "<f4").reshape(-1, 5)
    p = p[np.isin(p[:, 4], [14, 15, 18, 19, 20, 21, 22, 23])]
    xyz = project(p[:, :3].astype(float), calib[sensor])
    ok = (np.abs(xyz[:, :2]).max(axis=1) <= 55) & (np.abs(xyz[:, 2]) < 10)
    laser = np.column_stack((np.rint(xyz[ok] * 100), p[ok, 4])).astype("<i2")
    return scene, step, stamp, laser, withheld(job)[3]


def run(base, out):
    meta = base / "v1.0-trainval"

    def rows(k):
        return records(meta / (k + ".json"))

    sensors = {r["token"]: r["channel"] for r in rows("sensor")}
    calib = {
        r["token"]: (sensors[r["sensor_token"]], transform(r))
        for r in rows("calibrated_sensor")
    }
    logs = {r["token"]: (r["logfile"], r["location"]) for r in rows("log")}
    scenes = sorted(rows("scene"), key=lambda r: r["name"])
    samples = {r["token"]: r for r in rows("sample")}
    selected, meta_out = {}, {}
    for sc in scenes:
        tok = sc["first_sample_token"]
        name = sc["name"]
        meta_out[name] = logs[sc["log_token"]]
        for step in range(sc["nbr_samples"]):
            if step in (0, 8, 16, 24, 32):
                selected[tok] = (name, step)
            tok = samples[tok]["next"]
    cat = {r["token"]: r["name"] for r in rows("category")}
    cats = sorted(cat.values())
    attr = {r["token"]: r["name"] for r in rows("attribute")}
    inst = {
        r["token"]: (i, cats.index(cat[r["category_token"]]))
        for i, r in enumerate(rows("instance"))
    }
    progress("samples", len(selected), len(inst))
    boxes = {s: [] for s in selected}
    for r in rows("sample_annotation"):
        if r["sample_token"] in boxes:
            parked = any(attr[t] == "vehicle.parked" for t in r["attribute_tokens"])
            boxes[r["sample_token"]].append((r, *inst[r["instance_token"]], parked))
    progress("boxes", sum(map(len, boxes.values())))
    files = {s: {} for s in selected}
    pose_keys = set()
    for r in rows("sample_data"):
        s = r["sample_token"]
        if r["is_key_frame"] and s in files:
            cs = r["calibrated_sensor_token"]
            channel = calib[cs][0]
            if channel == "LIDAR_TOP":
                files[s][channel] = (
                    r["filename"],
                    r["ego_pose_token"],
                    cs,
                    r["timestamp"],
                )
                pose_keys.add(r["ego_pose_token"])
    progress(
        "sensors", sum(map(len, files.values())), "first", next(iter(files.values()))
    )
    poses = {
        r["token"]: transform(r) for r in rows("ego_pose") if r["token"] in pose_keys
    }
    cal = {k: v[1] for k, v in calib.items()}
    jobs = [(base, *a, files[s], poses, cal, boxes[s]) for s, a in selected.items()]
    results = []
    with ThreadPoolExecutor(6) as pool:
        for i, frame in enumerate(pool.map(save_frame, jobs)):
            results.append(frame)
            if i % 250 == 0:
                progress("frame", i, frame[3].shape, frame[4].shape)
    pack = dict(
        scene=[a[0] for a in results],
        step=[a[1] for a in results],
        time=[a[2] for a in results],
    )
    for j, key in [(3, "laser"), (4, "returns")]:
        pack[key] = np.vstack([a[j] for a in results])
        pack["off" if j == 4 else "laser_idx"] = np.cumsum(
            [0] + [len(a[j]) for a in results]
        )
    assert len(results) == 4249
    np.savez_compressed(out, **pack)
    progress("complete", len(results), Path(out).stat().st_size)


if __name__ == "__main__":
    if "NUSCENES" in os.environ:
        source = Path(os.environ["NUSCENES"])
    else:
        source = next(Path("/kaggle/input").glob("*/v1.0-trainval/scene.json"), None)
        if source is None:
            source = next(Path("/kaggle/input").glob("*/*/*/v1.0-trainval/scene.json"))
        source = source.parent.parent
    progress("source", source)
    run(source, "nested_raw.npz")
