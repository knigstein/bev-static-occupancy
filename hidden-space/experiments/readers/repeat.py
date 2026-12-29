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
    xyz = np.column_stack([a[k] for k in ("x", "y", "z")])
    return xyz[ok], xyz[~ok & np.isfinite(xyz).all(axis=1)]


def project(x, m):
    return x @ m[:3, :3].T + m[:3, 3]


def withheld(job):
    base, scene, step, sensor_rows, poses, calib, boxes = job
    lidar_file, pose, sensor, stamp = sensor_rows["LIDAR_TOP"]
    ego = np.linalg.inv(poses[pose])
    p = np.fromfile(base / lidar_file, "<f4").reshape(-1, 5)
    p = p[~np.isin(p[:, 4], [15, 19, 21, 23])]
    xyz = project(p[:, :3].astype(float), calib[sensor])
    ok = (
        (np.abs(xyz[:, :2]) < 40).all(axis=1)
        & (xyz[:, 2] >= 0.30)
        & (xyz[:, 2] <= 2.50)
    )
    points = xyz[ok]
    tree = cKDTree(points)
    hits, shifted = [], []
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
        q = q[(q[:, 0] >= -38) & (q[:, 0] < 38) & (q[:, 1] >= -39) & (q[:, 1] < 39)]
        x = np.floor((q[:, 0] + 38) / 4).astype(int)
        y = np.floor((q[:, 1] + 39) / 2).astype(int)
        ids, counts = np.unique(x * 40 + y, return_counts=True)
        shifted.extend((instance, idx, n) for idx, n in zip(ids, counts))
    return np.array(hits, dtype="<i4").reshape(-1, 3), np.array(
        shifted, dtype="<i4"
    ).reshape(-1, 3)


def panel(p, calib):
    # Physical target proxies made only from withheld rings. No annotation required.
    withheld_points = p[~np.isin(p[:, 4], [15, 19, 21, 23])]
    xyz = project(withheld_points[:, :3].astype(float), calib)
    mask = (np.abs(xyz[:, :2]) < 40).all(axis=1)
    heights = xyz[:, 2]
    z = []
    for lo, hi in ((0.30, 2.50), (-0.50, 0.30)):
        good = mask & (heights >= lo) & ((heights <= hi) if hi > 1 else (heights < hi))
        tile = np.floor((xyz[good, :2] + 40) / (4, 2)).astype(int)
        n = np.bincount(tile[:, 0] * 40 + tile[:, 1], minlength=800)
        z.append(np.minimum(n, 65535).astype("<u2"))
    return np.stack(z)


def find_root(meta):
    import os

    for candidate in (
        meta.parent,
        meta.parent.parent,
        meta.parent.parent / "Blobs",
        meta.parent.parent / "Samples",
        meta.parent.parent / "blobs",
    ):
        if (candidate / "samples" / "LIDAR_TOP").is_dir():
            return candidate
    for path, dirs, _ in os.walk(meta.parent.parent):
        if "samples" in dirs and (Path(path) / "samples" / "LIDAR_TOP").is_dir():
            return Path(path)
        dirs[:] = [d for d in dirs if d not in ("sweeps", "maps")]
    raise RuntimeError(
        "samples/LIDAR_TOP not found: " + repr(list(meta.parent.parent.iterdir()))
    )


def save_frame(job):
    base, scene, step, sensor_rows, poses, calib, boxes = job
    lidar_file, pose, sensor, stamp = sensor_rows["LIDAR_TOP"]
    ego = np.linalg.inv(poses[pose])
    p = np.fromfile(base / lidar_file, "<f4").reshape(-1, 5)
    counts = panel(p, calib[sensor])
    p = p[np.isin(p[:, 4], [15, 19, 21, 23])]
    xyz = project(p[:, :3].astype(float), calib[sensor])
    ok = (np.abs(xyz[:, :2]).max(axis=1) <= 55) & (np.abs(xyz[:, 2]) < 10)
    laser = np.column_stack((np.rint(xyz[ok] * 100), p[ok, 4])).astype("<i2")
    rad, lags, rejected, channel, other_channel = [], [], [], [], []
    for c in sorted(sensor_rows):
        if c.startswith("RADAR"):
            file, ps, cs, ts = sensor_rows[c]
            kept, other = radar(base / file)
            mat = ego @ poses[ps] @ calib[cs]
            rad.append(project(kept, mat)[:, :2])
            rejected.append(project(other, mat)[:, :2])
            channel.extend([len(lags)] * len(kept))
            other_channel.extend([len(lags)] * len(other))
            lags.append(ts - stamp)
    assert len(rad) == 5
    b = []
    for ann, instance, cat, parked in boxes:
        m = ego @ transform(ann)
        w, length, h = ann["size"]
        b.append(
            [
                instance,
                cat,
                parked,
                *m[:3, 3],
                length,
                w,
                h,
                np.arctan2(m[1, 0], m[0, 0]),
                ann["num_lidar_pts"],
                ann["num_radar_pts"],
            ]
        )
    hits, shifted = withheld(job)
    return (
        scene,
        step,
        stamp,
        laser,
        np.vstack(rad).astype("<f4"),
        np.array(b, "<f4").reshape(-1, 12),
        lags,
        hits,
        counts,
        np.vstack(rejected).astype("<f4"),
        np.array(channel, "u1"),
        np.array(other_channel, "u1"),
        shifted,
    )


def run(meta, base, out):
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
            if step in (3, 11, 19):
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
    adj = {
        samples[t][direction] for t in selected for direction in ("prev", "next")
    } | set(selected)
    trajectory = {}
    for r in rows("sample_annotation"):
        if r["sample_token"] in adj:
            trajectory[r["sample_token"], inst[r["instance_token"]][0]] = (
                r["translation"],
                r["rotation"],
            )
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
            if channel.startswith(("LIDAR", "RADAR")):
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
    aligned, delta = [], []
    for tok in selected:
        row = samples[tok]
        time = row["timestamp"]
        lidar = files[tok]["LIDAR_TOP"]
        delta.append(lidar[3] - time)
        ego = np.linalg.inv(poses[lidar[1]])
        for _, instance, _, _ in boxes[tok]:
            rec = []
            for adj_id in [row["prev"], tok, row["next"]]:
                xyzw = trajectory.get((adj_id, instance))
                if xyzw is None:
                    rec.append([np.nan] * 4)
                else:
                    m = ego @ transform(dict(translation=xyzw[0], rotation=xyzw[1]))
                    rec.append(
                        [
                            samples[adj_id]["timestamp"] - time,
                            *m[:2, 3],
                            np.arctan2(m[1, 0], m[0, 0]),
                        ]
                    )
            aligned.append(rec)
    del trajectory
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
        lag=[a[6] for a in results],
        cats=cats,
        logs=[meta_out[a[0]][0] for a in results],
        city=[meta_out[a[0]][1] for a in results],
    )
    for j, key in enumerate(("laser", "radar", "boxes"), 3):
        pack[key] = np.vstack([a[j] for a in results])
        pack[key + "_idx"] = np.cumsum([0] + [len(a[j]) for a in results])
    pack["returns"] = np.vstack([a[7] for a in results])
    pack["off"] = np.cumsum([0] + [len(a[7]) for a in results])
    pack["panel"] = np.stack([a[8] for a in results])
    pack["rejected"] = np.vstack([a[9] for a in results])
    pack["rejected_idx"] = np.cumsum([0] + [len(a[9]) for a in results])
    pack["channel"] = np.concatenate([r[10] for r in results])
    pack["other_channel"] = np.concatenate([r[11] for r in results])
    pack["aligned"] = np.array(aligned, dtype="f8")
    pack["lidar_delta"] = np.array(delta)
    assert len(aligned) == len(pack["boxes"])
    np.testing.assert_allclose(
        pack["aligned"][:, 1, 1:3], pack["boxes"][:, 3:5], atol=1e-4, rtol=1e-5
    )
    assert len(pack["radar"]) == len(pack["channel"]) and len(pack["rejected"]) == len(
        pack["other_channel"]
    )
    pack["second"] = np.vstack([a[12] for a in results])
    pack["second_idx"] = np.cumsum([0] + [len(a[12]) for a in results])
    np.savez_compressed(out, **pack)
    progress("complete", len(results), Path(out).stat().st_size)


if __name__ == "__main__":
    if "NUSCENES" in os.environ:
        metadata = Path(os.environ["NUSCENES"]) / "v1.0-trainval"
        data = Path(os.environ.get("NUSC_BLOBS", str(metadata.parent)))
    else:
        root = Path("/kaggle/input")
        metadata = next(
            f.parent
            for n in range(1, 6)
            for f in root.glob("*/" * n + "v1.0-trainval/scene.json")
        )
        data = find_root(metadata)
    progress("metadata and samples", metadata, data)
    run(metadata, data, "repeat.npz")
