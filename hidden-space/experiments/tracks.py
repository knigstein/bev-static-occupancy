"""nuScenes trainval keyframes. Read poses and annotation tracks for evaluation and privileged controls."""

import json
from pathlib import Path
import os
import time


import numpy as np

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


def run(meta, out):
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

    if (meta / "sample_data.json").is_file():
        files = {}
        for r in rows("sample_data"):
            if r["is_key_frame"] and r["sample_token"] in selected:
                cs = r["calibrated_sensor_token"]
                if calib[cs][0] == "LIDAR_TOP":
                    files[r["sample_token"]] = (r["ego_pose_token"], r["timestamp"], cs)
        assert len(files) == len(selected)
        progress("lidar", len(files))
        needed = {p for p, _, _ in files.values()}
        poses = {
            r["token"]: transform(r) for r in rows("ego_pose") if r["token"] in needed
        }
    else:
        files = {
            tok: (r["timestamp"], r["timestamp"], None)
            for tok, r in samples.items()
            if tok in selected
        }
        needed = {p for p, _, _ in files.values()}
        poses = {}
        for r in rows("ego_pose"):
            t = r["timestamp"]
            if t in needed:
                if t in poses:
                    assert np.allclose(poses[t], transform(r))
                poses[t] = transform(r)
        assert len(poses) == len(needed)
    progress("poses", len(poses))
    names, steps, stamps, pose, origin, track, offset = [], [], [], [], [], [], [0]
    for tok, (sc, step) in selected.items():
        p, stamp, cs = files[tok]
        names.append(sc)
        stamps.append(stamp)
        steps.append(step)
        pose.append(poses[p])
        origin.append(calib[cs][1][:3, 3] if cs else np.full(3, np.nan))
        ego = np.linalg.inv(poses[p])
        for ann, instance, category, parked in boxes[tok]:
            m = ego @ transform(ann)
            w, length, h = ann["size"]
            track.append(
                [
                    instance,
                    category,
                    parked,
                    *m[:3, 3],
                    length,
                    w,
                    h,
                    np.arctan2(m[1, 0], m[0, 0]),
                    ann["num_lidar_pts"],
                    ann["num_radar_pts"],
                    int(ann["visibility_token"] or 0),
                ]
            )
        offset.append(len(track))
    np.savez(
        out / "tracks.npz",
        scene=names,
        step=steps,
        time=stamps,
        cats=cats,
        pose=pose,
        origin=origin,
        logs=[meta_out[n][0] for n in names],
        city=[meta_out[n][1] for n in names],
        boxes=np.asarray(track, "<f4"),
        boxes_idx=offset,
    )
    progress("done", len(names), len(track))


if __name__ == "__main__":
    dest = Path(os.environ["HIDDEN_WORK"])
    run(dest / "v1.0-trainval", dest)
