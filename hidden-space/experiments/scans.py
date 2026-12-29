"""Unify sparse scans from study 6 without interpolating any measurements."""

from pathlib import Path
import os
import numpy as np

SOURCE = Path(os.environ["NUSC_WORK"])
DEST = Path(os.environ["HIDDEN_WORK"])


def extract():
    tags = ["measurements", "repeat", "timecheck"]
    frame = ["scene", "time", "logs", "city", "step", "lag"]
    vectors = ["laser", "radar", "boxes"]
    parts = []
    for tag in tags:
        with np.load(SOURCE / (tag + ".npz")) as src:
            data = {
                k: src[k]
                for k in frame + vectors + [v + "_idx" for v in vectors] + ["cats"]
            }
            parts.append(data)
            assert np.array_equal(parts[0]["cats"], src["cats"])
    d = {k: np.concatenate([e[k] for e in parts]) for k in frame}
    order = np.lexsort((d["step"], d["scene"]))
    out = {k: d[k][order] for k in frame}
    out["cats"] = parts[0]["cats"]
    for v in vectors:
        idx = v + "_idx"
        n = np.concatenate([np.diff(e[idx]) for e in parts])
        start = np.r_[0, n.cumsum()]
        arr = np.concatenate([e[v] for e in parts])
        out[v] = np.concatenate([arr[start[i] : start[i + 1]] for i in order])
        out[idx] = np.r_[0, n[order].cumsum()]
    assert np.unique(out["time"]).size == len(order)
    assert np.all(np.max(np.abs(out["lag"]), axis=1) < 50000)
    print(
        len(order),
        np.unique(out["step"], return_counts=True),
        np.unique(out["logs"]).size,
    )
    np.savez(DEST / "sparse.npz", **out)


if __name__ == "__main__":
    extract()
