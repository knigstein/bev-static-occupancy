"""Common grid and temporal indexing. All annotation arrays stay in local scratch."""

from pathlib import Path
import os
import numpy as np

W = Path(os.environ["HIDDEN_WORK"])
OUT = W / "results"
OUT.mkdir(exist_ok=True)
CENTRES = (
    np.stack(
        np.meshgrid(np.arange(7, 46, 2), np.arange(-15, 16, 2), indexing="ij"), axis=-1
    )
    .reshape(-1, 2)
    .astype(float)
)
T = len(CENTRES)
QUERIES = [5, 8, 11, 13, 16, 19, 21, 24]
CITIES = ("boston", "singapore")


def get(file, *keys):
    with np.load(W / (file + ".npz")) as d:
        return {k: d[k] for k in keys or d.files}


def folds(logs, city):
    table = {}
    rng = np.random.default_rng(2912)
    for b in (True, False):
        u = np.unique(logs[(city == "boston-seaport") == b])
        assert not set(u).intersection(table)
        table.update({v: i % 5 for i, v in enumerate(rng.permutation(u))})
    return np.array([table[k] for k in logs])


def part(g, k, i):
    return g[k][slice(*g[k + "_idx"][i : i + 2])]


def place(xy, m):
    return xy[:, :2] @ m[:2, :2].T + m[:2, 3]


def cells(xy):
    ix = np.floor((xy[:, :2] - [6, -16]) / 2).astype(int)
    good = ((ix >= 0) & (ix < [20, 16])).all(axis=1)
    return np.where(good, ix[:, 0] * 16 + ix[:, 1], -1)


def counts(xy):
    q = cells(xy)
    return np.bincount(q[q >= 0], minlength=T)


def bundle():
    s, g = get("sparse"), get("tracks")
    order = np.argsort(g["time"])
    j = order[np.searchsorted(g["time"][order], s["time"])]
    for k in ("time", "scene", "city", "logs", "step"):
        np.testing.assert_array_equal(g[k][j], s[k])
    assert np.array_equal(s["cats"], g["cats"])
    for i, k in enumerate(j):
        np.testing.assert_allclose(
            part(g, "boxes", k)[:, :12], part(s, "boxes", i), rtol=0, atol=1e-5
        )
    qi = np.where(np.isin(s["step"], QUERIES))[0]
    assert np.all(s["scene"][qi - 2] == s["scene"][qi])
    assert np.all(g["scene"][j[qi] + 4] == s["scene"][qi])
    assert len(qi) == 850 * 8
    return s, g, j, qi


if __name__ == "__main__":
    s, g, j, q = bundle()
    print(
        len(q),
        np.unique(g["origin"], axis=0).shape,
        np.bincount(folds(s["logs"], s["city"])[q]),
    )
    for d in [1, 2]:
        print(
            d, np.percentile((s["time"][q] - s["time"][q - d]) * 1.0e-6, [0, 50, 100])
        )
    print("all scans, positions, timestamps, annotation ids and labels agree")
