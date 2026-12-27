"""Run the C101 decision rules on a deterministic synthetic road."""

import numpy as np

HEIGHT, WIDTH = 188, 126
SIZE = HEIGHT * WIDTH


def decisions(x, occupied, clean, outer):
    """Return two acceptance masks and their ascending sort keys."""
    x = x.astype(np.int16)
    signed = np.where(occupied[:, None], 255 - x[:, :6], x[:, :6])
    main = clean & (signed[:, :4].min(1) >= 148) & (signed[:, 4:].min(1) >= 166)
    # Preserve the historical float32 tie ordering within a frame.
    margin = (x[:, :6].astype("f") / 255 - 0.5) * (1 - 2 * occupied.astype("f"))[
        :, None
    ]
    weakest = margin.reshape(-1, 3, 2).mean(2).min(1)
    strength = 0.6 * margin.mean(1) + 0.4 * weakest
    pairs = x[:, [0, 1, 2, 3, 6, 7]].reshape(-1, 3, 2).sum(2)
    extra = outer & occupied & (pairs.max(1) <= 191)
    return main, -strength, extra, pairs.sum(1)


def prefix(mask, priority, cost, budget):
    ids = np.flatnonzero(mask)
    ids = ids[np.argsort(priority[ids], kind="stable")]
    return ids[np.cumsum(cost[ids], dtype=np.int64) <= budget]


def select(data, base):
    ids, x, cost = data["cell"], data["prob"], data["cost"]
    if (
        np.any(np.diff(ids) <= 0)
        or np.any(ids < 0)
        or np.any(ids >= base.size)
        or np.any(ids % SIZE >= 48 * WIDTH)
        or not cost.all()
    ):
        raise ValueError("Invalid candidate positions or weights")
    total = data["total"]
    cap = total // np.where(data["external"], 20, 40)
    room = np.minimum((3 * total // 400)[:, None], cap[:, None] - data["spent"])
    if room.min() < 0:
        raise ValueError("Earlier edits exceed a cumulative budget")
    bit = base.ravel()[ids]
    frame = ids // SIZE
    outer = data["nomap"][frame] & (ids % SIZE >= 37 * WIDTH)
    main, priority, extra, secondary_key = decisions(x, bit, data["clean"], outer)
    a = np.zeros(len(ids), bool)
    b = np.zeros_like(a)
    union = np.zeros_like(a)
    boundaries = np.searchsorted(frame, np.arange(len(base) + 1))
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if start == end:
            continue
        s = slice(start, end)
        for side in (0, 1):
            eligible = main[s] & (bit[s] == side)
            chosen = prefix(eligible, priority[s], cost[s], room[i, side])
            a[start + chosen] = True
        secondary = prefix(extra[s], secondary_key[s], cost[s], room[i, 1])
        b[start + secondary] = True
        # If the combined removals overflow, drop all extra requests in this frame.
        combined = a[s] | b[s]
        used = cost[s][combined & bit[s]].sum(dtype=np.int64)
        union[s] = combined if used <= room[i, 1] else a[s]
    return {"primary": ids[a], "secondary": ids[b], "c101": ids[union]}


def example():
    """Synthetic road, candidate scores and reference map. No contest samples."""
    r, c = np.indices((HEIGHT, WIDTH))
    center = 63 + np.rint(14 * np.sin(r / 48)).astype(int)
    road = (abs(c - center) <= 19) | ((r > 90) & (r < 114) & (c < 65))
    divider = (c == center + 5) & (r > 55) & (r < 155)
    target = (~road | divider)[None]
    base = target.copy()
    # Simulate a false obstacle along the right edge and two missing segments.
    ids = np.arange(8, 25)
    base[0, ids, center[ids, 0] + 19] = True
    base[0, np.arange(25, 29), center[25:29, 0] - 20] = False
    base[0, np.arange(39, 44), center[39:44, 0] + 19] = True
    # Generate candidate locations from predicted boundaries only.
    window = np.lib.stride_tricks.sliding_window_view(
        np.pad(base[0], 1, mode="edge"), (3, 3)
    )
    edge = window.any((2, 3)) & ~window.all((2, 3))
    cell = np.flatnonzero(edge & (r < 48))
    row, col = np.divmod(cell, WIDTH)
    distance = col - center[row, 0]
    x = np.full((len(cell), 8), 128, np.uint8)
    x[(distance == 19) & (row >= 8) & (row <= 24)] = [82, 69, 51, 76, 49, 41, 73, 74]
    x[(distance == -20) & (row >= 25) & (row <= 28)] = [
        170,
        180,
        199,
        200,
        172,
        180,
        188,
        191,
    ]
    # These cells qualify only for the secondary rule.
    x[(distance == 19) & (row >= 39) & (row <= 43)] = [87, 88, 75, 65, 126, 132, 85, 90]
    data = dict(
        cell=cell,
        prob=x,
        clean=np.ones(len(cell), bool),
        nomap=np.array([True]),
        external=np.array([True]),
        cost=np.ones(len(cell), int),
        total=np.array([SIZE]),
        spent=np.zeros((1, 2), int),
    )
    maps = {"c100": base}
    for name, chosen in select(data, base).items():
        maps[name] = base.copy()
        maps[name].ravel()[chosen] ^= True
    return maps, data, target


def counts(pred, y):
    """Rows are frames. Columns are TP, TN, FP, FN. Unknown labels contribute zero."""
    return np.stack(
        [
            ((y == j) & (pred == k)).sum((1, 2))
            for j, k in ((1, 1), (0, 0), (0, 1), (1, 0))
        ],
        axis=1,
    )


def metrics(table):
    tp, tn, fp, fn = table.astype(np.float64).T
    correct = np.stack([tp, tn])
    unions = correct + fp + fn
    included = (unions > 0).sum(0)
    keep = included > 0
    if not keep.any():
        raise ValueError("No labelled frames")
    avg = (correct / unions.clip(1)).sum(0)[keep] / included[keep]
    denom = (tp + fp + fn).sum()
    return 100 * avg.mean(), 100 * tp.sum() / denom if denom else np.nan


def diagnostics(pred, y):
    known = y < 2

    def nearby(label):
        padded = np.pad(y == label, ((0, 0), (1, 1), (1, 1)))
        return np.logical_or.reduce(
            [
                padded[:, r : r + HEIGHT, c : c + WIDTH]
                for r in range(3)
                for c in range(3)
            ]
        )

    border = known & nearby(0) & nearby(1)
    wrong = known & (y != pred)
    print(
        f"Boundary share of labels {border.sum() / known.sum():.2%}, of errors {wrong[border].sum() / wrong.sum():.2%}"
    )
    for lo, hi in [(0, 37), (37, 75), (75, 125), (125, 188)]:
        t = counts(pred[:, lo:hi], y[:, lo:hi])
        tp, _, fp, fn = t.sum(0)
        print(
            f"Rows {lo:3d}–{hi - 1:3d}   IoU+ {metrics(t)[1]:.2f}   precision {tp / (tp + fp):.2%}   recall {tp / (tp + fn):.2%}"
        )


def main():
    maps, _, target = example()
    print("Synthetic road, no competition data")
    for name, grid in maps.items():
        print(
            f"{name:10s}  changed {(grid != maps['c100']).sum():2d}  errors {(grid != target).sum():2d}"
        )


if __name__ == "__main__":
    main()
