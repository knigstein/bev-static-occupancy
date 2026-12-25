"""Four-camera BEV occupancy. Train the IPM network or run the C83 correction."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CAMERAS = (
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
)


def read_rows(root, split):
    with (root / f"autonomy_yandex_dataset_{split}" / "info.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    if not rows or len({row["header_ts"] for row in rows}) != len(rows):
        raise ValueError("Empty split or duplicate timestamps")
    return rows


def read_views(root, row):
    views = []
    for key in CAMERAS:
        path = root / row[key]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        k = np.load(root / row[key + "/intrinsic_params"], allow_pickle=False)
        t = np.load(root / row[key + "/car_to_cam"], allow_pickle=False)
        views.append((image, k, t))
    return views


def read_grid(root, row):
    grid = np.load(root / row["gt_occupancy_grid"], allow_pickle=False)
    if grid.shape != (1, 188, 126):
        raise ValueError(f"Unexpected label shape {grid.shape}")
    return np.where((grid[0] == 0) | (grid[0] == 1), grid[0], 255).astype("u1")


def _views(views):
    if len(views) != 4:
        raise ValueError("Expected four views")
    for image, k, t in views:
        if (
            image.ndim != 3
            or image.shape[-1] != 3
            or image.dtype != np.uint8
            or k.shape != (3, 4)
            or t.shape != (4, 4)
        ):
            raise ValueError("Expected HWC BGR bytes, K (3,4), car_to_cam (4,4)")
        yield image, k, t


ROWS, COLS = 188, 126
N = ROWS * COLS
CHANNELS = (
    "log_resolution",
    "ground_luma",
    "above_green",
    "ground_texture",
    "above_texture",
    "radial_step",
    "height_step",
    "upright_edge",
    "ground_line",
    "upright_line",
)
LATERAL = np.array([-0.8, -0.24, 0.0, 0.24, 0.8], "f")
RADIAL = np.array([-1.2, -0.4, 0.0, 0.4, 1.2], "f")
HEIGHT = np.array([0.05, 0.35, 0.80, 1.40, 2.15], "f")


def template():
    xx, yy = np.meshgrid(
        (np.arange(ROWS) + 0.5) * 150 / ROWS,
        (np.arange(COLS) + 0.5) * 100 / COLS - 50,
        indexing="ij",
    )
    x = xx.reshape(-1, 1)
    y = yy.reshape(-1, 1)
    r = np.hypot(x, y)
    a = np.repeat(np.r_[RADIAL, np.zeros(4)], 5)
    b = np.tile(LATERAL, 9)
    z = np.repeat(np.r_[np.repeat(HEIGHT[0], 5), HEIGHT[1:]], 5)
    return np.stack(
        [
            x + (x * a - y * b) / r,
            y + (y * a + x * b) / r,
            np.broadcast_to(z, (N, 45)),
            np.ones((N, 45)),
        ],
        2,
    ).astype("f")


XYZ = template()
CORNERS = XYZ[:, [0, 4, 20, 24, 40, 44]].copy().reshape(-1, 4)
CENTERS = XYZ[:, 12].copy()


def quality(img, P, fx):
    h, w = img.shape[:2]
    q = CORNERS @ P.T
    x, y, z = q.T
    active = (
        ((z > 1) & (x >= z) & (x < (w - 2) * z) & (y >= z) & (y < (h - 2) * z))
        .reshape(N, 6)
        .all(1)
    )
    den = CENTERS @ P[2]
    return np.where(active, fx / np.maximum(den, 1), 0.0)


def line(z):
    m = z.mean(1)
    return m[:, 2] - 0.25 * (m[:, 0] + m[:, 1] + m[:, 3] + m[:, 4])


def describe(bgr, scale):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype("f").reshape(-1, 9, 5)
    green = bgr[:, 25:, 1].mean(1, dtype="f") - 0.5 * (
        bgr[:, 25:, 0].mean(1, dtype="f") + bgr[:, 25:, 2].mean(1, dtype="f")
    )
    g = gray[:, :5]
    v = gray[:, 5:]
    gy = g.mean(2)
    vy = v.mean(2)
    # Sign-consistent edge across projected height, discount horizontal clutter.
    grad = np.diff(v, axis=2)
    avg = grad.mean(1)
    score = (avg**2 / (np.mean(abs(grad), axis=1) + 3)).max(1)

    def contrast(z):
        return 50 * np.log1p(z)

    def signed(z):
        return 128 + 40 * np.arcsinh(z / 10)

    F = np.column_stack(
        [
            1 + 38 * np.log1p(scale),
            gy.mean(1),
            signed(green),
            contrast(g.std((1, 2))),
            contrast(v.std((1, 2))),
            signed(0.5 * (gy[:, 3] + gy[:, 4] - gy[:, 0] - gy[:, 1])),
            signed(vy.mean(1) - gy[:, 2]),
            contrast(score),
            signed(line(g)),
            signed(line(v)),
        ]
    )
    return np.rint(F.clip(0, 255)).astype("u1")


def texture(views):
    """Compute ten pavement and vertical structure descriptors per cell."""
    imgs = [
        (img, K.astype("f") @ T.astype("f"), np.float32(K[0, 0]))
        for img, K, T in _views(views)
    ]
    scales = np.stack([quality(*q) for q in imgs])
    pick = scales.argmax(0)
    best = scales.max(0)
    out = np.zeros((N, 10), "u1")

    for j, (img, P, _) in enumerate(imgs):
        ids = np.flatnonzero((pick == j) & (best > 0))

        if not len(ids):
            continue
        pts = (XYZ[ids].reshape(-1, 4) @ P.T).reshape(len(ids), 45, 3)
        uv = pts[:, :, :2] / pts[:, :, 2:]
        bgr = cv2.remap(img, uv, None, cv2.INTER_LINEAR)
        out[ids] = describe(bgr, best[ids])
    return out.reshape(ROWS, COLS, 10)


r, c = np.indices((188, 126), dtype="f")
X = (r + 0.5) * 150 / 188
Y = (c - 62.5) * 100 / 126
heights = [-0.45, 0, 0.45, 1.2, 2.4]
points = np.concatenate(
    [
        np.stack([X, Y, np.full_like(X, z), np.ones_like(X)]).reshape(4, -1)
        for z in heights
    ],
    1,
)


def ipm_input(views):
    """Select one camera per cell by ground resolution and height coverage."""
    out = np.zeros((188, 126, 16), "u1")
    best = np.zeros(X.shape, "f")
    for img, K, T in _views(views):
        h, w = img.shape[:2]
        P = (K @ T).astype("f")
        u, v, d = (P @ points).reshape(3, 5, 188, 126)
        u /= d.clip(1)
        v /= d.clip(1)
        ok = (d > 1) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
        qual = (K[0, 0] / d[1].clip(1)) * ok[1] * (0.65 + 0.35 * ok.mean(0))
        take = qual > best
        if not take.any():
            continue
        image = cv2.remap(
            img, u.reshape(-1, 126), v.reshape(-1, 126), cv2.INTER_LINEAR
        ).reshape(5, 188, 126, 3)
        out[take, :15] = image[:, take].transpose(1, 0, 2).reshape(-1, 15)
        best[take] = qual[take]
    out[:, :, 15] = np.clip(np.log1p(best) * 48, 0, 255)
    pooled = (
        out[::2, ::2].astype("i2") + out[1::2, ::2] + out[::2, 1::2] + out[1::2, 1::2]
    )
    return ((pooled + 2) // 4).astype("u1")


class Unit(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(w, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(),
            nn.Conv2d(w, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Road(nn.Module):
    def __init__(self):
        super().__init__()
        self.early = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            Unit(24),
        )
        self.late = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            Unit(48),
            Unit(48),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(72, 24, 1), Unit(24), nn.Conv2d(24, 8, 1), nn.PixelShuffle(2)
        )
        x, y = torch.meshgrid(
            torch.linspace(0, 1, 94), torch.linspace(-1, 1, 63), indexing="ij"
        )
        self.register_buffer("coords", torch.stack([x, y.abs()])[None])

    def forward(self, z):
        z = (z.float() / 128 - 1).permute(0, 3, 1, 2)
        a = torch.cat(
            [
                z,
                z[:, 3:6] - z[:, 9:12],
                z[:, 6:9] - z[:, :3],
                self.coords.expand(len(z), -1, -1, -1),
            ],
            1,
        )
        h = self.early(a.contiguous(memory_format=torch.channels_last))
        w = F.interpolate(
            self.late(h), size=(94, 63), mode="bilinear", align_corners=False
        )
        return self.fuse(torch.cat([h, w], 1))


def objective(logits, labels):
    """Occupancy on known cells and availability on all cells."""
    valid = ((labels == 0) | (labels == 1)).float()
    target = (labels == 1).float()
    ce = F.binary_cross_entropy_with_logits(logits[:, 0], target, reduction="none")
    aux = F.binary_cross_entropy_with_logits(logits[:, 1], valid)

    def iou(p, q):
        inter = (p * q * valid).sum((1, 2))
        union = ((p + q - p * q) * valid).sum((1, 2))
        return ((inter + 1) / (union + 1)).mean()

    p = logits[:, 0].sigmoid()
    return (
        (ce * valid).sum() / valid.sum().clamp_min(1)
        + 0.25 * aux
        + 0.6
        - 0.3 * (iou(p, target) + iou(1 - p, 1 - target))
    )


@torch.inference_mode()
def predict(model, batch):
    """Mirror the BEV input laterally and average probabilities after alignment."""
    if model.training:
        raise ValueError("Call eval() before prediction")
    p = (
        model(batch)[:, 0].sigmoid() + model(batch.flip(2))[:, 0].sigmoid().flip(2)
    ) * 0.5
    if not torch.isfinite(p).all():
        raise ValueError("Non-finite IPM output")
    return (p * 255).round().byte()


SHAPE = (188, 126)


@dataclass(frozen=True)
class Frame:
    """One aligned frame. Masks are bool. Feature grids are uint8."""

    c71: np.ndarray
    c73: np.ndarray
    c75: np.ndarray
    soft69: np.ndarray
    fields: tuple[np.ndarray, ...]  # K70 context, K70 known, K68 context, K68 known
    texture: np.ndarray
    ipm: np.ndarray
    locked: bool = False
    special: bool = False

    def __post_init__(self):
        for m in (self.c71, self.c73, self.c75):
            if m.dtype != np.bool_ or m.shape != SHAPE:
                raise ValueError("Expected 188 x 126 boolean masks")
        if len(self.fields) != 4 or self.soft69.max() > 250:
            raise ValueError("Check field order and C69 scale")
        for a in (*self.fields, self.soft69, self.ipm):
            if a.shape != SHAPE or a.dtype != np.uint8:
                raise ValueError("Expected 188 x 126 byte grids")
        if self.texture.shape != (*SHAPE, 10) or self.texture.dtype != np.uint8:
            raise ValueError("Expected ten texture channels")

    def restored(self):
        protect = self.c71 & ~self.c73 & ~self.c75 & (self.c71.mean() < 0.5)
        return self.c75 | protect, protect

    def visibility(self):
        v = self.fields[1]
        return np.where(v > 126, 0, v).astype(float)


def design(frame, ids):
    """Ordered feature matrix. The first 77 columns form the smaller model."""
    m = frame.c73
    row, col = divmod(ids, 126)
    distance = sum(
        cv2.distanceTransform(h.astype("u1"), cv2.DIST_C, 3) for h in (m, ~m)
    )
    z = [
        np.ones(len(ids)),
        row / 188,
        np.clip((abs(col - 62.5) / (row + 1) - 0.45) * 1.5, 0, 1),
        distance.ravel()[ids].clip(1, 15),
        np.full(len(ids), frame.c71.mean()),
    ]

    def pool(a, windows):
        return [a.ravel()[ids]] + [cv2.blur(a, k).ravel()[ids] for k in windows]

    fields = [
        np.where(h > 126, 0 if k % 2 else 63, h) / 126
        for k, h in enumerate(frame.fields)
    ]
    for h in [m, frame.c71, *fields]:
        z += pool(h.astype("f"), [(5, 5), (13, 13), (1, 7), (7, 1)])
    q = frame.soft69.astype("f") / 250
    z += pool(q, [(5, 5), (15, 15), (31, 31)]) + [
        (q**2).ravel()[ids],
        abs(q - 0.36).ravel()[ids],
    ]
    t = frame.texture.astype("f") / 255
    for h in [t, cv2.blur(t, (3, 3)), cv2.blur(t, (9, 9))]:
        z.extend(h.reshape(-1, 10)[ids].T)
    x = np.column_stack(z)
    confidence = x[:, 35:36] - 0.36
    ipm = np.column_stack(pool(frame.ipm.astype("f") / 255, [(5, 5), (15, 15)]))
    return np.column_stack(
        [x, ipm, ipm * confidence, x[:, 41:71] * confidence, x[:, :35] * confidence]
    )


def moments(frame, labels):
    """One training frame. Sum over eligible frames in each training fold."""
    y = labels.reshape(SHAPE)
    j = np.flatnonzero((y == 0) | (y == 1))
    t = y.ravel()[j] == 1
    old = frame.c73.ravel()[j]
    u = max((old | t).sum(), 200)
    v = max((~old | ~t).sum(), 200)
    w = np.where(t, 1 / u + (~old & ~t).sum() / v**2, 1 / v + (old & t).sum() / u**2)
    x = np.column_stack([design(frame, j), t - 0.5])
    return np.stack([(x[s].T * w[s]) @ x[s] for s in (~old, old)])


def fit(gram):
    if gram[0, 0] <= 0:
        raise ValueError("Empty calibration group")
    norm = gram / gram[0, 0]
    L = norm[:-1, :-1].copy()
    scale = np.maximum(L.diagonal() - L[0] ** 2, 1e-5)
    scale[0] = 0
    L += np.diag(0.01 * scale)
    return np.linalg.solve(L, norm[:-1, -1])


def fit_heads(all_frames, dense_frames):
    """Two feature widths and two populations. Split each fit by C73 class."""

    def solve(g, n):
        cols = np.r_[:n, 142]
        return np.stack([fit(z[np.ix_(cols, cols)]) for z in g])

    return tuple(solve(g, n) for g in (all_frames, dense_frames) for n in (77, 142))


def expert_features(im, ix):
    x = im.astype("f") / 255
    raw = x.reshape(-1, 10)[ix]
    r = (ix // 126 + 0.5) / 188
    y = abs(ix % 126 - 62.5) / 63
    out = [
        np.ones(len(ix)),
        r,
        y,
        r * r,
        y * y,
        np.exp(-y * 7),
        np.exp(-r * 5),
        raw,
        raw**2,
    ]
    for k in [(3, 3), (19, 3), (3, 19), (31, 31)]:
        mean = cv2.blur(x, k).reshape(-1, 10)[ix]
        out.extend([mean, abs(raw - mean)])
    v = x[:, :, 0] > 0
    if v.any():
        mu = x[v].mean(0)
        sd = x[v].std(0).clip(0.06)
        out.extend(
            [
                ((raw - mu) / sd).clip(-4, 4),
                np.broadcast_to(mu, raw.shape),
                np.broadcast_to(sd, raw.shape),
            ]
        )
    else:
        out.extend([raw] * 3)
    return np.column_stack(out)


def _special_score(frame, weights, expert):
    w = weights / weights.sum()

    def center(x):
        d = x - (w * x).sum()
        return d / max(np.sqrt((w * d**2).sum()), 0.05)

    raw = expert_features(frame.texture, np.arange(w.size)) @ expert
    q = frame.fields[0]
    return (
        0.4 * center(frame.soft69 / 250)
        + 0.3 * center(np.where(q <= 126, q / 126, 0.5))
        + 0.3 * center(raw.reshape(SHAPE).clip(-0.5, 0.5))
    )


def ranked_prefix(scores, cost, limit):
    """Stable prefix. A cell that exceeds the budget ends the selection."""
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    order = np.argsort(-scores, kind="stable")
    return order[cost[order].cumsum() <= limit]


def refine(frame, heads, expert):
    """Return the final 2-D Boolean map without modifying the inputs."""
    out, protected = frame.restored()
    w = frame.visibility()
    if frame.locked or not w.any():
        return out
    eligible = (w > 0) & ~protected
    if frame.special:
        signal = _special_score(frame, w, expert)
        if not np.isfinite(signal).all():
            raise ValueError("Non-finite specialist scores")
        j = np.flatnonzero(eligible & out & (signal < 0))
        cost = (w / w.sum()).ravel()[j]
        out.ravel()[j[ranked_prefix(-signal.ravel()[j], cost, 0.05)]] = False
        return out
    if [a.shape for a in heads] != [(2, 77), (2, 142)] * 2:
        raise ValueError("Expected four class-conditional heads")
    j = np.flatnonzero(eligible)
    x = design(frame, j)
    sg = frame.c73.ravel()[j].astype(int)
    old = out.ravel()[j]
    value = np.mean([(x[:, : a.shape[1]] * a[sg]).sum(1) for a in heads], axis=0)
    if not np.isfinite(value).all():
        raise ValueError("Non-finite head scores")
    gain = value * (1 - 2 * old.astype(float))
    for side in (False, True):
        s = np.flatnonzero((gain > 0.045) & (old == side))
        pick = ranked_prefix(gain[s], w.ravel()[j[s]], 0.0075 * w.sum())
        out.ravel()[j[s[pick]]] ^= True
    return out


def score(pred, target):
    """Mean over labelled frames, averaging the classes with a nonempty union."""
    valid = (target == 0) | (target == 1)
    total = np.zeros(len(target))
    counts = np.zeros(len(target))
    for label in (0, 1):
        positive = (pred == label) & valid
        truth = target == label
        intersection = (positive & truth).sum((1, 2))
        union = (positive | truth).sum((1, 2))
        total += intersection / union.clip(1)
        counts += union > 0
    if not counts.any():
        raise ValueError("No labelled frames")
    return (total / counts.clip(1))[counts > 0].mean()


def load_split(root, split, rows, workers):
    """Cache half-resolution BEV projections in RAM for reuse across epochs."""
    x = np.empty((len(rows), 94, 63, 16), dtype="u1")
    y = None if split == "test" else np.empty((len(rows), 188, 126), dtype="u1")

    def load(i):
        x[i] = ipm_input(read_views(root, rows[i]))
        if y is not None:
            y[i] = read_grid(root, rows[i])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(load, range(len(rows))):
            pass
    return torch.from_numpy(x), None if y is None else torch.from_numpy(y)


def train(model, x, y, epochs, batch_size, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0001
    )
    model.train()
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(x)).split(batch_size):
            batch, target = x[ids].to(device), y[ids].to(device)
            if torch.rand(()) < 0.5:
                batch, target = batch.flip(2), target.flip(2)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(batch), target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        print(f"Epoch {epoch + 1}/{epochs}  loss {np.mean(losses):.5f}", flush=True)


def apply_ensemble(root, rows, prob, path):
    """Apply the optional C83 inputs from a single aligned NPZ.

    frame: header_ts, (N,). Each map below has shape (N, 188, 126).
    c71, c73, c75: bool masks. soft69: uint8 score on [0, 250].
    k70, known70, k68, known68: uint8 on [0, 126], 255 outside coverage.
    locked, special: bool flags (N,). head0..head3: fit_heads output.
    expert: texture regression coefficients, shape (137,).
    """
    with np.load(path, allow_pickle=False) as z:
        ids = np.array([int(row["header_ts"]) for row in rows])
        if not np.array_equal(z["frame"], ids):
            raise ValueError("Ensemble and CSV frame order differ")
        keys = ("c71", "c73", "c75", "soft69", "k70", "known70", "k68", "known68")
        arrays = [z[key] for key in keys]
        locked, special = z["locked"], z["special"]
        heads = [z[f"head{i}"] for i in range(4)]
        expert = z["expert"]
    if any(a.shape != prob.shape for a in arrays):
        raise ValueError("Inconsistent map shapes")
    if any(a.shape != ids.shape or a.dtype != np.bool_ for a in (locked, special)):
        raise ValueError("Expected one Boolean flag per frame")
    masks = arrays[:4]
    fields = arrays[4:]
    out = np.empty(prob.shape, dtype=bool)
    for i, row in enumerate(rows):
        features = texture(read_views(root, row))
        sample = Frame(
            *(a[i] for a in masks),
            tuple(a[i] for a in fields),
            features,
            prob[i],
            locked[i],
            special[i],
        )
        out[i] = refine(sample, heads, expert)
    return out


def check():
    """Exercise projection, one optimizer step, inference and the edit budget."""
    image = np.full((32, 64, 3), 100, dtype="u1")
    k = np.array([[32, 4, 0, 0], [16, 0, -4, 0], [1, 0, 0, 0]], dtype="f")
    views = [(image, k, np.eye(4))] * 4
    x = torch.from_numpy(ipm_input(views)[None])
    y = torch.zeros((1, 188, 126), dtype=torch.uint8)
    y[:, :30] = 1
    y[:, 100:] = 255
    net = Road()
    train(net, x, y, 1, 1, "cpu")
    p = predict(net.eval(), x)[0].numpy()
    mask = y[0].numpy() == 1
    zero = np.zeros(SHAPE, "u1")
    fields = (zero, np.full_like(zero, 126), zero, zero)
    frame = Frame(~mask, mask, mask.copy(), zero, fields, texture(views), p)
    g = moments(frame, y[0].numpy())
    out = refine(frame, fit_heads(g, g), None)
    if not np.array_equal(out, mask) or score(out[None], y.numpy()) != 1:
        raise RuntimeError("Synthetic map mismatch")
    heads = [np.zeros((2, width)) for width in (77, 142, 77, 142)]
    for head in heads:
        head[:, 0] = (0.3, -0.3)
    edited = refine(frame, heads, None)
    limit = int(mask.size * 0.0075)
    if (edited & ~mask).sum() != limit or (mask & ~edited).sum() != limit:
        raise RuntimeError("Incorrect per-class edit budget")
    print("OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "predict", "check"])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Parent of autonomy_yandex_dataset_*",
    )
    parser.add_argument("--weights", type=Path, default=Path("ipm.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--keep", type=Path, help="Optional Boolean .npy in train CSV order"
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--ensemble",
        type=Path,
        help="Optional C83 inputs for prediction. See apply_ensemble.",
    )
    parser.add_argument("--output", type=Path, help="Optional prediction file (.npz)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Standalone IPM probability threshold",
    )
    args = parser.parse_args()
    if (
        min(args.batch_size, args.epochs, args.workers) < 1
        or not 0 <= args.threshold <= 1
    ):
        parser.error("Invalid batch size, epochs, workers or threshold")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.workers)
    torch.manual_seed(4701)
    if args.action == "check":
        check()
        return
    if args.action == "train" and (args.output or args.ensemble):
        parser.error("--output and --ensemble are for predict")
    if args.action == "predict" and args.keep:
        parser.error("--keep is for train")
    model = Road().to(device=args.device, memory_format=torch.channels_last)
    if args.action == "train":
        rows = read_rows(args.root, "train")
        if args.keep:
            keep = np.load(args.keep, allow_pickle=False)
            if keep.dtype != np.bool_ or keep.shape != (len(rows),) or not keep.any():
                parser.error("Expected a nonempty Boolean training selection")
            rows = [row for row, take in zip(rows, keep) if take]
        x, y = load_split(args.root, "train", rows, args.workers)
        train(model, x, y, args.epochs, args.batch_size, args.device)
        torch.save(model.state_dict(), args.weights)
        return

    model.load_state_dict(
        torch.load(args.weights, map_location=args.device, weights_only=True)
    )
    model.eval()
    rows = read_rows(args.root, args.split)
    x, y = load_split(args.root, args.split, rows, args.workers)
    prob = torch.cat(
        [predict(model, b.to(args.device)).cpu() for b in x.split(args.batch_size)]
    ).numpy()
    if args.ensemble:
        mask = apply_ensemble(args.root, rows, prob, args.ensemble)
    else:
        mask = prob >= args.threshold * 255
    if y is not None:
        print(f"Frame mIoU {100 * score(mask, y.numpy()):.4f}")
    if args.output or args.split == "test":
        dest = args.output or Path("test.npz")
        np.savez_compressed(
            dest,
            frame=np.array([int(row["header_ts"]) for row in rows]),
            ipm=prob,
            grid=mask[:, None].astype("i4"),
        )


if __name__ == "__main__":
    main()
