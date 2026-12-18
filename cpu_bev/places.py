"""Training-free ORB place retrieval and independent calibrated visual checks."""

from functools import lru_cache

import cv2
import numpy as np

from .data import ROOT, gt
from .geometry import acceptable, register

MIDDLE = "/camera/inner/frontal/middle"
SIDES = ("/side/left/forward", "/side/right/forward")
# Fixed projections, independent of data. A descriptor votes through 8 tables.
BITS = np.stack(
    [np.random.default_rng(i).choice(256, 20, replace=False) for i in range(8)]
)


def image(row, cam):
    im = cv2.imread(str(ROOT / row[cam]), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(row[cam])
    return im


def hashes(row):
    im = image(row, MIDDLE)
    im = cv2.resize(
        im, (768, round(im.shape[0] * 768 / im.shape[1])), interpolation=cv2.INTER_AREA
    )
    _, desc = cv2.ORB_create(nfeatures=420, fastThreshold=12).detectAndCompute(
        im[: int(len(im) * 0.76)], None
    )
    if desc is None:
        return np.empty((0, 8), np.int64)
    bits = np.unpackbits(desc, axis=1)[:, BITS]
    return (bits @ (1 << np.arange(20))) + (np.arange(8) << 20)


def build_index(train):
    # Each key stores the image ID in its low bits. Sorted array = inverted index.
    entries = [np.unique(hashes(r)) * len(train) + i for i, r in enumerate(train)]
    keys = np.concatenate(entries)
    keys.sort()
    return keys


def shortlist(keys, n, query, top=8):
    h = hashes(query).ravel()
    lo, hi = keys.searchsorted(h * n), keys.searchsorted((h + 1) * n)
    count = hi - lo
    count[count > max(5, n // 200)] = 0  # sky, bonnet, common windows, road stripes
    indices = np.repeat(lo - (count.cumsum() - count), count) + np.arange(count.sum())
    frame = keys[indices] % n
    # One vote per query feature per reference image, even on hash collisions.
    votes = np.unique(np.repeat(np.arange(len(h)) // 8, count) * n + frame)
    scores = np.bincount(votes % n, minlength=n)
    return [int(i) for i in np.argsort(-scores)[:top] if scores[i] >= 6]


def raw_sift(path):
    im = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    kp, desc = cv2.SIFT_create(
        nfeatures=1100, contrastThreshold=0.025
    ).detectAndCompute(im[: int(len(im) * 0.80)], None)
    if desc is None:
        return np.empty((0, 2)), np.empty((0, 128), "u1")
    return np.array([k.pt for k in kp]), desc.astype("u1")


def root_sift(raw):
    pts, desc = raw
    desc = desc.astype("f4")
    return pts, np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-8))


@lru_cache(maxsize=180)
def descriptors(path):
    return root_sift(raw_sift(path))


def matches(q, r, cam):
    return match_arrays(descriptors(q[cam]), descriptors(r[cam]))


def match_arrays(left, right, screen=False):
    qa, a = left
    rb, b = right
    if screen and min(len(a), len(b)) >= 8:
        # Reject only pairs that cannot have eight ratio-test hits. Recheck
        # all plausible pairs with the original matcher and exact distances.
        d = cv2.gemm(a, b, -2.0, None, 0, flags=cv2.GEMM_2_T)
        d += np.sum(b * b, axis=1)[None, :]
        ix = np.arange(len(a))
        j = d.argmin(1)
        norm = np.sum(a * a, axis=1)
        first = d[ix, j] + norm
        d[ix, j] = np.inf
        second = d.min(1) + norm
        if np.count_nonzero(first <= 0.76**2 * second + 1e-4) < 8:
            return qa[:0], rb[:0]
    if min(len(a), len(b)) < 2:
        return qa[:0], rb[:0]
    engine = cv2.BFMatcher(cv2.NORM_L2)
    pairs = [
        (m.queryIdx, m.trainIdx)
        for m, s in engine.knnMatch(a, b, k=2)
        if m.distance < 0.76 * s.distance
    ]
    if len(pairs) < 8:
        return qa[:0], rb[:0]
    reverse = engine.match(b[[j for _, j in pairs]], a)
    good = [(i, j) for (i, j), rev in zip(pairs, reverse) if rev.trainIdx == i]
    if len(good) < 8:
        return qa[:0], rb[:0]
    i, j = np.array(good).T
    x, y = qa[i], rb[j]
    if min(len(np.unique(a, axis=0)) for a in (x, y)) < 8:
        return x[:0], y[:0]
    try:
        _, mask = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 2.0, 0.999, 2000)
    except cv2.error as exc:
        # OpenCV 5 USAC can raise on degenerate correspondences.
        if "!model.empty()" not in str(exc):
            raise
        return x[:0], y[:0]
    if mask is None:
        return x[:0], y[:0]
    return x[mask.ravel() > 0], y[mask.ravel() > 0]


def rays(row, cam, uv):
    k = np.load(ROOT / row[cam + "/intrinsic_params"])[:3, :3]
    t = np.linalg.inv(np.load(ROOT / row[cam + "/car_to_cam"]))
    ray = np.column_stack([uv, np.ones(len(uv))]) @ (t[:3, :3] @ np.linalg.inv(k)).T
    return t[:3, 3], ray / np.linalg.norm(ray, axis=1, keepdims=True)


def verify(q, r, cam, xy, pose):
    """Count distinct image regions consistent with the BEV translation and yaw."""
    x, y = xy
    if len(x) < 8:
        return 0
    o, a = rays(q, cam, x)
    u, b = rays(r, cam, y)
    rot = np.eye(3)
    rot[:2, :2] = pose.matrix()[:2, :2]
    d = rot @ u + [pose.x, pose.y, 0.0] - o
    b = b @ rot.T
    # Closest points on both sight lines, keeping only positive depths.
    ab = (a * b).sum(1)
    scale = np.maximum(1 - ab**2, 1e-9)
    ta = (a @ d - ab * (b @ d)) / scale
    tb = (ab * (a @ d) - b @ d) / scale
    err = np.linalg.norm(a * ta[:, None] - b * tb[:, None] - d, axis=1)
    near = (np.linalg.norm(d) < 1.2) & (ab > np.cos(0.035))
    good = near | (
        (ta > 2) & (tb > 2) & (ta < 220) & (err < 0.30 + 0.025 * np.minimum(ta, tb))
    )
    return len(np.unique(x[good] // 64, axis=0))


def retrieve(train, keys, row, pred):
    """Use at most one reference, and only train labels. Never accept by BEV alone."""
    choices = []
    for j in shortlist(keys, len(train), row):
        ref = train[j]
        mid = matches(row, ref, MIDDLE)
        if len(mid[0]) < 16:
            continue
        source = gt(ref)
        h = register(pred, source)
        if not acceptable(h, False):
            continue
        support = verify(row, ref, MIDDLE, mid, h)
        if support < 8:
            continue
        side = max(verify(row, ref, c, matches(row, ref, c), h) for c in SIDES)
        if side >= 5:
            choices.append((support + side, j, h, source))
    return max(choices, key=lambda x: x[0], default=None)
