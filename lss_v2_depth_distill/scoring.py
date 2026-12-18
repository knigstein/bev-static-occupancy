import io
import zipfile

import numpy as np
import torch

from common import evaluation, model

X = model.row_centers().numpy()
ZONES = np.searchsorted([30, 60, 90, 120], X)


def counts(p, g, t):
    pred = p >= t
    return np.stack(
        [
            np.sum(a, axis=(0, 1, 3), dtype=np.int64)
            for a in (pred & (g == 1), pred & (g == 0), ~pred & (g == 1))
        ],
        1,
    )


def summary(rows):
    def calc(a):
        tp, fp, fn = map(int, a.sum(0))
        return dict(
            iou=tp / max(1, tp + fp + fn),
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            FP=fp,
            FN=fn,
            intersection=tp,
            union=tp + fp + fn,
            target=tp + fn,
            predicted=tp + fp,
        )

    return dict(
        global_stats=calc(rows),
        zones={f"{i * 30}-{i * 30 + 30}": calc(rows[ZONES == i]) for i in range(5)},
    )


@torch.inference_mode()
def score(net, loader, device, path=None, tta=False):
    net.eval()
    rows = np.zeros((188, 3), np.int64)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype="f4", shape=(len(loader.dataset), 1, 188, 126)
        )
    idx = 0
    for batch in loader:
        b = evaluation.move(batch, device)
        p = (
            (
                evaluation.probabilities(net, b, device)[1]
                if tta
                else evaluation.forward(net, b, device).sigmoid()
            )
            .cpu()
            .numpy()
        )
        if not np.isfinite(p).all():
            raise FloatingPointError("validation")
        if "grid" in batch:
            rows += counts(p, batch["grid"].numpy(), 0.365)
        if path:
            out[idx : idx + len(p)] = p
        idx += len(p)
    if path:
        out.flush()
    return summary(rows)


def blend(arrays, weights, logit=False):
    if min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError(weights)
    result = 0.0
    for a, w in zip(arrays, weights, strict=True):
        if not w:
            continue
        if logit:
            a = a.clip(1e-6, 1 - 1e-6)
            a = np.log(a / (1 - a))
        result = result + w * a
    return 1 / (1 + np.exp(-result)) if logit else result


def calibrate(p, g):
    # Exact counts on a .005 grid, with an optional smooth single slope.
    best = None
    for slope in (0, -0.025, 0.025):
        bias = np.array([-1, 0, 1])[ZONES.clip(max=2)] * slope
        scores = p - bias[:, None]
        ts = np.arange(100, 751, 5) / 1000

        def above(y):
            return np.bincount(
                np.searchsorted(ts, scores[g == y], side="right"), minlength=len(ts) + 1
            )[::-1].cumsum()[::-1][1:]

        tp, fp = above(1), above(0)
        ious = tp / np.maximum((g == 1).sum() + fp, 1)
        j = ious.argmax()
        candidate = (
            float(ious[j] - 0.0005 * abs(slope) / 0.025),
            float(ts[j]),
            slope,
            float(ious[j]),
        )
        if best is None or candidate[0] > best[0]:
            best = candidate
    return dict(score=best[0], threshold=best[1], slope=best[2], iou=best[3])


def cutoff(plan):
    return (
        plan["threshold"] + plan["slope"] * np.array([-1, 0, 1])[ZONES.clip(max=2)]
    )[:, None]


def submission(p, plan, ds, path):
    csv = (ds.path / "info.csv").read_bytes()
    names = evaluation.names(ds.info)
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("info.csv", csv)
        for a, name in zip(p, names, strict=True):
            buf = io.BytesIO()
            np.save(buf, (a >= cutoff(plan)).astype("i4"))
            z.writestr(name, buf.getvalue())
    result = evaluation.audit(tmp, csv, len(ds))
    tmp.replace(path)
    return result
