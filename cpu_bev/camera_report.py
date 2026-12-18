"""Break down proxy camera priority changes by forward range and visibility."""

import json
import numpy as np
from .priority import camera, inputs, compose, places, OUT, gt, DX
from .run import counts, iou


def report(seeds):
    tr, v, _, ids, d, _, _, _, t = inputs()
    logs, _ = json.loads((OUT / "research_cache.json").read_text())
    p = {i: d[i] for i in ids}

    def pred(mode):
        a = np.mean([np.load(OUT / f"priority_{mode}_{s}.npy") for s in seeds], axis=0)
        base = compose(p, dict(zip(ids, a)), t, tr, {})
        return places(base, tr, logs, "relax")[0]

    models = {mode: pred(mode) for mode in ["ray", "cam", "camfar"]}
    totals = {}
    for i in ids:
        truth = gt(v[i])
        m = truth != 255
        x = (np.where(m)[0] + 0.5) * DX
        auto = camera(v[i], m)[:, 0]
        far = camera(v[i], m, True)[:, 0]
        slices = {
            "all": x >= 0,
            "near": x < 30,
            "mid": (x >= 30) & (x < 60),
            "long": x >= 60,
            "far_visible": far == 1,
            "far_unavailable": far != 1,
            "priority_changed": far != auto,
        }
        for name, sel in slices.items():
            r = totals.setdefault(
                name,
                {
                    "known": 0,
                    "far_selected": 0,
                    **{k: np.zeros(3, dtype="i8") for k in models},
                },
            )
            r["known"] += int(sel.sum())
            r["far_selected"] += int((sel & (far == 1)).sum())
            for k, q in models.items():
                r[k] += counts(q[i][m][sel], truth[m][sel], 0.385)
    for name, r in totals.items():
        for k in models:
            r[k] = iou(r[k])
        print(name, r)
    (OUT / "camera_ranges.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    report([452530, 7, 97, 2026])
