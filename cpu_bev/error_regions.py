"""Post-hoc diagnostics only. Ground truth regions never enter model features."""

import json

import numpy as np
from .followup import inputs, BASE, SEEDS, OUT, compose, places, gt
from .run import counts


def regions(a):
    valid = a != 255
    patch = np.lib.stride_tricks.sliding_window_view(
        np.pad(a, 1, constant_values=255), (3, 3)
    )
    neighbor = (patch != 255).sum((-2, -1)) - valid
    mixed = (patch == 0).any((-2, -1)) & (patch == 1).any((-2, -1))
    return {
        "boundary": valid & mixed,
        "sparse": valid & ~mixed & (neighbor < 4),
        "homogeneous": valid & ~mixed & (neighbor >= 4),
    }


def main():
    tr, v, _, ids, d, *_, t = inputs()
    p = {i: d[i] for i in ids}
    logs, _ = json.loads((OUT / "research_cache.json").read_text())
    h = dict(
        zip(
            ids,
            np.mean([np.load(OUT / f"priority_{BASE}_{s}.npy") for s in SEEDS], axis=0),
        )
    )
    q = places(compose(p, h, t, tr, {}), tr, logs, "relax")[0]
    totals = {}
    for i in ids:
        a = gt(v[i])
        for k, m in regions(a).items():
            totals.setdefault(k, np.zeros(4, "i8"))
            totals[k] += np.array([m.sum(), *counts(q[i][m], a[m], 0.385)])
    report = {
        k: dict(zip(["known", "tp", "fp", "fn"], a.tolist())) for k, a in totals.items()
    }
    print(report)
    (OUT / "error_regions.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
