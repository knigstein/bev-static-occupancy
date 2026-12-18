"""Cross-ride localization using a fourth camera and neighboring train frames."""

from concurrent.futures import ThreadPoolExecutor
import json
import cv2
import numpy as np
from .places import MIDDLE, SIDES, matches, rays
from .align import load_candidates, choose, pick
from .geometry import register
from .data import gt, rows
from .research import inputs, places
from .followup import BASE, SEEDS, OUT, compose, measure, uncertainty

FAR = "/camera/inner/frontal/far"


def bundle(q, r, cam, x, y):
    if len(x) < 8:
        return None
    x, y = np.array(x), np.array(y)
    ix = np.unique(x // 32, axis=0, return_index=True)[1]
    o, a = rays(q, cam, x[ix])
    u, b = rays(r, cam, y[ix])
    return np.column_stack(
        (np.tile(o, (len(a), 1)), a, np.tile(u, (len(b), 1)), b)
    ).astype("f4")


def find():
    tr, v = rows("train"), rows("val")
    old = load_candidates()
    todo = [(i, a) for i, g in old.items() for a in g if a["n"] >= 10]

    def process(pair):
        i, a = pair
        j = a["j"]
        q, r = v[i], tr[j]
        xy = a.get("xy")
        if not xy:
            xy = [matches(q, r, cam) for cam in (MIDDLE, *SIDES)]
        far = matches(q, r, FAR)
        bs = [bundle(q, r, c, *p) for c, p in zip((MIDDLE, *SIDES, FAR), [*xy, far])]
        counts = [0 if b is None else len(b) for b in bs]
        return dict(
            i=i,
            j=j,
            n=a["n"],
            support=counts,
            bundle=np.vstack([b for b in bs if b is not None]).tolist(),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        items = []
        for k, item in enumerate(pool.map(process, todo)):
            items.append(item)
            if k % 60 == 0:
                print(k, flush=True)
    (OUT / "revisit_pairs.json").write_text(json.dumps(items))


def neighbors(tr, v):
    from .data import adjacent

    known = load_candidates()
    pairs = adjacent(tr, range(len(tr)), 20)
    adj = pairs + [(dt, j, i) for dt, i, j in pairs]
    todo = sorted(
        {
            (i, k)
            for i, g in known.items()
            for r in g
            if r["n"] >= 14
            for _, j, k in adj
            if j == r["j"] and k not in {x["j"] for x in g}
        }
    )
    result = []
    for i, j in todo:
        q, r = v[i], tr[j]
        bs = [bundle(q, r, c, *matches(q, r, c)) for c in (MIDDLE, *SIDES, FAR)]
        counts = [0 if b is None else len(b) for b in bs]
        if sum(counts) < 16:
            continue
        result.append(
            dict(
                i=i,
                j=j,
                n=counts[0],
                support=counts,
                bundle=np.vstack([b for b in bs if b is not None]).tolist(),
            )
        )
    print("neighbors", len(todo), len(result))
    return result


def evaluate():
    tr, v, _, ids, d, _, _, h, t = inputs()
    p = {i: d[i] for i in ids}
    old, _ = json.loads((OUT / "research_cache.json").read_text())
    items = json.loads((OUT / "revisit_pairs.json").read_text()) + neighbors(tr, v)

    def align(item):
        i, j = item["i"], item["j"]
        b = np.array(item["bundle"], dtype="f4").T
        if len(b.T) < 12:
            return None
        r = register(p[i], gt(tr[j]), rerank=lambda s: choose(s, b, item["n"]))
        if r:
            return dict(
                i=i,
                j=j,
                far=item["support"][3],
                views=sum(k >= 6 for k in item["support"]),
                **r,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        logs = [r for r in pool.map(align, items) if r]
    (OUT / "revisit_poses.json").write_text(json.dumps(logs))
    compare(logs, old, tr, v, ids, p, h, t)


def compare(logs, old, tr, v, ids, p, h, t):
    truth = {i: gt(v[i]) for i in ids}
    a = np.mean([np.load(OUT / f"priority_{BASE}_{s}.npy") for s in SEEDS], axis=0)
    base = compose(p, dict(zip(ids, a)), t, tr, {})
    ref, n = places(base, tr, old, "relax")
    control = measure(compose(p, h, t, tr, pick(old)), truth, ids, 0.385)["iou"]
    report = {}

    def score(name, records):
        q, n = places(base, tr, records, "relax")
        m = measure(q, truth, ids, 0.385)
        m.update(
            frames=n,
            delta=m["iou"] - control,
            vs_previous=m["iou"] - measure(ref, truth, ids, 0.385)["iou"],
            **uncertainty(v, ref, q, truth, ids, 0.385, 0.385),
        )
        print(name, n, m["iou"], m["vs_previous"])
        report[name] = m

    orig = {(r["i"], r["j"]) for r in old}
    four = [r for r in logs if (r["i"], r["j"]) in orig]
    extra = [r for r in logs if (r["i"], r["j"]) not in orig and r["views"] >= 2]
    score("control", old)
    score("four", four)
    score("additional", old + extra)
    score("four_extra", four + extra)
    score("confirmed", [r for r in logs if r["views"] >= 2 and r["far"] >= 6])
    score("no_transfer", [])
    (OUT / "revisit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if not (OUT / "revisit_pairs.json").exists():
        find()
    evaluate()
