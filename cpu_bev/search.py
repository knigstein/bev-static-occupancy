"""CPU visual retrieval. Cache image correspondences separately from predicted maps."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from .data import rows, roles, ROOT, proxy, gt
from .places import hashes, matches, shortlist, MIDDLE, SIDES, verify
from .geometry import register, acceptable, fuse
from .run import compare, uncertainty

OUT = ROOT / "cpu_bev" / "results"


def discover(train, info, ids, pool, by_image=None):
    tic = time.monotonic()

    def key(i):
        return np.unique(hashes(train[i])) * len(train) + i

    if by_image is None:
        entries = []
        for i, k in enumerate(pool.map(key, range(len(train)))):
            entries.append(k)
            if i % 500 == 499:
                print("Index", i + 1, round(time.monotonic() - tic, 1), flush=True)
        keys = np.concatenate(entries)
        del entries
        keys.sort()

    def candidates(i):
        out = []
        for j in (
            shortlist(keys, len(train), info[i]) if by_image is None else by_image[i]
        ):
            mid = matches(info[i], train[j], MIDDLE)
            n = len(mid[0])
            item = dict(j=j, n=n)
            if n >= 12:
                all_matches = [mid] + [matches(info[i], train[j], cam) for cam in SIDES]
                item["xy"] = [[x.tolist(), y.tolist()] for x, y in all_matches]
            out.append(item)
        return i, out

    results = {}
    for i, items in pool.map(candidates, ids):
        results[i] = items
        if len(results) % 20 == 0:
            print(
                "queries",
                len(results),
                "with 16+ inliers",
                sum(any(k["n"] >= 16 for k in v) for v in results.values()),
                round(time.monotonic() - tic, 1),
                flush=True,
            )
    return results


def check_candidates(train, info, p, results):
    logs = []
    selections = {}
    for i, items in results.items():
        choices = []
        for item in items:
            j = item["j"]
            if "xy" not in item:
                continue
            src = gt(train[j])
            h = register(p[i], src)
            if h is None:
                continue
            counts = [
                verify(info[i], train[j], c, (np.array(x), np.array(y)), h)
                for c, (x, y) in zip([MIDDLE, *SIDES], item["xy"])
            ]
            ok = (
                item["n"] >= 16
                and acceptable(h, False)
                and counts[0] >= 8
                and max(counts[1:]) >= 5
            )
            logs.append(
                dict(i=i, j=j, n=item["n"], pose=vars(h), support=counts, accepted=ok)
            )
            if ok:
                choices.append((counts[0] + max(counts[1:]), src, h))
        if choices:
            _, src, h = max(choices, key=lambda t: t[0])
            selections[i] = (src, h, False)
    return selections, logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-dir", type=Path, required=True)
    parser.add_argument("--visual", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    train, v = rows("train"), rows("val")
    ids = [i for i, r in enumerate(roles(train, v)) if r == "select"]
    p = proxy(args.proxy_dir, v, ids)
    path = OUT / ("matches_visual.json" if args.visual else "matches.json")
    by_image = None
    if args.visual:
        feat = np.load(OUT / "visual_select.npz")
        assert np.array_equal(feat["ids"], ids)
        scores = feat["sims"].mean(0)
        old = json.loads((OUT / "matches.json").read_text())
        by_image = {
            i: [
                int(j)
                for j in np.argsort(-sim)[:10]
                if j not in {k["j"] for k in old[str(i)]}
            ]
            for i, sim in zip(ids, scores)
        }
    if path.exists():
        results = {int(k): v for k, v in json.loads(path.read_text()).items()}
        assert sorted(results) == ids
    else:
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = discover(train, v, ids, pool, by_image)
        path.write_text(json.dumps(results))
    if args.visual:
        for i, old_items in json.loads((OUT / "matches.json").read_text()).items():
            results[int(i)].extend(old_items)
    selections, logs = check_candidates(train, v, p, results)
    pred = {i: fuse(p[i], [selections[i]]) if i in selections else p[i] for i in ids}
    truth = {i: gt(v[i]) for i in ids}
    data = dict(
        model="65/35",
        scope="select",
        stats=compare(p, pred, truth, ids, 0.365),
        uncertainty=uncertainty(v, p, pred, truth, ids, 0.365),
    )
    print(data)
    (OUT / ("places_visual.json" if args.visual else "places.json")).write_text(
        json.dumps(dict(**data, registrations=logs), indent=2)
    )


if __name__ == "__main__":
    main()
