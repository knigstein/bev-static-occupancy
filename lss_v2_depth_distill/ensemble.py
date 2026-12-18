"""Calibrate once, freeze model fingerprints, evaluate audit once, then stream test."""

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

from common import OUT, ROOT, data, digest, read, roles, write
from prepare import G, space
from scoring import blend, calibrate, counts, cutoff, score, submission, summary
from student import Student
from train_ud import loader, restore


def fingerprint(p):
    import hashlib

    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def network(path):
    s = restore(path)
    if path.parent.name == "lss_v2_fb" and path.parent.parent == OUT.parent:
        # Only the existing local Kaggle implementation with the same four-input contract.
        src = path.parent / "model.py"
        spec = importlib.util.spec_from_file_location("legacy_fb", src)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["legacy_fb"] = mod
        spec.loader.exec_module(mod)
        for cls in ("LSSv2", "LSSv2FB", "LSSv2FBDC", "LSSv2FB_DC"):
            if hasattr(mod, cls):
                net = getattr(mod, cls)(pretrained=False)
                break
        else:
            raise ValueError("unknown FB implementation")
    else:
        net = Student(s.get("config", {}))
    net.load_state_dict(s["model"])
    return net


def candidates():
    paths = []
    for n in read(OUT / "finalists.json"):
        folder = OUT / n
        if (
            read(folder / "metrics.json")["epoch"]
            < read(folder / "config.yaml")["epochs"]
        ):
            raise RuntimeError("incomplete final training")
        paths.append(str(folder / "best.pt"))
    info = read(OUT / "discovery.json")
    for folder in ("lss_v2", "lss_v2_fb", "lss_v2_bda"):
        for p, record in info["inventory"].items():
            if (
                Path(p).parent.name == folder
                and record.get("eligible")
                and (folder == "lss_v2_fb" or record.get("compatible"))
            ):
                paths.append(p)
                break
    return paths


def predictions(paths, split):
    temp = Path("/kaggle/temp") if split == "test" else OUT
    temp.mkdir(parents=True, exist_ok=True)
    space(temp, int((0.3 + 0.18 * len(paths)) * G) if split == "test" else int(0.3 * G))
    ds = data.Frames(ROOT, "test" if split == "test" else "val")
    indices = (
        np.arange(len(ds))
        if split == "test"
        else np.flatnonzero(roles(data.Frames(ROOT, "train").info, ds.info) == split)
    )
    subset = torch.utils.data.Subset(ds, indices.tolist())
    arrays = {}
    for name in paths:
        p = Path(name)
        target = (
            (temp / OUT.name if split == "test" else OUT)
            / "predictions"
            / split
            / (digest(name.encode()) + ".npy")
        )
        try:
            net = network(p).cuda()
            score(
                net,
                loader(subset, dict(batch=1, workers=1)),
                torch.device("cuda"),
                target,
                True,
            )
            del net
            arrays[name] = np.load(target, mmap_mode="r")
        except (
            ValueError,
            TypeError,
            RuntimeError,
            ImportError,
            FileNotFoundError,
        ) as e:
            if split != "calibrate" or p.parent.name != "lss_v2_fb":
                raise
            write(OUT / "fb_skipped.json", dict(reason=str(e)[:500]))
    gt = None
    if split != "test":
        gt = np.stack(
            [
                np.load(ds._file(ds.info.iloc[i], "gt_occupancy_grid")).reshape(
                    1, 188, 126
                )
                for i in indices
            ]
        )
    return ds, arrays, gt


def optimize(arrays, gt):
    names = list(arrays)

    def search(subset):
        preds = [arrays[k] for k in subset]
        # Greedy convex updates, small budget irrespective of model count.
        best = None
        for logit in [False, True]:
            weights = np.eye(len(preds))
            if len(preds) == 4:
                weights = np.vstack([weights, [0.45, 0.2, 0.1, 0.25]])
            if len(preds) == 2:
                weights = np.vstack([weights, [0.65, 0.35]])

            def trial(w):
                w = [float(x) for x in w]
                plan = calibrate(blend(preds, w, logit), gt)
                return dict(plan, paths=subset, weights=w, logit=logit)

            current = max(map(trial, weights), key=lambda p: p["score"])
            for alpha in (0.35, 0.2, 0.1):
                proposals = [
                    trial((1 - alpha) * np.array(current["weights"]) + alpha * v)
                    for v in np.eye(len(preds))
                ]
                current = max([current, *proposals], key=lambda p: p["score"])
            if best is None or current["score"] > best["score"]:
                best = current
        return best

    reference = search(names[:1] + names[2:])
    full = search(names)
    return dict(
        reference=reference,
        candidate=full if full["score"] > reference["score"] else reference,
    )


def diagnostics(arrays, g):
    report = {}
    for a, b in itertools.combinations(arrays, 2):
        valid = g != 255
        x, y = [(arrays[n] >= 0.365) != g for n in (a, b)]
        report[a + " vs " + b] = dict(
            disagreement=int(((x != y) & valid).sum()),
            both_wrong=int((x & y & valid).sum()),
            corrected_by_second=int((x & ~y & valid).sum()),
            lost_by_second=int((~x & y & valid).sum()),
            valid=int(valid.sum()),
        )
    return report


def combine(arrays, plan):
    keys = plan["paths"]
    n = len(arrays[keys[0]])
    for i in range(0, n, 8):
        yield from blend(
            [arrays[k][i : i + 8] for k in keys], plan["weights"], plan["logit"]
        )


def finish(action):
    frozen = OUT / "ensemble_config.json"
    audit = OUT / "audit.json"
    if action == "ensemble" and not frozen.exists():
        _, a, g = predictions(candidates(), "calibrate")
        plans = optimize(a, g)
        write(OUT / "calibration.json", dict(plans=plans, errors=diagnostics(a, g)))
        write(frozen, dict(plans=plans, sha={p: fingerprint(Path(p)) for p in a}))
    state = read(frozen)
    for p, h in state["sha"].items():
        if fingerprint(Path(p)) != h:
            raise RuntimeError("frozen model changed")
    if action == "ensemble":
        if not audit.exists():
            _, a, g = predictions(state["sha"], "audit")
            report = {
                key: summary(counts(np.stack(list(combine(a, plan))), g, cutoff(plan)))
                for key, plan in state["plans"].items()
            }
            report["errors"] = diagnostics(a, g)
            report["delta"] = (
                report["candidate"]["global_stats"]["iou"]
                - report["reference"]["global_stats"]["iou"]
            )
            write(audit, report)
        print(read(audit))
    else:
        # Predeclared adoption gate, no threshold or weight refitting on audit.
        key = "candidate" if read(audit)["delta"] > 0 else "reference"
        plan = state["plans"][key]
        dest = OUT / "submission.zip"
        if dest.exists():
            from common import evaluation

            ds = data.Frames(ROOT, "test")
            print(evaluation.audit(dest, (ds.path / "info.csv").read_bytes(), 2000))
            return
        active = [(k, w) for k, w in zip(plan["paths"], plan["weights"]) if w > 0]
        plan = dict(plan, paths=[k for k, _ in active], weights=[w for _, w in active])
        ds, a, _ = predictions(plan["paths"], "test")
        result = submission(combine(a, plan), plan, ds, dest)
        write(OUT / "submission.json", dict(selected=key, **result))
        print(dest, result)
