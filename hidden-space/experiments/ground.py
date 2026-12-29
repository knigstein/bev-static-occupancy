"""Next archived scan. Low surface returns are an acquisition proxy, not a free-space label."""

import sys
import numpy as np
import pandas as pd
from common import W, OUT, get, counts, bundle, T
from features import project, scan, coverage
from fit import arr
from uncover import POINT, vehicles
from visibility import motion
from rays import intersect
from score import weights


def build():
    s, g, j, qi = bundle()
    use = arr("available")
    sight = arr("sight")
    n = len(qi)
    take = np.zeros((n, 3, T), bool)
    low = np.zeros((n, T), int)
    high = low.copy()
    crop = np.zeros_like(low, bool)
    tau = np.zeros(n)
    for f, i in enumerate(qi):
        k = j[i]
        assert s["scene"][i + 1] == s["scene"][i]
        tau[f] = (s["step"][i + 1] - s["step"][i]) * 0.5
        b, _, v, a = motion(g, k, select=vehicles)
        origin = g["origin"][k]
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][k - 2]
        dt = (g["time"][k] - g["time"][k - 2]) * 1e-6
        old = g["origin"][k - 2] @ m[:3, :3].T + m[:3, 3]
        pos = origin.copy()
        pos[:2] += (origin[:2] - old[:2]) * tau[f] / dt
        for r, shift in enumerate((0, v * tau[f], v * tau[f] + 0.5 * a * tau[f] ** 2)):
            boxes = b.copy()
            boxes[:, 3:5] += shift
            take[f, r] = ~intersect(pos, POINT, boxes).any(0)
        if tau[f] == 1:
            assert np.array_equal(take[f, 0], sight[f, :, 4] == 0)
            assert np.array_equal(take[f, 1], sight[f, :, 6] == 0)
        # Used only in scoring. The sampling policy above sees no future points or poses.
        m = np.linalg.inv(g["pose"][k]) @ g["pose"][j[i + 1]]
        h, near_ground, _ = scan(s, i + 1)
        crop[f] = coverage(m)
        low[f] = counts(project(near_ground, m))
        high[f] = counts(project(h, m))
    pool = use & (sight[:, :, 0] > 0) & (arr("S")[:, :, 12] == 0)
    h = arr("H")
    unseen = arr("crop") & ~arr("past") & (h[:, :, 1] == 0) & (h[:, :, 15] == 0)
    np.savez(
        W / "ground.npz",
        pool=pool,
        take=take,
        tau=tau,
        low=low,
        high=high,
        crop=crop,
        unseen=unseen,
    )
    print(
        "Eligible",
        pool.sum(),
        "outside future archive",
        (pool & ~crop).sum(),
        flush=True,
    )


def summarize():
    d = get("frames")
    z = get("ground")
    tau = z["tau"]
    logs, idx, code = np.unique(d["logs"], return_index=True, return_inverse=True)
    city = np.where(d["city"][idx] == "boston-seaport", "boston", "singapore")
    w = weights(tuple(city))
    ties = np.random.default_rng(107).random(z["pool"].shape)
    rows = []
    detail = []

    def count(x):
        return np.bincount(code, weights=x, minlength=len(city))

    labels = dict(low1=z["low"] > 0, low3=z["low"] >= 3, high1=z["high"] > 0)
    # Same seed and same per-frame budget. Also integrate ties exactly.
    for group, frame in [
        ("short", tau <= 1.5),
        ("one", tau == 1),
        ("half", tau == 1.5),
        ("long", tau == 2.5),
        ("unseen", (tau <= 1.5)),
    ]:
        mask = z["pool"] & frame[:, None]
        if group == "unseen":
            mask = mask & z["unseen"]
        slots = np.minimum(mask.sum(1), 10)
        take = dict(zip(("ego", "speed", "accel"), z["take"].transpose(1, 0, 2) & mask))
        for lhs, rhs in [("speed", "ego"), ("accel", "speed")]:
            same = np.minimum(10, np.minimum(take[lhs].sum(1), take[rhs].sum(1)))
            picks = {}
            for name in [lhs, rhs]:
                v = take[name]
                n = v.sum(1)
                closed = mask & ~v
                expected = v * (same / np.maximum(n, 1))[:, None]
                bonus = np.maximum(slots - n, 0)
                forced = (
                    v * (np.minimum(slots, n) / np.maximum(n, 1))[:, None]
                    + closed * (bonus / np.maximum(closed.sum(1), 1))[:, None]
                )
                ranks = np.where(v, ties, 2).argsort(1).argsort(1)
                chosen = ranks < same[:, None]
                picks[name] = dict(
                    raw=v, matched=chosen, expected=expected, fill=forced
                )
                assert np.allclose(forced.sum(1), slots)
                assert np.allclose(expected.sum(1), same)
                assert np.allclose(chosen.sum(1), same)
                assert not np.any(chosen & ~v)
            for policy in picks[lhs]:
                x, y = picks[lhs][policy], picks[rhs][policy]
                if ((x + y) > 0)[~z["crop"]].any():
                    raise ValueError("selection outside archive")
                nx, ny = count(x.sum(1)), count(y.sum(1))
                for endpoint, label in labels.items():
                    a, b = count((x * label).sum(1)), count((y * label).sum(1))
                    boot = 100 * ((w @ a) / (w @ nx) - (w @ b) / (w @ ny))
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    meta = dict(
                        group=group,
                        policy=policy,
                        endpoint=endpoint,
                        model=lhs,
                        ref=rhs,
                    )
                    rows.append(
                        dict(
                            **meta,
                            frames=frame.sum(),
                            eligible=mask.any(1).sum(),
                            common=(same > 0).sum(),
                            n=mask.sum(),
                            positives=(label & mask).sum(),
                            checks=nx.sum(),
                            ref_checks=ny.sum(),
                            hits=a.sum(),
                            ref_hits=b.sum(),
                            pct=100 * a.sum() / nx.sum(),
                            ref_pct=100 * b.sum() / ny.sum(),
                            delta=100 * (a.sum() / nx.sum() - b.sum() / ny.sum()),
                            lo=lo,
                            hi=hi,
                        )
                    )
                    for j, c in enumerate(city):
                        detail.append(
                            dict(
                                **meta,
                                log=j,
                                city=c,
                                checks=nx[j],
                                ref_checks=ny[j],
                                hits=a[j],
                                ref_hits=b[j],
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "ground.csv", index=False, float_format="%.8f")
    pd.DataFrame(detail).to_csv(
        OUT / "ground_logs.csv", index=False, float_format="%.10f"
    )
    print(
        out.query("group=='short' and endpoint=='low1'").round(3).to_string(index=False)
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"compute": build, "score": summarize}[arg]()
