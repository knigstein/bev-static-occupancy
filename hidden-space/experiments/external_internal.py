"""Compare transfer representation on nuScenes before interpreting dataset differences."""

import numpy as np
from common import W, get, folds
from fit import estimate
from external import DIMS
from external_eval import evaluate


def run():
    data = get("ext_nu")
    g = get("tracks", "city", "logs")
    city = dict(zip(g["logs"], g["city"]))
    fold = folds(data["logs"], np.array([city[k] for k in data["logs"]]))
    x = np.load(W / "ext_nu_x.npy", mmap_mode="r")
    negative = np.random.default_rng(3121).integers(12, size=data["y"].shape) == 0
    output = {}
    for key, col in DIMS.items():
        y = data["all_y" if key == "any" else "y"]
        scores = np.full(y.shape, -np.inf, "f")
        alt = scores.copy()
        for k in range(5):
            use = (fold != k)[:, None] & data["available"] & (y | negative)
            evaluate_here = (fold == k)[:, None] & data["available"]
            model = estimate().fit(x[:, :, :col][use], y[use])
            z = x[:, :, :col][evaluate_here]
            scores[evaluate_here] = model.predict_proba(z)[:, 1]
            if key == "motion":
                z[:, -4:] = 0
                alt[evaluate_here] = model.predict_proba(z)[:, 1]
                output["neutral"] = alt
            print(key, k, flush=True)
        assert np.isfinite(scores[data["available"]]).all()
        output[key] = scores
    np.savez(W / "ext_scores_nu.npz", **output)
    evaluate("nu")


if __name__ == "__main__":
    run()
