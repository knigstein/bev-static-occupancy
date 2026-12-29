"""Strong single-output baselines trained on the union of current and emerging positives."""

from common import W, get
from sweep import run
import numpy as np

if __name__ == "__main__":
    current = get("labels", "y")["y"]
    for name, target in [("combined", "future"), ("inclusive", "ahead")]:
        y = current | get(target, "y")["y"]
        np.savez(W / (name + ".npz"), y=y)
        run(models=["G", "H"], tasks=[name])
