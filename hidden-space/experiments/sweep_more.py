"""Does first occurrence matter given the same future horizon and support rule?"""

import numpy as np
from common import get, W
from sweep import run

if __name__ == "__main__":
    # New occupancy at the cell level, no first-ID information.
    diff = get("ahead", "y")["y"] & ~get("labels", "y")["y"]
    np.savez(W / "enter.npz", y=diff)
    for key in ("ahead", "ahead2", "first2", "enter"):
        run(models=["G", "H", "Simple"], tasks=[key])
