"""Plot paired deltas from the archived validation counts and group intervals."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
splits = ["select", "calibrate", "audit", "overlap", "fresh", "all_val"]
fig, ax = plt.subplots(figsize=(10, 5.4))
ax.axvline(0, color="#415468", lw=1)
ax.axvline(
    0.3, color="#92703A", lw=1.2, ls="--", label="Full-validation release threshold"
)
for name, label, color, dy in [
    ("baseline_disagreement_full_452530", "45 / 25 / 30", "#226697", -0.12),
    ("validation_203050", "20 / 30 / 50", "#B03E34", 0.12),
]:
    report = json.loads((ROOT / "results" / f"{name}.json").read_text())
    for index, split in enumerate(splits):
        row = report["direct_comparison"][split]
        low, high = row["groups"]["paired_95"]
        y = index + dy
        ax.plot([100 * low, 100 * high], [y, y], color=color, lw=2)
        ax.scatter(
            100 * row["calibrated_delta"],
            y,
            color=color,
            s=48,
            label=label if index == 0 else None,
            zorder=3,
        )
ax.set_yticks(
    range(len(splits)),
    ["Selection", "Calibration", "Audit", "Overlap", "Fresh", "All validation"],
)
ax.invert_yaxis()
ax.set_xlabel("Change in occupied IoU (percentage points)")
ax.spines[:].set_visible(False)
ax.grid(axis="x", color="#DFE6EC")
ax.set_axisbelow(True)
ax.set_title(
    "Disagreement models vs. the reconstructed submission",
    loc="left",
    pad=18,
    weight="bold",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "validation.png", dpi=170, bbox_inches="tight")
