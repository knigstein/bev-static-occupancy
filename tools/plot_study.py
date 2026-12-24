"""Render the README figure from the same aggregate ledger as the checks."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from verify_study import REPORT, verify

INK = "#162C40"
MUTED = "#50677A"
TEAL = "#00786F"
BLUE = "#3659AD"
GRID = "#DBE4E9"


def render():
    data = json.loads(REPORT.read_text())
    delta = verify(data)
    records = [r for r in data["releases"] if r["public"] is not None]
    steps = data["ordered_steps"]
    fig = plt.figure(figsize=(13.6, 5.1), facecolor="white")
    left = fig.add_axes([0.061, 0.19, 0.397, 0.58])
    right = fig.add_axes([0.621, 0.19, 0.302, 0.58])
    for x, tag, title in [
        (0.036, "01    PLATFORM", "Recorded scores"),
        (0.544, "02    VALIDATION", "Cumulative gain over C67"),
    ]:
        fig.text(x, 0.906, tag, color=TEAL, fontsize=10, fontweight="bold")
        fig.text(x, 0.822, title, color=INK, fontsize=17, fontweight="bold")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=7)
    left.set_ylim(58, 62)
    left.yaxis.set_major_locator(MultipleLocator(1))
    left.grid(axis="y", color=GRID, lw=0.8)
    x = range(len(records))
    left.set_xlim(-0.2, len(records) + 1.35)
    left.set_xticks(
        [0, 3, 6, 8, 10, 11, 13], [records[i]["id"] for i in [0, 3, 6, 8, 10, 11, 13]]
    )
    for field, col, style in [("private", TEAL, "o-"), ("public", BLUE, "s--")]:
        vals = [r[field] for r in records]
        left.plot(x, vals, style, c=col, ms=5, lw=2, mec="white", mew=0.75)
        left.text(
            x[-1] + 0.35,
            vals[-1],
            f"{field.title()}\n{vals[-1]:.2f}",
            fontsize=9.5,
            fontweight="bold",
            color=col,
            va="center",
        )
    right.set_xlim(0, 0.66)
    right.set_xticks([0, 0.2, 0.4, 0.6])
    right.grid(axis="x", color=GRID, lw=0.8)
    right.set_yticks(
        range(8),
        [
            "History",
            "Phase",
            "Camera agreement",
            "Boundary",
            "Train profile",
            "Retrieval",
            "Consensus",
            "K68",
        ],
    )
    right.set_ylim(7.6, -0.6)
    previous = 0
    for i, row in enumerate(steps):
        v = row["delta_pp"]
        right.barh(i, previous, height=0.58, color="#C9E5E1")
        right.barh(i, v - previous, left=previous, height=0.58, color=TEAL)
        right.text(
            v + 0.013,
            i,
            f"+{v:.3f}",
            va="center",
            fontsize=9.3,
            color=INK,
            fontweight="bold" if i == 7 else "normal",
        )
        previous = v
    fig.text(
        0.036,
        0.047,
        "Selected releases in order   /   C68 has no platform score",
        fontsize=9.5,
        color=MUTED,
    )
    fig.text(
        0.544,
        0.047,
        f"Occupied IoU, percentage points   /   {delta:+.3f} pp total",
        fontsize=9.5,
        color=MUTED,
    )
    fig.savefig(
        REPORT.parents[1] / "docs/study.png", dpi=160, metadata={"Software": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    render()
