"""Rebuild the original bilingual vector figures from a synthetic road."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Circle
import numpy as np
from .replay import SIZE, WIDTH, example

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "svg.hashsalt": "bev-101",
        "svg.fonttype": "path",
        "text.color": "#192735",
    }
)
OUT = Path(__file__).resolve().parents[1] / "docs/figures"
INK = "#192735"
MUTED = "#465c70"
BLUE = "#285f93"
TEAL = "#146f68"
OCHRE = "#95521d"
RED = "#b44530"
LILAC = "#635091"
PALE = {
    BLUE: "#e4f0fb",
    TEAL: "#e0f3ee",
    OCHRE: "#fff1da",
    LILAC: "#f1edfa",
    MUTED: "#f3f6f8",
}
lang = 0


def tr(a, b):
    return (a, b)[lang]


def canvas(height):
    global ax, fig
    fig = plt.figure(figsize=(12, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")


def save(name):
    path = OUT / (name + (".ru" if lang else ""))
    svg = Path(str(path) + ".svg")
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    if PREVIEW:
        fig.savefig(PREVIEW / (path.name + ".png"), dpi=100)
    plt.close(fig)


def text(x, y, s, size=17, col=INK, bold=False, ha="center", serif=False):
    ax.text(
        x,
        y,
        s,
        va="center",
        ha=ha,
        fontsize=size * 0.72,
        color=col,
        family="DejaVu Serif" if serif else "DejaVu Sans",
        weight="bold" if bold else "normal",
    )


def line(points, col=MUTED, lw=1.2, style="-"):
    ax.plot(*zip(*points), color=col, lw=lw, ls=style, solid_capstyle="round")


def arrow(points, col=MUTED):
    if len(points) > 2:
        line(points[:-1], col)
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=13,
            lw=1.2,
            color=col,
            shrinkA=0,
            shrinkB=1,
        )
    )


def rect(x, y, w, h, fill, edge="none", lw=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=lw))


def panel(x, y, s):
    text(x, y, s, 19, INK, True, "left", True)


def box(x, y, w, h, title, sub, color):
    rect(x, y, w, h, PALE[color], color)
    text(x + w / 2, y + h / 2 - 12, title, 17, color, True)
    text(x + w / 2, y + h / 2 + 13, sub, 15)


def polygon(pts, fill, stroke="none"):
    ax.add_patch(Polygon(pts, facecolor=fill, edgecolor=stroke, lw=1))


def overview(grid):
    canvas(422)
    panel(22, 28, tr("(a) Observations", "(a) Наблюдения"))
    panel(245, 28, tr("(b) Evidence in BEV", "(b) Признаки в BEV"))
    panel(588, 28, tr("(c) Decision stages", "(c) Принятие решения"))
    panel(1018, 28, tr("(d) Output", "(d) Результат"))
    line([(22, 51), (1176, 51)], "#bdc9d2", 0.9)
    # A four-view schematic, two forward fields and two lateral fields.
    x, y = 113, 190
    for angle, span, length, col in [
        (-144, 51, 90, TEAL),
        (-36, 51, 90, TEAL),
        (-90, 58, 90, BLUE),
        (-90, 21, 121, LILAC),
    ]:
        a = np.deg2rad(np.linspace(angle - span / 2, angle + span / 2, 30))
        polygon(
            [(x, y), *zip(x + length * np.cos(a), y + length * np.sin(a))],
            PALE[col],
            col,
        )
    rect(95, 171, 36, 67, "white", INK, 1.4)
    for k in [96, 130]:
        for t in [182, 214]:
            rect(k - 3, t, 6, 13, INK)
    polygon([(99, 195), (102, 182), (124, 182), (127, 195)], MUTED)
    rect(102, 218, 22, 9, MUTED)
    text(113, 264, tr("Four cameras", "Четыре камеры"), 17, INK, True)
    text(113, 290, "Kᵢ  ×  Tᵢ", 19, MUTED, serif=True)
    text(113, 325, tr("Other passes", "Другие проезды"), 16, TEAL, True)
    text(113, 348, tr("and nearby frames", "и соседние кадры"), 15)
    for y in [110, 215]:
        arrow([(198, 176), (211, 176), (211, y), (243, y)])
    arrow([(197, 334), (243, 334)], TEAL)
    box(
        245,
        72,
        293,
        76,
        tr("Depth lifting", "Перенос по глубине"),
        "LSS v2  ·  FB  ·  E2  ·  C20",
        BLUE,
    )
    box(
        245,
        177,
        293,
        76,
        tr("Camera projections", "Проекции в камеры"),
        "DINOv2  ·  K68 / K70  ·  IPM",
        LILAC,
    )
    box(
        245,
        296,
        293,
        76,
        tr("Aligned map memory", "Совмещение карт"),
        tr("motion + place matching", "движение и поиск мест"),
        TEAL,
    )
    for y in [110, 215, 334]:
        arrow([(538, y), (564, y), (564, 169), (586, 169)])
    box(
        588,
        97,
        182,
        144,
        tr("Calibration", "Калибровка"),
        tr("C69 → C83", "C69 → C83"),
        OCHRE,
    )
    arrow([(770, 169), (806, 169)])
    box(808, 97, 166, 144, tr("Refinement", "Уточнение"), "C85 → C101", OCHRE)
    box(
        611,
        296,
        363,
        76,
        tr("Near-field specialists", "Модели ближней зоны"),
        "S49   ·   N60   ·   W110",
        LILAC,
    )
    arrow(
        [(538, 215), (552, 215), (552, 280), (590, 280), (590, 334), (610, 334)], LILAC
    )
    arrow([(891, 296), (891, 243)], LILAC)
    arrow([(974, 169), (1014, 169)])
    ax.imshow(
        grid,
        extent=(1016, 1174, 308, 72),
        origin="lower",
        cmap=matplotlib.colors.ListedColormap(["#f2f6f9", INK]),
        interpolation="nearest",
        aspect="auto",
    )
    rect(1016, 72, 158, 236, "none", MUTED)
    text(1095, 333, "188 × 126", 19, INK, True, serif=True)
    text(1095, 357, tr("occupied = 1", "занято = 1"), 15)
    text(
        600,
        398,
        tr(
            "Earlier models supply saved maps. Arrows show information flow across successive versions.",
            "Ранние модели передают сохранённые карты. Стрелки показывают связи между этапами.",
        ),
        16,
        MUTED,
    )
    save("overview")


def stack(x, y, w, h, color):
    for i in range(3, -1, -1):
        rect(x + i * 6, y - i * 4, w, h, PALE[color], color, 0.85)
    for i in (1, 2, 3):
        line([(x + i * w / 4, y), (x + i * w / 4, y + h)], color, 0.35)
        line([(x, y + i * h / 4), (x + w, y + i * h / 4)], color, 0.35)


def ipm():
    canvas(462)
    panel(22, 28, tr("(a) Project one BEV cell", "(a) Проекция одной ячейки"))
    panel(426, 28, tr("(b) Two-scale residual CNN", "(b) Двухмасштабная сеть"))
    line([(22, 51), (1176, 51)], "#bdc9d2", 0.9)
    line([(398, 70), (398, 437)], "#bdc9d2", 0.9)
    text(
        198,
        85,
        tr("One view for all five heights", "Одна камера для пяти высот"),
        17,
        BLUE,
        True,
    )
    line([(28, 277), (285, 277)], INK, 1.25)
    line([(281, 118), (281, 317)], MUTED, 1, "--")
    for h in [2.4, 1.2, 0.45, 0, -0.45]:
        y = 277 - 62 * h
        line([(60, 182), (281, y)], BLUE, 0.9)
        ax.add_patch(Circle((281, y), 4.4, facecolor=OCHRE, zorder=4))
        text(
            299,
            y,
            str(h).replace(".", "," if lang else ".") + tr(" m", " м"),
            15,
            INK,
            ha="left",
        )
    rect(22, 166, 33, 32, INK)
    polygon([(52, 178), (73, 165), (73, 199), (52, 186)], INK)
    rect(140, 146, 5, 99, TEAL)
    text(142, 132, tr("image", "снимок"), 15, TEAL)
    text(211, 345, tr("5 × BGR + resolution", "5 × BGR + разрешение"), 17, INK, True)
    text(211, 374, tr("2 × 2 average pooling", "Усреднение 2 × 2"), 16, MUTED)
    text(
        211,
        400,
        tr("+ color differences and position", "+ разности цветов и координаты"),
        16,
        MUTED,
    )
    text(211, 428, "94 × 63 × 24", 18, BLUE, True, serif=True)
    stack(451, 159, 53, 84, BLUE)
    stack(633, 255, 43, 57, LILAC)
    stack(824, 159, 58, 84, TEAL)
    stack(1054, 135, 79, 118, OCHRE)
    arrow([(523, 198), (805, 198), (822, 198)], TEAL)
    arrow([(571, 198), (571, 280), (631, 280)], LILAC)
    arrow([(695, 280), (758, 280), (758, 222), (822, 222)], LILAC)
    arrow([(901, 198), (1052, 198)])
    text(482, 96, tr("Encoder", "Энкодер"), 17, BLUE, True)
    text(482, 119, "94 × 63 × 24", 16)
    text(672, 176, tr("skip connection", "прямая связь"), 15, TEAL)
    text(858, 96, tr("Concatenate", "Объединение"), 17, TEAL, True)
    text(858, 119, "94 × 63 × 72", 16)
    text(1099, 80, tr("Outputs", "Выходы"), 17, OCHRE, True)
    text(1099, 104, "188 × 126 × 2", 16)
    text(978, 154, "1 × 1 + Res", 15)
    text(978, 176, "PixelShuffle", 15)
    text(527, 293, tr("stride 2", "шаг 2"), 15, LILAC)
    text(661, 336, "47 × 32 × 48", 16, LILAC, True)
    text(774, 308, tr("bilinear", "билинейно"), 15, LILAC)
    text(1099, 280, tr("occupancy", "занятость"), 15, OCHRE)
    text(1099, 303, tr("label coverage", "наличие метки"), 15, OCHRE)
    rect(427, 371, 747, 66, PALE[MUTED])
    text(
        801,
        392,
        tr("Loss on the two outputs", "Функция потерь для двух выходов"),
        16,
        INK,
        True,
    )
    text(
        801,
        418,
        "BCE (occ)  +  0.25 BCE (known)  +  0.60 (1 − soft mIoU)",
        18,
        INK,
        serif=True,
    )
    save("ipm")


def boundary(maps, data):
    canvas(391)
    f, r, c = 0, 16, 87
    k = np.searchsorted(data["cell"], f * SIZE + r * WIDTH + c)
    assert data["cell"][k] == f * SIZE + r * WIDTH + c
    p = data["prob"][k, :6] / 255
    assert (
        maps["c100"][f, r, c]
        and not maps["primary"][f, r, c]
        and not maps["c101"][f, r, c]
    )
    panel(24, 28, "(a) C100")
    panel(
        341,
        28,
        tr("(b) Occupancy at the marked cell", "(b) Вероятность занятости в центре"),
    )
    panel(935, 28, "(c) C101")
    line([(22, 51), (1176, 51)], "#bdc9d2", 0.9)
    patch = (f, slice(r - 8, r + 9), slice(c - 8, c + 9))
    old = maps["c100"][patch]
    new = maps["c101"][patch]
    for x, mat in [(25, old), (934, new)]:
        for (i, j), occupied in np.ndenumerate(mat):
            fill = BLUE if occupied else "#edf2f7"
            if x == 934 and old[i, j] != occupied:
                fill = TEAL if occupied else "#ffcf86"
            rect(x + j * 14, 79 + (16 - i) * 14, 13.4, 13.4, fill)
        rect(x + 112, 191, 14, 14, "none", RED, 2.4)
    text(144, 342, tr("Occupied", "Занято"), 18, BLUE, True)
    text(1053, 342, tr("Free", "Свободно"), 18, OCHRE, True)
    arrow([(275, 199), (318, 199)])
    arrow([(872, 199), (921, 199)])
    for i, prob in enumerate(p):
        y = 105 + i * 35
        color = (BLUE, TEAL, LILAC)[i // 2]
        text(
            447,
            y,
            ["S49", "N60", "W110"][i // 2] + " · " + ("A" if i % 2 == 0 else "B"),
            16,
            color,
            True,
            "right",
        )
        rect(469, y - 9, 300, 18, "#eef2f6")
        rect(469, y - 9, 600 * prob, 18, color)
        limit = 0.42 if i < 4 else 0.35
        line([(469 + 600 * limit, y - 11), (469 + 600 * limit, y + 11)], RED, 1.8)
        text(790, y, f"{prob:.3f}".replace(".", "," if lang else "."), 16, ha="left")
    text(
        619,
        76,
        tr("Lower values favor removal", "Меньше значение — выше шанс снятия"),
        15,
        MUTED,
    )
    text(
        619,
        330,
        tr("Removal cutoffs  0.42  /  0.35", "Пороги снятия  0,42  /  0,35"),
        16,
        RED,
        True,
    )
    text(
        600,
        373,
        tr(
            "Synthetic road  ·  row 16, column 87  ·  17 × 17 patch  ·  orange marks removals",
            "Схема дороги  ·  строка 16, столбец 87  ·  окно 17 × 17  ·  оранжевым отмечены снятия",
        ),
        16,
        MUTED,
    )
    save("boundary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path)
    PREVIEW = parser.parse_args().preview
    if PREVIEW:
        PREVIEW.mkdir(parents=True, exist_ok=True)
    maps, data, _ = example()
    for lang in [0, 1]:
        overview(maps["c101"][0])
        ipm()
        boundary(maps, data)
