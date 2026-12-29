"""Draw bilingual diagrams using the competition's SVG style and published counts."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from experiments import figures as art  # noqa: E402
from experiments.figures import (  # noqa: E402
    BLUE,
    TEAL,
    OCHRE,
    MUTED,
    PALE,
    INK,
    LILAC,
    RED,
    canvas,
    tr,
    panel,
    box,
    arrow,
    text,
    polygon,
    line,
    rect,
    save,
)

RULE = "#bdc9d2"


def row(table, **keys):
    with (ROOT / "results" / (table + ".csv")).open(encoding="utf-8") as f:
        (match,) = (
            r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in keys.items())
        )
    return match


def dot(x, y, r, color):
    art.ax.add_patch(
        Circle((x, y), r, facecolor=color, edgecolor="white", lw=0.7, zorder=4)
    )


def vehicle(x, y, van=False):
    color = MUTED if van else BLUE
    w, h = (22, 43) if van else (17, 32)
    for i in [-1, 1]:
        for j in [-1, 1]:
            rect(x + i * w - 2, y + j * 0.61 * h - 6, 4, 12, INK)
    polygon(
        [
            (x - w + 4, y - h),
            (x + w - 4, y - h),
            (x + w, y - h + 7),
            (x + w, y + h - 3),
            (x + w - 3, y + h),
            (x - w + 3, y + h),
            (x - w, y + h - 3),
            (x - w, y - h + 7),
        ],
        PALE[color],
        color,
    )
    polygon(
        [
            (x - w + 3, y - h + 9),
            (x + w - 3, y - h + 9),
            (x + w - 6, y - h + 19),
            (x - w + 6, y - h + 19),
        ],
        color,
    )
    rect(x - w + 5, y + h - 10, 2 * w - 10, 5, color)
    for i in [-1, 1]:
        rect(x + i * (w - 4) - 1.5, y - h + 16, 3, 10 if van else 20, color)
        rect(x + i * (w - 6) - 2, y + h - 4, 4, 3, RED)
    if van:
        rect(x - w + 7, y - h + 32, 2 * w - 14, 2 * h - 47, "#dbe3e9")
    else:
        dot(x, y, 5.5, BLUE)


def road(dx, later):
    rect(dx + 23, 70, 302, 290, "#f3f6f8")
    for x in (dx + 39, dx + 309):
        line([(x, 70), (x, 360)], RULE, 1.5)
    for x in (dx + 130, dx + 219):
        line([(x, 70), (x, 360)], "#ccd8e0", 1.1, (0, (8, 7)))
    x, y = dx + 86, 290 if later else 318
    vx, vy = dx + 175, 122 if later else 207
    cx, cy = dx + 250, 109
    if later:
        # The cone is within a 15-degree sector centred on 45 degrees.
        theta = np.deg2rad(np.linspace(37.5, 52.5, 40))
        edges = list(zip(x + 259 * np.sin(theta), y - 259 * np.cos(theta)))
        polygon([(x, y), *edges], "#c7ece4", TEAL)
        line([(x, y), (cx, cy)], TEAL, 1, "--")
        text(dx + 257, 196, "15°", 20, TEAL, True)
        arrow([(dx + 240, 189), (dx + 217, 176)], TEAL)
        rect(cx - 10, cy - 10, 20, 20, "#ed9a51", OCHRE)
        dot(cx, cy, 7, OCHRE)
        dot(cx, cy, 3, "white")
        dot(cx - 6, cy + 7, 4, TEAL)
        text(dx + 280, 83, tr("Cone", "Конус"), 15, OCHRE, True)
        arrow([(vx - 17, 193), (vx - 17, 169)], MUTED)
    else:
        polygon([(x, y), (dx + 215, 70), (dx + 317, 70)], "#f9e9d1")
        line([(vx + 23, vy - 32), (cx - 14, cy + 18)], OCHRE, 1.3, (0, (3, 3)))
        rect(cx - 17, cy - 17, 34, 34, PALE[OCHRE], OCHRE)
        text(cx, cy, "?", 23, OCHRE, True)
        text(dx + 269, 166, tr("Unknown", "Неизвестно"), 14, OCHRE, True)
        for i in range(5):
            dot(vx - 19 + i * 8, vy + 44, 3.6, BLUE)
            dot(vx - 23, vy + 36 - i * 10, 3.2, BLUE)
        for i in range(5):
            line([(x, y), (vx - 23, vy + 34 - 10 * i)], "#80a6c1", 0.7)
    for j in range(12):
        dot(dx + 41, 78 + 23 * j, 2.8, BLUE)
    vehicle(vx, vy, True)
    vehicle(x, y)
    for i in (-8, 0, 8):
        rect(vx + i - 1, vy - 6, 2, 29, "#b6c7d1")
    text(dx + 148, y + 12, tr("Ego", "Авто"), 15, BLUE, True)


def overview():
    canvas(416)
    panel(22, 28, tr("(a) Current scan", "(a) Текущий скан"))
    panel(364, 28, tr("(b) Choose one direction", "(b) Выбор направления"))
    panel(855, 28, tr("(c) Next recorded scan", "(c) Следующий скан"))
    line([(22, 51), (1176, 51)], RULE, 0.9)
    road(0, False)
    road(832, True)
    box(
        364,
        70,
        452,
        64,
        tr("Current scan + two earlier scans", "Текущий и два прошлых скана"),
        tr(
            "Sparse LiDAR, radar, ego motion and road map",
            "Разреженный лидар, радары, движение авто и карта",
        ),
        BLUE,
    )
    arrow([(590, 134), (590, 153)])
    box(
        364,
        154,
        452,
        64,
        tr("Candidate cells behind a return", "Ячейки за ближайшей точкой"),
        tr(
            "No direct measurement in the cell now",
            "Сейчас внутри ячейки нет измерений",
        ),
        MUTED,
    )
    for x, c, name, sub in [
        (
            364,
            LILAC,
            tr("Any static object", "Вся статика"),
            tr("Includes known IDs", "Включая знакомые ID"),
        ),
        (
            600,
            OCHRE,
            tr("New objects", "Новые объекты"),
            tr("No prior label in scene", "Ещё нет разметки ID"),
        ),
    ]:
        arrow([(590, 218), (590, 230), (x + 108, 230), (x + 108, 242)])
        box(x, 243, 216, 61, name, sub, c)
        arrow([(x + 108, 304), (x + 108, 321)], c)
    rect(364, 322, 452, 38, PALE[TEAL], TEAL)
    text(
        590,
        341,
        tr(
            "Each model picks one of 24 sectors",
            "Каждая модель выбирает 1 из 24 секторов",
        ),
        16,
        TEAL,
        True,
    )
    for x, tag in [
        (174, tr("The van blocks the view", "Фургон закрывает обзор")),
        (
            590,
            tr(
                "Same observations, two training targets",
                "Одни входы, две цели обучения",
            ),
        ),
        (
            1006,
            tr("Score actual points after 1–1.5 s", "Проверка по точкам через 1–1,5 с"),
        ),
    ]:
        text(x, 389, tag, 16, MUTED)
    save("overview")


def number(x):
    return f"{x:+.2f}".replace("-", "−").replace(".", tr(".", ","))


def transfer():
    canvas(480)
    panel(22, 26, tr("(a) Reachable new objects", "(a) Достижимые новые объекты"))
    panel(
        605,
        26,
        tr(
            "(b) Change in coverage, percentage points",
            "(b) Изменение охвата, процентные пункты",
        ),
    )
    line([(22, 48), (1176, 48)], RULE, 0.9)
    for pos, label in [
        (333, tr("IDs", "Всего")),
        (433, tr("Any static", "Статика")),
        (542, tr("New", "Новые")),
    ]:
        text(pos, 70, label, 15, MUTED, True)
    text(1080, 70, tr("Δ  [95% interval]", "Δ  [95% интервал]"), 15, MUTED, True)

    def x(v):
        return 702 + 15 * v

    for tick in (-5, 0, 5, 10, 15):
        line(
            [(x(tick), 87), (x(tick), 425)],
            MUTED if tick == 0 else "#dae2e8",
            1 if tick == 0 else 0.7,
        )
        text(x(tick), 69, str(tick).replace("-", "−"), 15, MUTED)
    groups = [
        ("objects", tr("All reachable", "Все достижимые"), ""),
        ("guarded", tr("Strict filter¹", "Строгий фильтр¹"), ""),
        ("first_at_scan", tr("First label at scan", "Первая метка на скане"), ""),
        ("objects", tr("Other LiDAR rings²", "Другие кольца лидара²"), "_other"),
    ]
    for i, (suffix, title, c) in enumerate(
        [
            ("", tr("Five folds by recording", "Пять частей по записям"), TEAL),
            ("_city", tr("Train in the other city", "Обучение в другом городе"), LILAC),
        ]
    ):
        y = 104 + 174 * i
        text(22, y, title, 18, c, True, "left")
        for j, (group, name, extra) in enumerate(groups):
            r = row(
                "priority" + suffix + extra,
                policy="sector",
                group=group,
                model="first",
                ref="fixed",
            )
            a, m, b = [float(r[k]) for k in ("lo", "delta", "hi")]
            yy = y + 31 + j * 35
            text(22, yy, name, 17, INK, False, "left")
            for pos, key in [(333, "n"), (433, "right"), (542, "left")]:
                text(pos, yy, r[key], 17, INK if key != "left" else c, key == "left")
            line([(x(a), yy), (x(b), yy)], c, 2.1)
            for val in (a, b):
                line([(x(val), yy - 5), (x(val), yy + 5)], c, 1.2)
            dot(x(m), yy, 6.2, c)
            text(
                1076,
                yy,
                number(m) + "  [" + number(a) + ", " + number(b) + "]"
                if not art.lang
                else number(m) + "  [" + number(a) + " … " + number(b) + "]",
                15,
                c,
                False,
            )
    line([(22, 435), (1176, 435)], RULE, 0.9)
    text(
        22,
        458,
        tr(
            "¹ No elevated LiDAR or accepted radar point in three scans.    ² Only the evaluation rings change, on a subset of queries.",
            "¹ За три скана нет высоких точек лидара и отметок радара.    ² На части запросов меняем кольца только при оценке.",
        ),
        15,
        MUTED,
        False,
        "left",
    )
    save("transfer")


def mechanism():
    canvas(344)
    panel(22, 28, tr("(a) Adding two past scans", "(a) Добавляем два прошлых скана"))
    panel(625, 28, tr("(b) Changing the target", "(b) Меняем цель обучения"))
    line([(22, 51), (1176, 51)], RULE, 0.9)
    line([(601, 67), (601, 320)], RULE, 0.9)
    mem = [
        int(row("fold_mechanism", k=10, group=g)["net"])
        for g in ["memory", "none", "incomplete"]
    ]
    obs = [int(row("obstruction", group=g)["net"]) for g in ["blocker", "other", "all"]]
    assert sum(obs[:2]) == obs[2]
    for dx, title, sub, names, nets, scale, ticks in [
        (
            0,
            tr("Ten cells per frame", "Десять ячеек на кадр"),
            tr(
                "Change in covered obstacle centres",
                "Изменение числа попаданий в центры",
            ),
            [
                tr("Prior evidence", "Был сигнал"),
                tr("No evidence", "Сигнала не было"),
                tr("Partial history", "Неполная история"),
            ],
            mem,
            0.66,
            [-100, 0, 100, 200, 300],
        ),
        (
            602,
            tr(
                "One sector with annotated blockers", "Один сектор, заслоны из разметки"
            ),
            tr(
                "Static vs low returns, change in cell-frames",
                "Статика вместо низких точек, разница в ячейках",
            ),
            [tr("Same blocker", "Тот же заслон"), tr("Other cells", "Другие ячейки")],
            obs[:2],
            0.37,
            [-200, 0, 200, 400, 600],
        ),
    ]:
        text(dx + 22, 80, title, 18, INK, True, "left")
        text(dx + 22, 106, sub, 16, MUTED, False, "left")
        origin = dx + 290
        for t in ticks:
            xx = origin + scale * t
            line(
                [(xx, 130), (xx, 288)],
                MUTED if t == 0 else "#d7dfe6",
                1 if t == 0 else 0.7,
            )
            text(xx, 308, str(t).replace("-", "−"), 15, MUTED)
        for j, (name, value) in enumerate(
            zip(names + [tr("Total", "Всего")], nets + [sum(nets)])
        ):
            y = 150 + (120 * j / len(nets))
            col = BLUE if j == len(nets) else TEAL if value > 0 else RED
            text(dx + 22, y, name, 16, INK, j == len(nets), "left")
            width = value * scale
            rect(origin + min(0, width), y - 10, abs(width), 20, col)
            text(
                origin + max(0, width) + 9,
                y,
                f"{value:+}".replace("-", "−"),
                17,
                col,
                True,
                "left",
            )
    save("mechanism")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", type=Path, help="Optional directory for PNG previews"
    )
    args = parser.parse_args()
    art.OUT = ROOT / "docs" / "figures"
    art.OUT.mkdir(parents=True, exist_ok=True)
    art.PREVIEW = args.preview
    if art.PREVIEW:
        art.PREVIEW.mkdir(parents=True, exist_ok=True)
    for art.lang in (0, 1):
        overview()
        transfer()
        mechanism()
