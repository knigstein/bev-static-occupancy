# Как воспроизвести исследование скрытых препятствий

[English](reproduction.md) · **Русский** &nbsp; | &nbsp; [Обзор](../README.ru.md) · [Отчёт](report.ru.md) · [Сценарий запуска](../reproduce.sh)

Выполняйте команды из корня `bev-static-occupancy` в Bash или Zsh. Рекомендуем Python 3.12 и отдельное окружение. Генератор иллюстраций использует [функции из основного проекта](../../experiments/figures.py), поэтому важно сохранить структуру репозитория.

## Проверка опубликованных чисел на CPU

```bash
python3.12 -m venv .venv-hidden
source .venv-hidden/bin/activate
python -m pip install numpy pandas matplotlib
bash hidden-space/reproduce.sh public
```

[verify_public.py](../experiments/verify_public.py) проверяет [контрольные суммы планов](../protocols/plans.sha256), повторяет девять сравнений на отложенных записях с поправками интервалов, проверяет распределение числа проверок, совпадение цели с заслоном, метрики открытия лучей, 120 результатов по датчикам и ещё 4 754 парных сравнения. При успехе появится `PASS`. Затем [генератор](../figures.py) заново строит английские и русские SVG в [docs/figures](figures/). Вид иллюстраций может зависеть от версий Matplotlib и шрифтов.

Для проверки только чисел выполните `python hidden-space/experiments/verify_public.py`. Скрипт читает [сводные таблицы](../results/) и [сжатые счётчики по записям](../results/logs/) без доступа к сети. Для проверки исходной геометрии, обучающих примеров и предсказаний нужны датасеты.

### Как прочитать главное сравнение

В [priority.csv](../results/priority.csv) выберите `policy=sector`, `group=objects`, `model=first` и `ref=fixed`. В столбце `left` будет 297 попаданий, в `right` — 204 из `n=985`. Из разницы видно, сколько изменилось суммарно. По парным счётчикам видно, что прибавилось 166 объектов (`gain`) и потерялось 73 (`loss`). Столбцы `delta`, `lo` и `hi` приведены в процентных пунктах. [Счётчики по записям](../results/logs/priority_logs.csv.gz) позволяют повторить бутстрэп без сведений по отдельным объектам. Перенос между городами приведён в [priority_city.csv](../results/priority_city.csv), пороги по числу точек и отбор по центрам — в [witness.csv](../results/witness.csv).

## Обучение на исходных данных

Используйте [версии библиотек исходного запуска на CPU](../requirements.txt) и новую рабочую папку за пределами репозитория. Часть этапов повторно использует уже сохранённые прогнозы. Исходные датасеты, веса и записи отдельных объектов в репозиторий не входят.

1. Получите ключевые кадры trainval, разметку, позы и карты [nuScenes](https://www.nuscenes.org/nuscenes) с учётом условий доступа. Мы использовали [набор ключевых кадров на Kaggle](https://www.kaggle.com/datasets/sahangunasekara92/nuscenes-v1-0-full-keyframes). В корне нужны `samples/`, `maps/` и `v1.0-trainval/`.
2. Активируйте окружение из инструкции выше. В первых двух переменных укажите свои абсолютные пути. Символические ссылки дают скриптам доступ к картам и метаданным из рабочей папки.

```bash
python -m pip install -r hidden-space/requirements.txt
export NUSCENES=/absolute/path/to/nuscenes-trainval
export HIDDEN_WORK=/absolute/path/to/new-private-run
export NUSC_WORK="$HIDDEN_WORK/measurements"
mkdir -p "$HIDDEN_WORK"
ln -s "$NUSCENES/v1.0-trainval" "$HIDDEN_WORK/v1.0-trainval"
ln -s "$NUSCENES/maps" "$HIDDEN_WORK/maps"
bash hidden-space/reproduce.sh extract
```

[Скрипты чтения](../experiments/readers/) создадут `measurements.npz`, `timecheck.npz`, `repeat.npz` и `nested_raw.npz`. Если эти четыре архива уже есть, укажите их каталог в `NUSC_WORK` и пропустите `extract`. [Контрольные суммы](../protocols/inputs.sha256) относятся к исходным архивам. Сжатие может отличаться. При [объединении](../experiments/common.py) проверяются время, сцены, записи и совмещение разметки.

### Вариант A · Один сектор на nuScenes

```bash
bash hidden-space/reproduce.sh sector
diff -u hidden-space/results/priority.csv "$HIDDEN_WORK/results/priority.csv"
```

Команда готовит входы и геометрию, обучает модели для выбора сектора, проверяет другие кольца, перенос между городами, прореживание обучающей выборки и число точек. Argoverse 2 здесь не нужен. Окончательную таблицу со всеми контролями записывает `repeat.py score`. Пустой вывод `diff` означает точное совпадение главной таблицы. Версии библиотек могут влиять на численные результаты.

### Вариант B · Все эксперименты

Для полного исследования после подготовки данных выберите этот путь вместо варианта A. [Шаг загрузки](../experiments/av2_fetch.py) получает только аннотации и позы [Argoverse 2 Sensor](https://www.argoverse.org/av2.html). Для работы без сети пропустите загрузку и положите `annotations.feather` и `city_SE3_egovehicle.feather` в `$HIDDEN_WORK/av2/<sequence>/` и `$HIDDEN_WORK/av2_train/<sequence>/`. Обе части используем только при оценке.

```bash
bash hidden-space/reproduce.sh download
bash hidden-space/reproduce.sh all
```

Полный запуск сохраняет несжатые CSV в `$HIDDEN_WORK/results/` и проверяет их там же. Для повторной проверки выполните `python hidden-space/experiments/verify_public.py --results "$HIDDEN_WORK/results"`. Опубликованные таблицы останутся без изменений.

| Этапы по порядку | Результат |
|---|---|
| `inputs` | [Треки](../experiments/tracks.py), [карты](../experiments/road.py), [сканы](../experiments/scans.py), [признаки](../experiments/features.py) и метки центров |
| `held` | Разработка, [отложенная проверка](../results/held_contrasts.csv) и контроли по движению машин |
| `models` | Варианты бустинга, перенос между городами и [сеть с двумя выходами](../experiments/neural.py) |
| `analysis` | [Повторы](../results/replications.csv), [распределение проверок](../results/fold_mechanism.csv), [открытие лучей](../results/opening.csv) |
| `external` | [Перенос поиска маркеров](../results/external_train.csv) и [видимость](../results/sight_train.csv) на AV2 |
| `acquisition` | [Низкие точки](../results/ground.csv), [выбор сектора](../results/sector_fold.csv) и [совпадение с заслоном](../results/obstruction.csv) с геометрией из разметки |
| `priority` | [Поиск по измерениям](../results/priority.csv), [смена города](../results/priority_city.csv) и [число точек](../results/witness.csv) |
