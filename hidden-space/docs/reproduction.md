# Reproducing the hidden-space study

**English** · [Русский](reproduction.ru.md) &nbsp; | &nbsp; [Overview](../README.md) · [Report](report.md) · [Run script](../reproduce.sh)

Run the commands from the root of `bev-static-occupancy` in Bash or Zsh. Use Python 3.12 and a separate environment for this study. The figure generator imports the [main project's plotting functions](../../experiments/figures.py), so keep the repository layout intact.

## Check the published numbers on CPU

```bash
python3.12 -m venv .venv-hidden
source .venv-hidden/bin/activate
python -m pip install numpy pandas matplotlib
bash hidden-space/reproduce.sh public
```

[verify_public.py](../experiments/verify_public.py) checks the [plan hashes](../protocols/plans.sha256), reconstructs nine held-out contrasts and their interval adjustments, checks the budget and blocker decompositions, ray metrics and 120 sensor outcomes, then checks 4,754 additional paired comparisons. A successful run prints `PASS`. The script then [regenerates](../figures.py) the English and Russian SVGs in [docs/figures](figures/). Rendering can vary with Matplotlib and font versions.

To verify the numbers alone, run `python hidden-space/experiments/verify_public.py`. It reads [summary tables](../results/) and [gzip-compressed counts by recording](../results/logs/) without network access. It cannot establish whether the raw geometry, training inputs or predictions are correct.

### Inspect the main comparison

In [priority.csv](../results/priority.csv), filter on `policy=sector`, `group=objects`, `model=first` and `ref=fixed`. The selected row reports 297 hits for `left` and 204 for `right` out of `n=985`. The paired counts `gain=166` and `loss=73` explain the difference. `delta`, `lo` and `hi` are percentage points. The corresponding [recording counts](../results/logs/priority_logs.csv.gz) allow resampling without any per-object records. Change the table to [priority_city.csv](../results/priority_city.csv) for city transfer or [witness.csv](../results/witness.csv) for point thresholds and the centre-based denominator.

## Train from the original inputs

Use the [recorded CPU environment](../requirements.txt) and a fresh, private working directory outside the checkout. Some stages reuse predictions when files already exist. The original datasets, checkpoints and object records are excluded from this repository.

1. Obtain the [nuScenes](https://www.nuscenes.org/nuscenes) trainval keyframes, annotations, poses and maps under the applicable terms. We used the [Kaggle keyframe distribution](https://www.kaggle.com/datasets/sahangunasekara92/nuscenes-v1-0-full-keyframes). The dataset root must contain `samples/`, `maps/` and `v1.0-trainval/`.
2. Activate the virtual environment above. Replace the two paths below with absolute paths. The symlinks expose only maps and metadata to the working directory.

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

The [readers](../experiments/readers/) write `measurements.npz`, `timecheck.npz`, `repeat.npz` and `nested_raw.npz`. If these four archives already exist, point `NUSC_WORK` at their directory and skip `extract`. [Archive hashes](../protocols/inputs.sha256) identify the original files. Compression may vary. The [join](../experiments/common.py) checks timestamps, scenes, recordings and aligned annotations.

### Option A · Single-sector experiment on nuScenes

```bash
bash hidden-space/reproduce.sh sector
diff -u hidden-space/results/priority.csv "$HIDDEN_WORK/results/priority.csv"
```

This runs the required input and geometry steps, the sector models, alternate rings, transfer, sampling controls and point counts. It does not require Argoverse 2. The final table with all controls is written during `repeat.py score`. An empty diff means the main table matches exactly. Numeric differences may depend on library versions.

### Option B · All experiments

Use this path instead of option A for the full study. The [download stage](../experiments/av2_fetch.py) fetches only [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) annotations and poses. For offline use, skip that command and supply `annotations.feather` and `city_SE3_egovehicle.feather` under `$HIDDEN_WORK/av2/<sequence>/` and `$HIDDEN_WORK/av2_train/<sequence>/`. Both splits are used for evaluation only.

```bash
bash hidden-space/reproduce.sh download
bash hidden-space/reproduce.sh all
```

The full run writes plain CSVs to `$HIDDEN_WORK/results/` and checks them there. To repeat just that final check, run `python hidden-space/experiments/verify_public.py --results "$HIDDEN_WORK/results"`. Published tables remain unchanged.

| Stage in order | What it produces |
|---|---|
| `inputs` | [Tracks](../experiments/tracks.py), [maps](../experiments/road.py), [scans](../experiments/scans.py), [features](../experiments/features.py) and centre labels |
| `held` | Development fold, [held contrasts](../results/held_contrasts.csv) and traffic controls |
| `models` | Tree variants, city transfer and [two-head CNN](../experiments/neural.py) |
| `analysis` | [Replications](../results/replications.csv), [budget allocation](../results/fold_mechanism.csv), [ray opening](../results/opening.csv) |
| `external` | [Marker transfer](../results/external_train.csv) and [visibility](../results/sight_train.csv) on AV2 |
| `acquisition` | [Low returns](../results/ground.csv), [sector selection](../results/sector_fold.csv) and [blocker identity](../results/obstruction.csv) with annotated geometry |
| `priority` | [Measurement-based search](../results/priority.csv), [city transfer](../results/priority_city.csv) and [point counts](../results/witness.csv) |
