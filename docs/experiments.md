# Reproducible experiments

[Project](../README.md) · **English** · [Русский](experiments.ru.md) · [Architecture](architecture.md)

Run all commands from the repository root. The first experiment works without the dataset. The second uses only the training and validation grids. The last two start from camera images and isolate the IPM component.

## Setup

Use Python 3.12 and a fresh environment. These shell commands target Linux and macOS.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.26"
```

For IPM or the complete test suite also run

```bash
python -m pip install -r requirements.txt
python train_bev.py check
python -m unittest discover -v
```

The synthetic check runs projection, one optimizer step, mirrored inference and a C83 edit-budget check. The tests also exercise model dimensions, metric edge cases, vehicle-day separation and both final rules. Reference runs used CPU, Python 3.12.14, NumPy 2.5.5, PyTorch 2.15.0 and OpenCV 5.1.0. The install file uses headless OpenCV. Floating-point training results can vary by platform.

<a id="replay"></a>
## 1. Inspect the C101 boundary rules

```bash
python -m experiments.replay
```

[The example](../experiments/replay.py) constructs a bend with a divider and a side road, injects 26 incorrect cells and assigns illustrative scores to the boundary candidates. The primary rule changes 21 cells, the secondary changes 5. Together they recover the constructed map exactly. This is a deterministic test of the rules. Its error count says nothing about performance on camera images.

<a id="validation"></a>
## 2. How much can position predict without images?

Get the [competition dataset](https://disk.yandex.ru/d/jvkEJlQRWH036w) from the organizers using the access details in the task statement. Extract the original folders under a common parent such as `data/`. Preserve paths, names and CSV order.

```text
data/
├── autonomy_yandex_dataset_train/
│   ├── info.csv
│   ├── images/
│   ├── matrices/
│   └── static_grids/
└── autonomy_yandex_dataset_val/
    ├── info.csv
    ├── images/
    ├── matrices/
    └── static_grids/
```

The [position baseline](../experiments/prior.py) needs only the two CSVs and ground-truth grids. It estimates the occupancy rate at each location on train with 16 pseudo-observations at the overall train rate. The two thresholds are fixed before evaluating val.

```bash
python -m experiments.prior --root data
```

| Predictor | Frame mIoU, % | IoU+, % |
|---|---:|---:|
| Everything occupied | 22.47512 | 44.58527 |
| Position, threshold 0.33 | 41.15352 | 49.66524 |
| Position, threshold 0.50 | 46.35459 | 41.76565 |

Of 23,688,000 validation cells, 4,584,205 have labels. The 91 unlabelled frames have zero metric weight.

- **Frame mIoU** averages the IoU of classes with nonempty union within a frame, then averages over the 909 labelled frames.
- **IoU+** pools occupied-class counts across frames and computes $TP/(TP+FP+FN)$. Precision uses $TP/(TP+FP)$ and recall uses $TP/(TP+FN)$.

<a id="training"></a>
## 3. Train IPM from the images

Training requires both CSVs, training images, matrices and grids. The final prediction command also requires the complete validation split. The [split builder](../experiments/prepare.py) links frames of the same vehicle on the same date, and links successive observations of that vehicle separated by at most 30 minutes. It removes training components touching validation. Expect **3,829 of 4,000** retained frames.

```bash
python -m experiments.prepare --root data
python train_bev.py train --root data --keep outputs/keep.npy --device cpu --epochs 10 --batch-size 32 --workers 4 --weights outputs/ipm.pt
python train_bev.py predict --root data --split val --device cpu --weights outputs/ipm.pt --output outputs/val.npz
```

The CPU reference uses seed 4701, AdamW, a cosine schedule from 0.003 to 0.0001 and a 50% chance of lateral reflection per batch. Training caches roughly 450 MB of projected inputs and targets before model and worker memory. The output contains frame IDs, byte occupancy scores and binary grids. It is a local evaluation file. Full C83 needs additional map fields and fitted coefficients described by `apply_ensemble` in [train_bev.py](../train_bev.py). Full C101 reconstruction from images additionally needs the historical models and retrieval gallery.

<a id="ipm"></a>
## 4. Does mirror averaging help IPM?

With validation images, matrices and labels, evaluate the weights from experiment 3 on CPU.

```bash
python -m experiments.ipm --root data --weights outputs/ipm.pt
```

The [experiment](../experiments/ipm.py) compares a direct pass with the mean of direct and horizontally mirrored BEV passes. Predictions are aligned before averaging, rounded to bytes and thresholded at the indicated fraction of 255. Both variants use all four cameras.

| Threshold | Direct frame mIoU | Mirror mean frame mIoU | Direct IoU+ | Mirror mean IoU+ |
|---|---:|---:|---:|---:|
| 0.40 | 47.19607 | 47.32313 | 48.76649 | 48.87491 |
| 0.50 | 47.47250 | 47.61207 | 43.08198 | 43.23632 |
| 0.60 | 43.42022 | 43.47597 | 31.72216 | 31.74260 |

At 0.50, averaging gained 0.13957 points of frame mIoU. The preferred threshold among these three depends on the metric. In C83 this small network provides features to a correction model. Its standalone score is measured separately.

The same command reports errors by forward distance and boundary membership. At 0.50 with mirror averaging, IPM occupied IoU fell from 45.14% in rows 0–36 to 38.53% in rows 125–187. Boundaries accounted for 32.08% of its errors.

## Historical C101 results

The next two tables record the archived validation study. They require intermediate model predictions and historical matches that are outside the public release. They cannot be regenerated by running the four experiments above.

| Variant | Frame mIoU, car | Frame mIoU, cross | Pooled occupied IoU, cross | Cells changed vs C100, cross |
|---|---:|---:|---:|---:|
| C83 | 65.59225 | 65.60271 | 65.13955 | 210,218 |
| C100 | 65.88568 | 65.86861 | 65.29234 | 0 |
| Primary only | 65.90427 | 65.90231 | 65.29853 | 15,988 |
| Secondary only | 65.89213 | 65.87606 | 65.29476 | 2,178 |
| C101, combined | **65.90483** | **65.90280** | 65.29817 | 16,438 |

Scores are percentages. Changes count all cells, including unlabelled ones. In `cross`, adding the secondary rule to the primary improves mean frame mIoU by about 0.00050 percentage points and slightly lowers pooled occupied IoU. The two rules overlap. Their separate gains cannot be added. These small differences are descriptive after repeated model selection.

**Group definitions.** Both runs use the same 1,000 frames, with earlier maps fixed. In `car`, five vehicle folds exclude connected validation places from the final fit. In `cross`, the 25 combinations of vehicle fold and place fold exclude both held-out groups. A place here is a graph component of linked trips. Earlier models and the retrieval gallery can still depend on other validation drives. These are correlated sensitivity checks.

| Forward rows, inclusive | Approx. distance | C101 IoU+, cross | Precision | Recall |
|---|---:|---:|---:|---:|
| 0–36 | 0–30 m | 69.47% | 79.71% | 84.39% |
| 37–74 | 30–60 m | 65.38% | 74.72% | 83.95% |
| 75–124 | 60–100 m | 62.88% | 72.20% | 82.98% |
| 125–187 | 100–150 m | 60.67% | 70.67% | 81.09% |

For diagnosis only, mark each labelled cell whose 3 × 3 ground-truth neighborhood contains both classes. This captures 22.95% of labelled cells and 48.48% of errors in `cross`. C101 selects candidates using predicted boundaries. In the same run, C83 → C101 removed 10,066 false positives at the cost of 2,417 extra false negatives.

## Rebuild the figures

Figures 1 and 3 use the synthetic road. Figure 2 illustrates IPM geometry and tensor shapes. The reference renderer is Matplotlib 3.11.2.

```bash
python -m pip install matplotlib
python -m experiments.figures
```

[Back to the architecture](architecture.md)
