# Static occupancy from four cameras

**English** · [Русский](README.ru.md) · [Research report](docs/study.md) · [Reproduction](docs/reproduction.md)

Can a car predict the layout of static obstacles 150 m ahead from four cameras? This study on the Yandex autonomy competition data follows three approaches to the same problem. A network projects visual features into a bird’s-eye view (BEV). A retrieval system transfers errors observed on other drives. A decision rule combines the two where their evidence agrees.

**The new camera model helped most when evaluated on its own.** On common camera coverage, the new projection head improved occupied IoU by **1.73 percentage points** over the previous head. Adding its signal to the already corrected ensemble contributed **0.07 points** in the final step. Measuring both effects changed which improvements were worth pursuing.

## Results

| System | Validation IoU, % | Public | Private |
|---|---:|---:|---:|
| Small CNN · 896 training frames | 50.68 | 45.9392 | 47.7630 |
| C21.5 · reference ensemble | 62.2990 | 58.5414 | 58.9497 |
| C59 · repeated places | 63.7311 | 59.0856 | 60.9072 |
| C67 · best reported submission | 64.9300 | **59.7407** | **61.5374** |
| C68 · local candidate | **65.5352** | — | — |

From the first CNN to C67, public rose by **13.8015 points**. The CNN used a different validation protocol.

Compared with C21.5, C67 gained **1.1993 public** and **2.5877 private** points. C68 reduced false positives by 31,220 at the cost of 3,832 additional misses relative to C67. This increased local IoU by **0.6052 points**. C68 has no recorded competition score. The platform’s aggregation rule is unverified.

![Public and private scores through C67 and cumulative validation gains of eight C68 steps](docs/study.png)

*Left — reported platform scores. Right — cumulative local change from C67 in a fixed order. The two panels use different scales.* [Counts](results/study.json) · [Plot script](tools/plot_study.py)

## What the experiment measures

- **Input and target.** Four calibrated images map to a 188 × 126 grid. Each cell is free, occupied or unknown. The dataset has 4,000 training, 1,000 validation and 2,000 test frames.
- **Metric.** Pool TP, FP and FN over 4,584,205 known validation cells and compute `TP / (TP + FP + FN)`. Unknown cells occupy about 81% of the grid. Predicting them as free during evaluation would change the task.
- **Generalization.** Training shares a vehicle and date with 265 validation frames. Later experiments reused validation for selection and used labels from other drives as references. The estimated gain depends on how related drives are grouped. The broadest bootstrap interval includes zero.

## Explore the work

| Question | Evidence and implementation |
|---|---|
| What does geometry add beyond a spatial prior? | [Early experiments](docs/early-experiments.md) · [Baselines](baselines/) · [Lift-Splat-Shoot](lss_v2/) · [Depth distillation](lss_v2_depth_distill/) |
| Which errors repeat across drives? | [CPU pipeline](cpu_bev/) · [Residual transfer](research/gallery.py) |
| How can a camera model use evidence along a ray? | [Projection head and loss](research/ray_pyramid.py) · [Synthetic tests](research/tests/) |
| Which gains survived harder controls? | [15 rounds, negative results and uncertainty](docs/study.md) · [Reproduction guide](docs/reproduction.md) |

## Verify without competition data

Run from the repository root with Python 3.12. Both checks use the standard library.

```bash
python tools/verify_results.py
python tools/verify_study.py
```

For the CPU tests, create a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pytest -q cpu_bev research/tests/test_gallery.py research/tests/test_study.py
```

The [full setup](docs/reproduction.md) includes the PyTorch tests and figure generation. The published counts support arithmetic checks. Repeating the training, resampling drives and regenerating C68 require additional inputs. The repository contains selected research components and aggregate results. Competition images, labels, weights, prediction caches and submission archives are excluded.

[MIT license for the code](LICENSE) · Dataset and pretrained model terms apply separately.
