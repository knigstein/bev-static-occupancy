# Mapping static obstacles from four cameras

**English** · [Русский](README.ru.md) &nbsp; | &nbsp; [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md) · [Hidden-space research](hidden-space/) · [MIT license](LICENSE)

A guardrail can extend beyond the frame. Even when its length is unknown, we can use four calibrated cameras to predict **which patches of ground are blocked**. The output is a bird’s-eye view (BEV) of the next 150 m of road.

| Competition submission | Public | Private | Local frame mIoU¹ |
|---|---:|---:|---:|
| **C101** | **61.8401** | **62.6901** | **65.90280%** |

¹ Local results use the `cross` grouping on 909 labelled validation frames. Public and private scores come from the competition run log. The exact leaderboard aggregation is unknown. C101 is the highest logged private result. The later C102 experiment has only local scores.

![Information flow from four cameras and earlier drives to the C101 occupancy grid](docs/figures/overview.svg)

*Figure 1. The system combines camera geometry, earlier observations and a final check of contested boundaries. The right panel shows a synthetic road used to illustrate the output. Dark cells are occupied.*

## Task

We map a **150 × 100 m** area using two front cameras and two forward-facing side cameras. Each of the 188 × 126 cells spans about 0.8 × 0.8 m. The target is free (0), occupied (1) or unlabelled. Only 19.35% of validation cells have labels. We evaluate occupancy on those cells and return a binary `int32` array of shape `(1, 188, 126)` for every test frame.

## How the solution evolved

| Milestone | What changed | Private |
|---|---|---:|
| Simple-BEV | A small CNN combined images with occupancy frequency at each position. | 47.7630 |
| LSS / FB / E2 | Three models used depth estimates and complementary camera projections. | 58.1580 |
| C59 | We aligned nearby frames and retrieved matched places from earlier drives. | 60.9072 |
| C68 | DINOv2 features added context along camera rays and across scales. | 61.5792 |
| C73 | The decision threshold adapted to distance and expected label coverage. | 62.4171 |
| C83 | A compact network sampled road color at five heights to help rank corrections. | 62.5457 |
| C101 | Three near-field specialists checked uncertain boundaries before changing the map. | 62.6901 |

Each row describes a system snapshot. Several changes can separate two rows. The [architecture notes](docs/architecture.md) trace the intermediate maps, explain how we used other drives and follow a single cell through the final decision.

## How one cell sees the road

![Five height samples and the two-scale IPM network](docs/figures/ipm.svg)

*Figure 2. Inverse perspective mapping (IPM) samples five points along a vertical line using a single camera. The network combines fine detail and wider context to predict occupancy and label coverage. In the [IPM experiment](docs/experiments.md#ipm), mirror averaging lifts standalone frame mIoU from 47.47% to 47.61% at a threshold of 0.50.*

## What the last step changes

![Two 17 by 17 map patches and six occupancy estimates for the same boundary cell](docs/figures/boundary.svg)

*Figure 3. At row 16, column 87 in the synthetic example, all six scores fall below their removal cutoffs. C101 reopens the marked cell. Orange shows removed obstacles in the surrounding patch.*

Across validation, **22.95% of labelled cells account for 48.48% of C101 errors**. These cells lie next to a change of class in the reference map. At inference the model must find boundaries in its own prediction. The [experiments](docs/experiments.md) show how we measured this concentration of errors and tested the two rules separately.

## Run the decision rules on CPU

From a fresh clone with Python 3.12, run the following in the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.26"
python -m experiments.replay
```

The command applies the C101 decision rules to a synthetic road with 26 deliberately misplaced cells. It checks the logic illustrated in Figure 3 without requiring images or pretrained weights.

| Experiment | Inputs |
|---|---|
| [Inspect the boundary rules](docs/experiments.md#replay) | NumPy only |
| [Estimate occupancy without images](docs/experiments.md#validation) | Original train and validation grids |
| [Train the IPM network](docs/experiments.md#training) | Original training data and validation CSV |
| [Compare direct and mirrored predictions](docs/experiments.md#ipm) | Locally trained IPM and original validation data |

**Scope.** C101 processes recorded drives offline, including later frames, other passes and dataset-specific rules. The full submission scores above are historical. The public code trains IPM from scratch and implements the last C101 rules. Rebuilding the competition ensemble would additionally require the original upstream models, retrieval database and intermediate predictions. No dataset or trained weights are distributed here.

[Source of the figures](experiments/figures.py) · [Tests](tests/test_experiments.py)

## Related research

[Where should a vehicle look when the road is hidden?](hidden-space/) We use recorded LiDAR and radar measurements to study how a vehicle can choose one direction to check for a new obstacle. The study includes its own experiments on nuScenes, geometry tests on Argoverse 2 and a CPU check of the published results.
