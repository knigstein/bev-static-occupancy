# Static occupancy from four cameras

**Research question.** How much can camera geometry, model disagreement and observations from previous drives improve a bird’s-eye view (BEV) map of static obstacles?

This repository documents a camera-only study on the Yandex autonomy competition data. It follows the experiments from a spatial prior and a small convolutional network through learned depth distributions, repeated-place matching and a CPU correction model. Each stage addresses a different source of error. The most consequential distinction was between improving a model on previously observed roads and improving it on new drives.

| Evidence | Result | Interpretation |
|---|---:|---|
| Best submitted system | **58.9245 public · 58.8278 private** | Platform scores reported for the CPU-corrected ensemble |
| Improvement over its source submission | **+0.6698 private points** | Combined effect of reconstruction, boosting, temporal fusion and map transfer |
| Best full-validation experiment in the final sweep | **0.620596 occupied IoU** | 20% v2, 30% FB, 50% E2 with a disagreement model |
| Paired gain over the submitted system's local replay | **+0.002481** | Below the pre-existing +0.003 release threshold. The candidate stayed local |

The local metric uses pooled occupied-cell IoU. The precise aggregation used by the platform remains unverified. Platform scores and local IoU therefore have separate columns and separate controls throughout this study.

[Verify the numbers](#verify-the-numbers) · [Experimental history](#experimental-history) · [Evaluation design](#evaluation-design) · [Open hypotheses](#open-hypotheses) · [Reproduction guide](docs/reproduction.md)

## Verify the numbers

With Python 3.12, run the following from the repository root. The first command uses only the standard library and the included aggregate reports.

```bash
python tools/verify_results.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pytest -q cpu_bev
```

The verifier recomputes IoU from TP, FP and FN, checks that split counts add up, compares control predictions by their aggregate counts, and reconstructs the release decision. It also checks that the winner of the eight-way sweep matches the candidate evaluated on the full validation set. The full training and replay paths require authorized access to the competition files, checkpoints and prediction exports. [Setup and input contract](docs/reproduction.md)

## Task and coordinate system

Each observation consists of four calibrated images, a medium and a narrow forward view plus left- and right-forward views. Each camera supplies a 3 × 4 intrinsic matrix and a 4 × 4 car-to-camera transform. The target is a binary grid of **188 longitudinal × 126 lateral cells**, spanning approximately 150 m ahead and 50 m to either side. The nominal resolution is 0.8 m. The CPU warper uses exact cell centers with spacings 150/188 and 100/126 m. Rows point forward and positive lateral coordinates point left.

A cell is free (0), occupied (1) or unknown (255). Unknown cells account for about 81% of validation pixels. The evaluator excludes them from all counts. In particular, a model can change millions of unlabelled decisions with little effect on measured IoU. The submission contains one binary int32 array of shape `(1, 188, 126)` per test frame and the original manifest. [Coordinate transforms](cpu_bev/geometry.py) · [Archive checks](cpu_bev/check_zip.py)

## Evaluation design

Training uses 4,000 frames. Validation contains 1,000 frames and test contains 2,000. The later experiments use a deterministic partition based on the pair of vehicle ID and calendar date. A trip additionally includes ride time. Vehicle-day groups shared with training enter the overlap partition. The remaining groups are sorted by a SHA-256 hash and assigned to the other roles. [Split implementation](cpu_bev/data.py)

| Partition | Frames | Vehicle-days | Role |
|---|---:|---:|---|
| Overlap | 265 | 50 | Fit the CPU correction stage. Score these rows with four grouped out-of-fold predictions |
| Selection | 344 | 144 | Rank checkpoints, features and ensemble weights at a common threshold |
| Calibration | 179 | 72 | Choose a threshold for each frozen configuration |
| Audit | 212 | 72 | Assess the selected candidate |
| Fresh | 735 | 288 | Report the union of selection, calibration and audit |
| Full validation | 1,000 | 338 | Apply the release criterion against the current control |

We pool counts across frames before dividing. Empty frames contribute zero counts. There are 91 entirely unlabelled validation maps.

$$
\operatorname{IoU}_{\text{occupied}} =
\frac{\sum_i TP_i}{\sum_i TP_i + \sum_i FP_i + \sum_i FN_i}.
$$

The last two comparisons use 1,500 paired bootstrap resamples of vehicle-day groups at fixed thresholds. Intervals describe variation across the available groups. They exclude retraining uncertainty and the effect of searching many configurations. Audit has been consulted across successive research cycles. Future claims about generalization need a newly reserved evaluation set, ideally grouped by location. The current split controls vehicle-day overlap while leaving open the possibility of revisiting the same streets. [Uncertainty implementation](cpu_bev/run.py) · [Geographic leakage in online mapping](https://arxiv.org/abs/2312.06420)

## Experimental history

### 1. Establishing a spatial baseline

Predicting every known cell as occupied yielded **0.4459** on full validation. A position-dependent training-set frequency map reached **0.4966** at a threshold of 0.33. This established how much signal came from the geometry of road scenes alone. For the first camera models, the frequency prior was smoothed toward the global occupancy rate with 16 equivalent observations.

The first image pipeline projected calibrated BEV samples into camera features and fused visible views. It drew on the projection strategy in [Simple-BEV](https://arxiv.org/abs/2206.07959) and the residual encoders introduced in [Deep Residual Learning](https://arxiv.org/abs/1512.03385). These early runs used a separate development protocol. Their validation scores belong to that historical series.

| Submitted configuration | Full-val IoU | Public | Private |
|---|---:|---:|---:|
| Small CNN, 896 training frames, 50% spatial prior | 0.5068 | 45.9392 | 47.7630 |
| ImageNet ResNet-18, 896 frames, 25% prior | 0.5250 | 48.6712 | 49.5974 |
| Same checkpoint, threshold 0.425 → 0.400 | 0.5298 | 47.9262 | 49.3227 |
| ResNet-18 fine-tuned on 2,600 frames | 0.5280 | 50.0063 | 50.8458 |
| ResNet-18/34 blend, 75/25, flip inference | 0.5347 | 50.1123 | 50.6835 |

A separate matched 896-frame control reached 0.5086 with random initialization versus 0.5250 with ImageNet weights. The threshold-only submission changed 1,259,122 cells and lost 0.2747 private points. The last ensemble improved full-validation IoU by 0.0067 using rounded scores, yet lost 0.1623 private points. These reversals motivated the later emphasis on grouped estimates and explicit controls. [Early model modules](baselines/)

### 2. Locating the geometric bottleneck

Short ResNet-18 experiments tested learned camera weights, dilated context, stride-8/16 feature fusion, depth-dependent weighting and stereo consistency. Under matched adaptation, the multi-scale encoder reached 0.5193 against 0.5185. Learned view weights reached 0.5168. Stereo reached 0.5243 against a dedicated 0.5241 control. The small differences did not justify carrying all branches forward.

A more diagnostic result came from doubling the forward telephoto input width from 512 to 1,024 pixels. At a fixed checkpoint and threshold, far-range transverse boundary IoU rose from **0.3945 to 0.4061**, while full-grid IoU stayed at **0.5250**. At 60–150 m, 13,365 fewer misses came with 21,661 additional false positives. The project subsequently tracked both error types and evaluated camera priority separately from input resolution. [Far-resolution experiment](baselines/bev_far_resolution.py) · [Camera fusion](baselines/bev_camera_fusion.py)

### 3. Learning to lift image features into BEV

The next family predicts a depth distribution at each feature location and accumulates depth-weighted features into BEV cells. The project evolved from the [initial LSS trainer](train_lss_aidao.py) and [Kaggle implementation](kaggle_lss/) to a ConvNeXt-Base encoder, 384 × 768 inputs and 112 hybrid depth samples. The implementation tests projection, reflection, tensor layout and accumulation. [Lift, Splat, Shoot](https://arxiv.org/abs/2008.05711) · [ConvNeXt](https://arxiv.org/abs/2201.03545) · [v2 model](lss_v2/model.py)

Three model families supplied the final ensemble. Weight triples in this repository always follow the order **v2 / FB / E2**.

| Model | Mechanism | Selection IoU | Threshold |
|---|---|---:|---:|
| [v2](lss_v2/) | Forward projection with a learned depth distribution | 0.622562 | 0.325 |
| [FB](kaggle_fb_bev/) | Lightweight forward and backward view transformation | 0.614585 | 0.365 |
| [E2](lss_v2_depth_distill/) | Soft depth supervision from a metric Depth Anything 3 teacher | 0.625659 | 0.365 |
| Probability ensemble, 45/25/30 | Weighted arithmetic mean | **0.637606** | 0.365 |

The individual thresholds differ, so the more informative comparison removes one model at a time at a common ensemble threshold. The model families draw on [FB-BEV](https://arxiv.org/abs/2308.02236), [BEVDepth](https://arxiv.org/abs/2206.10092) and [Depth Anything 3](https://arxiv.org/abs/2511.10647). This project evaluates a two-dimensional static grid on its own splits. The linked papers address related tasks under different protocols.

Additional branches cover [BEV augmentation](lss_v2_bda/), a [camera-conditioned head](lss_v2_camhead/) and a [512 × 1,024 training pilot](lss_v2_512/). The last pilot recorded 0.5713 on selection at threshold 0.32 after one epoch. It remains an unfinished run.

### 4. Probability fusion and the first CPU submission

| Platform experiment | Public | Private |
|---|---:|---:|
| Probability averaging, 45/25/30 at 0.365 | 58.3640 | 58.1580 |
| Logit averaging at 0.325 | 58.0280 | 58.0540 |
| **Reconstructed confidence and CPU correction** | **58.9245** | **58.8278** |

Logit averaging had improved local full-validation IoU by about 0.0012. The reversal on the platform led to a practical release rule of at least +0.003 on full validation over the current submission replay, together with a positive audit change. This is a project decision heuristic. The platform values come from the competition run log. Public readers can check the stored aggregate comparisons independently.

A truncated export shaped the original CPU pipeline. We retained v2 probabilities and a binary mask of the three-model ensemble. A regression model estimated confidence from v2, the mask and nearby cells while preserving every original binary decision at 0.365. The correction stage was trained on the available continuous 65/35 mixture of v2 and FB. Later experiments recovered all six model/split exports and measured the cost of that approximation.

```mermaid
flowchart TD
    A[Four calibrated views] --> B[v2 / FB / E2]
    B --> C[45/25/30 decisions and v2 probabilities]
    C --> D[Reconstructed confidence]
    D --> E[Cell-wise correction]
    F[Training maps and frozen image features] --> E
    D --> G[Within-trip registration]
    D --> H[Retrieve and align training places]
    E --> I[Fused occupancy probabilities]
    G --> I
    H --> I
    I --> J[Threshold 0.385 and binary grids]
```

- **Scene context.** Three frozen ResNet-50 feature levels feed a kernel ridge model trained on 4,000 training maps. It estimates coarse known and occupied fractions separately on a 12 × 18 grid. A histogram gradient booster uses scene residuals, local contrasts, coordinates and metadata. It sees a seeded 20% sample of known overlap cells and contributes half the probability in the 0.10–0.70 band. [Implementation](cpu_bev/correct.py)
- **Time.** The pipeline estimates planar translation and yaw between adjacent probability maps within 10 seconds of the same trip. Fusion favors a closer view and downweights contradictory cells. Both earlier and later frames can contribute. This is an offline evaluation. [Registration](cpu_bev/geometry.py) · [Temporal fusion](cpu_bev/refine.py)
- **Repeated locations.** ORB votes and frozen image embeddings retrieve training candidates. RootSIFT correspondences, calibrated rays and map agreement support pose selection. Accepted training labels contribute 28% in fully supported cells. The filter accepted 193 of 1,000 validation frames in the original proxy run and 919 of 2,000 test frames. The difference in coverage limits transfer estimates. [Visual matching](cpu_bev/places.py) · [Alignment](cpu_bev/align.py) · [Neural Map Prior](https://arxiv.org/abs/2304.08481)

On the original 65/35 proxy, the reconstructed route moved full-validation IoU from 0.607374 to 0.611766. Direct access to the two continuous predictions in a separate pipeline yielded 0.613031. These comparisons predate access to the complete three-model exports. [Proxy replay](results/local_mask_full.json) · [Continuous proxy](results/final_proxy.json)

### 5. CPU ablations and negative results

The following experiments share the 344-frame selection split and use the two-model proxy. Most comparisons use a fixed 0.385 threshold. Each report specifies its local control. Gains from different rows cannot be added.

| Intervention | Observation | Evidence |
|---|---|---|
| Group weighting | Equal total weight per vehicle-day improved four paired cell samples by 0.001053 on average. A booster weight of 0.5 beat 0, 0.25, 0.75 and 1.0 | [Weight sweep](results/stack.json) |
| Temporal coverage | Extending the window to 20 s increased coverage from 64 to 103 frames and added 0.000072 IoU. Learned temporal correction lost 0.000433 | [Temporal study](results/research.json) |
| Ray geometry | Sampling along rays, averaging four group-balanced fits and relaxing place selection reached 0.631565 | [Ray study](cpu_bev/research.py) |
| Polar geometry and camera priority | First persistent crossings along 513 rays, contour features and telephoto priority reached 0.632023 together | [Ablations](results/priority.json) |
| Projected appearance | Texture, camera-centered rays and gradient-based depth shifts all fell short of 0.632023 | [Follow-up](results/followup.json) |
| Four-view place confirmation | Requiring confirmation from the telephoto camera and another view increased coverage from 68 to 86 frames and reached 0.632100. Broader retrieval reached 97 frames but reduced IoU | [Revisits](results/revisit.json) |
| Two-stage correction | Out-of-fold estimates of homogeneous free space added 0.000021. Component shape and boundary prediction showed no consistent gain | [Specialists](results/specialists.json) |

**What did camera priority actually change?** Projecting a 1.5 m column into all four cameras gave a pixel-height score with an image-border penalty. Giving the telephoto view priority improved overall selection IoU from 0.631565 to 0.631758. In the 41,287 cells where the selected camera changed, IoU fell from 0.665018 to 0.664757 relative to automatic selection. Retraining the booster changes decisions elsewhere, so the overall improvement alone cannot establish a causal benefit of forcing one camera. [Range analysis](results/camera_ranges.json) · [Visibility-aware view selection](https://arxiv.org/abs/2302.07182)

**Where do errors occur?** In one proxy run, 399,627 of 1,678,996 known cells had both labels in a 3 × 3 neighborhood. They accounted for 45.3% of errors despite representing 23.8% of known cells. This diagnostic uses ground truth after inference. The first-crossing features use predicted probabilities. They are inspired by the ray-based treatment of occupancy in [SparseOcc](https://arxiv.org/abs/2312.17118). [Region counts](results/error_regions.json)

### 6. Recovering the full ensemble and testing disagreement

The partial E2 export yielded 1,546 complete test maps. They matched the prefix of the later full export exactly. The completed arithmetic blend reproduced all **47,376,000** archived test decisions. Separately, replaying the CPU submission from the binary ensemble and v2 reproduced every final decision. Test exports lacked explicit frame IDs for FB and E2, so the joint replay provides an indirect order check. [Replay counts](results/baseline_replay.json) · [Submission integrity](results/submission_check.json)

Removing one model and renormalizing the remaining weights at 0.365 provided a direct estimate of complementarity on selection.

| Selection experiment | IoU | Change from 45/25/30 |
|---|---:|---:|
| All three | 0.637606 | — |
| Exclude v2 | 0.638186 | +0.000580 |
| Exclude FB | 0.633954 | −0.003652 |
| Exclude E2 | 0.628604 | −0.009002 |

The individual binary predictions disagreed on 353,418 known cells. They shared 158,769 false positives and 71,431 misses. The next experiment added all three probabilities, their pairwise differences and their range to the existing booster. At the common output threshold of 0.385, the reconstructed control reached 0.637035, the direct blend reached 0.638850 and the disagreement model reached 0.640166. [Model ablations and counts](results/baseline_ablation_452530.json)

### 7. The frozen weight sweep and release decision

Eight mixtures were tested inside the disagreement pipeline. Each used the same sampled training cells and registration poses. The three configurations with a 20% v2 share differed by less than 0.00009 on selection. The point estimate selected **20/30/50** for full validation. [All eight trials](results/sweep_weights_452530.json)

| Split | Replayed CPU control | Disagreement 45/25/30 | Disagreement 20/30/50 | Last column vs. control |
|---|---:|---:|---:|---:|
| Selection | 0.637035 | 0.640626 | 0.643110 | +0.006075 |
| Calibration | 0.632476 | 0.630747 | 0.631596 | −0.000880 |
| Audit | 0.597676 | **0.601548** | 0.600822 | +0.003146 |
| Overlap | 0.595781 | 0.597549 | 0.595017 | −0.000764 |
| Fresh | 0.625198 | 0.627596 | 0.628783 | +0.003585 |
| **Full validation** | **0.618116** | **0.620328** | **0.620596** | **+0.002481** |

Calibration chose 0.385 for the control, 0.380 for the first disagreement model and 0.385 for the final mixture. The 20/30/50 candidate removed 30,526 false positives and added 12,009 misses on full validation. The 95% paired interval for its gain was −0.000195 to +0.005542. Its smaller improvement on overlap deserves particular attention because 970 of 2,000 test frames share a vehicle-day with training. Both candidates remained below the full-validation release threshold.

![Group bootstrap intervals for both disagreement models relative to the CPU control](docs/validation.png)

The plot uses percentage points, with zero indicating parity. The dashed line marks the decision criterion applied to the full-validation point estimate. Fresh and full validation aggregate the preceding partitions. [45/25/30 report](results/baseline_disagreement_full_452530.json) · [20/30/50 report](results/validation_203050.json) · [Plot source](tools/plot_results.py)

## Open hypotheses

The longer-term target is 65 private points. The gap to the best submitted result is 6.1722 points. The experiments above provide no reliable conversion from validation improvements to that target. The next studies should establish where additional observations or supervision change the errors shared by all three models.

| Priority | Hypothesis and controlled comparison | Evidence needed to continue |
|---|---|---|
| 1. Geographic generalization | Retrieval gains depend on route overlap. Reserve entire place clusters before fitting any component. Compare image-only, temporal-only and retrieval-enabled variants on matched and unmatched routes. [Mapping leakage](https://arxiv.org/abs/2312.06420) | Report retrieval precision from manually verified pairs, coverage and IoU by route. Quantify the gap between vehicle-day and location holdouts |
| 2. Cross-trip consistency | Repeated views can correct shared misses. Match predictions across trips, estimate pose, fuse once and reject uncertain alignments. Compare with the existing within-trip window and a causal past-only variant. [BEVFormer](https://arxiv.org/abs/2203.17270) | Measure net FP/FN at 60–150 m, jitter sensitivity and whole-split gain. Keep query labels outside retrieval |
| 3. Camera contribution before fusion | A narrow view may help when the feature map resolves the obstacle. Compare baseline LSS, soft visibility weights, increased far resolution and their combination with matched training budgets | Require a paired full-grid improvement alongside the far-boundary result. Record latency, memory and sensitivity to missing cameras |
| 4. Depth and boundary supervision | Distillation may help more when concentrated on depth-ambiguous rays. Compare occupancy-only, existing E2, confidence-weighted depth and soft targets on known boundaries | Measure teacher coverage, range-specific misses and calibration. Exclude unknown targets from boundary construction |
| 5. Encoder diversity | A self-supervised encoder could resolve errors common to the ConvNeXt family. Start with frozen features, then compare matched updates and ensemble contribution. [DINOv2](https://arxiv.org/abs/2304.07193) | Compare the rate of shared mistakes and the incremental benefit over a recalibrated three-model control. Include compute cost |
| 6. Pseudo-labels | Agreement between diverse teachers may supply useful supervision in weakly covered regions. Test confidence filtering on held-out labelled drives first | Compare against the same supervised schedule. Report coverage and precision by distance, plus separate results on unseen routes |

## Repository map

| Path | Contents |
|---|---|
| [baselines/](baselines/) | Early projection, ResNet, context, stereo and camera ablation modules |
| [kaggle_lss/](kaggle_lss/) and [lss_v2/](lss_v2/) | Initial and ConvNeXt-based lift-splat training code |
| [kaggle_fb_bev/](kaggle_fb_bev/) | Forward/backward projection variant and EMA utilities |
| [lss_v2_depth_distill/](lss_v2_depth_distill/) | Teacher cache, student, depth targets, experiment definitions and tests |
| [lss_v2_bda/](lss_v2_bda/), [lss_v2_camhead/](lss_v2_camhead/), [lss_v2_512/](lss_v2_512/) | Augmentation, camera head and high-resolution branches |
| [cpu_bev/](cpu_bev/) | Evaluation, registration, place retrieval, confidence reconstruction and CPU ablations |
| [research/](research/) | Geometry, sampling and calibration diagnostics, plus regression tests |
| [results/](results/) and [tools/](tools/) | Fixed aggregate reports, independent arithmetic checks and the figure generator |
| [docs/](docs/) | Reproduction instructions and figure |

The public snapshot contains source code and aggregate measurements. Competition images, labels, individual predictions, account credentials, model checkpoints and submission archives stay outside the distribution. Paper links identify the origin of specific ideas. Competition scores are observations from this project.
