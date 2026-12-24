# When does a stronger camera model improve the map?

[Overview](../README.md) · [Early experiments](early-experiments.md) · [Aggregate evidence](../results/study.json) · [Reproduction](reproduction.md)

A model can improve on cells that an ensemble already gets right. It can also reproduce errors already present in the ensemble. This study tracks three measurements separately — a camera head on its visible region, the change after adding it to a complete system, and the reported result on the competition platform.

The final experiment illustrates the distinction. The K68 head beat K66 by **1.733 percentage points** on their common support. Given seven preceding corrections, incorporating K68 added **0.072 points** to the whole map. The full eight-step change was **+0.605 points** on validation. No platform result is available for this candidate.

## Evidence and evaluation

The [first phase](early-experiments.md) covers the spatial prior, camera geometry, learned lifting, depth distillation and CPU experiments. The following 15 rounds start at C21.5. A **C** identifier refers to a candidate system and **K** to a camera model. The table lists milestones with recorded platform scores and the final local candidate. Unreported trials are omitted. Public and private are historical observations from the experiment records. The C65 and C67 associations follow the sequence of reported results. These scores cannot be reconstructed from validation counts.

| System | Pooled validation IoU, % | Public | Private |
|---|---:|---:|---:|
| C21.5 | 62.2990 | 58.5414 | 58.9497 |
| C47 | 62.8133 | 58.9308 | 60.0381 |
| C49 | 62.8329 | 58.9842 | 60.0358 |
| C50 | 63.0184 | 58.9788 | 60.1962 |
| C51 | 63.1928 | 58.6682 | 60.2130 |
| C54 | 63.6780 | 58.2639 | 59.8847 |
| C55 | 63.4504 | 58.8287 | 60.4153 |
| C58 | 63.5649 | 58.8175 | 60.4604 |
| C59 | 63.7311 | 59.0856 | 60.9072 |
| C60 | 63.7898 | 59.2169 | 61.0536 |
| C61 | 63.9425 | 59.2397 | 61.0876 |
| C65 | 64.6766 | 59.5519 | 61.3898 |
| C66 | 64.8640 | 59.7111 | 61.5260 |
| C67 | 64.9300 | 59.7407 | 61.5374 |
| C68 | 65.5352 | — | — |

For C47, C49, C50, C51 and C54, only rounded validation scores are included. For the other rows [the verifier](../tools/verify_study.py) reconstructs occupied IoU from confusion counts. Deltas below are computed before rounding and expressed in percentage points (pp).

**Denominator.** In 1,000 validation maps, 4,584,205 of 23,688,000 cells have known labels. The pooled metric is $J=\sum TP / \sum(TP+FP+FN)$ over known cells. The frame average gives each of the 909 frames with nonempty union equal weight. A gain concentrated in densely labelled scenes can look smaller under the second metric. The platform aggregation is unknown.

**Data reuse.** There are 265 frames whose vehicle and calendar day also occur in training. The other 735 were originally partitioned into selection (344), calibration (179) and audit (212). Repeated model selection consumed the independence of the audit split. Later methods additionally use other labelled validation drives as references. Filtering out the query trip prevents direct self-matching, but leaves dependencies between estimates. Treat the late validation results as exploratory.

## Research trajectory

### Rounds 1–2 · Can local selection predict transfer?

A C38.2 and C40 combination improved selection by 0.2878 pp over C21.5. Calibration fell by 0.2144 pp and audit fell by 0.0598 pp. The full gain was just 0.0550 pp. A second visual variant gained 0.1361 pp on selection and lost 0.2915 pp on calibration plus audit. Both experiments supported keeping the reference and evaluating by drive.

### Rounds 3–6 · Which priors survive a change of fleet?

C47 used nearby dates for the same vehicle. Subsequent variants refined map transfer, camera configuration, capture phase and visibility along rays. **C54 → C55 reversed the ranking.** More selective corrections lowered validation from 63.6780 to 63.4504, while public rose from 58.2639 to 58.8287 and private from 59.8847 to 60.4153. This ruled out selecting solely by pooled validation for this series.

A dataset-specific exception matters here. An early cohort of 235 test frames was assigned occupied everywhere based on 28 early training masks and only two labelled validation examples. A further 99 test frames belonged to a distinct August 2021 capture regime. Later changes preserved the existing predictions on these 334 test and three validation frames. This rule relies on annotation conventions and has very little validation support. It should be re-evaluated before transfer to a different fleet.

### Rounds 7–10 · What repeats across drives?

- **7.** Side-camera features and ray context preceded C58. C59 used a training gallery of repeated places. The public change from C58 to C59 was +0.2681.
- **8.** Improved matching and a forward-view head were explored. C61 expanded the reference pool to labelled validation drives, excluding the same trip and duplicates. This changed what local evaluation measured.
- **9.** C65 connected scenes both directly and through training references. Compared with C61 the gain was 0.7340 pp locally and 0.3122 points on public.
- **10.** C66 combined a four-view DINOv2 model with regional corrections. The next 0.1874 pp locally corresponded to 0.1592 points on public.

### Rounds 11–14 · Why did a good error detector fail?

An auxiliary annotation-availability experiment gained 0.4401 pp in one run and lost 0.5786 pp with another seed. A texture model lost 0.3349 pp on linked trips. A more revealing failure came from a detector fitted on 1,946,661 out-of-fold training points.

| Cells flagged as missed by the visual model | Cells | Actually occupied |
|---|---:|---:|
| All flagged | 10,497 | 34.72% |
| C66 already predicted occupied | 4,856 | 56.36% |
| C66 predicted free | 5,641 | 16.08% |

For a proposed change from free to occupied, let $p$ be the probability that the cell is occupied. A true positive increases the intersection by one. A false positive increases the union by one. Holding the original ratio $J$ fixed, the expected change in intersection minus $J$ times the change in union is $p-J(1-p)$. Thus a batch needs mean precision above $J/(1+J)$ to improve the ratio of expected counts. At $J=0.6493$ this is about **39.37%**. The actionable subset reached just 16.08%. A tested correction added 741 TP alongside 3,700 FP. This calculation explains why conditioning on the ensemble decision is essential.

The C67 score is uncalibrated and uses a separate empirical threshold of 0.36. C67 combined other-drive evidence and local corrections for +0.0661 pp over C66 on validation and +0.0296 points on public.

## Round 15 · C68 step by step

The order below is part of the experiment. A row measures the change **given all preceding rows**. Several steps read earlier score fields. The increments cannot be interpreted as independent effects or added in a different order.

| Step | Added signal | Increment, pp | Total vs C67, pp | Frame mean, % |
|---:|---|---:|---:|---:|
| 1 | history | +0.09309 | +0.09309 | 63.8305 |
| 2 | phase | +0.01403 | +0.10712 | 63.8450 |
| 3 | local | +0.05009 | +0.15720 | 63.9138 |
| 4 | boundary | +0.02230 | +0.17950 | 63.9413 |
| 5 | temporal | +0.04029 | +0.21979 | 63.9509 |
| 6 | retrieval | +0.17124 | +0.39104 | 64.0443 |
| 7 | consensus | +0.14168 | +0.53271 | 64.0968 |
| 8 | pyramid | +0.07248 | +0.60519 | 64.1782 |

### From a drive to a local correction

1. Estimate broad bias in 21 lateral bands using C59 errors from other validation trips and out-of-fold visual errors from training. Weight references by appearance, capture phase and time.
2. Adjust the 2021 phase bias, reinforce local agreement across cameras, then use 3 × 3 neighbourhoods to reconsider isolated obstacles. Add temporal evidence from labelled training drives on other dates.
3. In the [gallery](../research/gallery.py), exclude the query vehicle and trip. For a known donor cell with C59 score $s$ and label $y$, use residual $y-s-0.033$ with weight $\max(0,1-|s-0.36|/0.22)$. Unknown cells have weight zero. Pool into 10 × 9 tiles and compare local BEV patches around each tile.
4. Mix three estimates with weights 0.4, 0.3 and 0.3. They use visual and colour similarity with 15-day decay, appearance and layout without time decay, and a frame-centred residual with 90-day decay. Scale the mixture by 0.4 and clip to ±0.055. The late gallery targets scenes from 2023 onwards.
5. Let $h$ be the sum of corrections through retrieval and $r$ the retrieval component. Add $0.6h$ when $r(h-r)>0$ and $0.2h$ otherwise, clipping this addition to ±0.08.

### Four-view projection and ray context

The [K68 head](../research/ray_pyramid.py) consumes frozen [DINOv2-S/14](https://arxiv.org/abs/2304.07193) features from blocks 7 and 12 on 336 × 672 images. Each level is whitened and reduced to 48 channels using the first 48 training frames. The head projects BEV points at heights of 0, 1.2 and 2.7 m into the cameras. It combines mean, variance and offset samples across visible views. A coarse spatial pyramid supplies neighbourhood context. Six samples along each ray provide radial context before subpixel decoding.

The head has 250,352 parameters with the default settings. Occupancy uses masked binary cross-entropy plus 0.18 times a soft local Jaccard loss on 16 × 16 windows. A second output predicts annotation availability with weight 0.28. Unknown cells supervise only the availability output. Neither loss supervises invisible cells.

Training used 3,975 labelled training frames and 18 epochs on two T4 GPUs. Epoch 5 was selected on validation. The previous K66 system used three models with vehicle exclusions. Architecture, training support and selection all differ, so the comparison measures a bundled change.

| Common camera support | Frames | Known cells | K68 − K66, pp | Recorded 95% interval, pp |
|---|---:|---:|---:|---:|
| All | 1,000 | 4,569,408 | +1.733 | [+0.462, +3.018] |
| Same vehicle-day in training | 265 | 1,109,926 | +2.598 | [+0.400, +4.250] |
| No shared vehicle-day | 735 | 3,459,482 | +1.460 | [+0.253, +2.753] |
| Also exclude 30-minute neighbours and known training place matches | 544 | 2,716,330 | +1.295 | [+0.198, +2.541] |
| Seven-day separation subset | 290 | 1,685,325 | +0.754 | [−0.920, +2.359] |

On the full common support K66 scored 57.1544% and K68 scored 58.8872%. The final system uses this signal selectively. The near range requires predicted annotation support and agreement across model versions. Farther away, the change from epoch 4 must agree with the preceding corrections on eligible recent drives. This helps explain why the improvement on the full ensemble is smaller.

## Robustness and remaining uncertainty

C68 corrected 77,899 errors and introduced 50,511 on known cells. False positives dropped from 703,697 to 672,477. False negatives rose from 259,877 to 263,709. Frame IoU improved on 525 frames, declined on 371 and stayed equal on 13. The frame mean moved from 63.7898% to 64.1782%.

| Paired resampling unit | Groups | 95% interval for C68 − C67, pp |
|---|---:|---:|
| Vehicle | 59 | [+0.264, +1.001] |
| Connected drives by place | 257 | [+0.317, +1.039] |
| Broader links including vehicle and capture phase | 22 | [−0.303, +0.669] |

Each bootstrap used 10,000 paired draws. The largest broad group contains 885 of 1,000 frames. Under this grouping there is little independent information and the interval spans zero. The intervals do not account for repeated model selection.

- **Donor restrictions.** Recomputing history and gallery without same-day donors left +0.432 pp. Past-only donors left +0.418 pp. Requiring a gap over seven days for history and different dates for the gallery left +0.369 pp. Other sources, including C67, stayed fixed. These checks cannot establish independence of the entire system.
- **Direction control.** Reversing the gallery residual changed its incremental gain from +0.171 to −0.324 pp. None of 200 random sign trials reached the observed gain. This is an exploratory check after selection.
- **Composition.** Reweighting changes by year cohort, distance and decision direction to match test frequencies gave +0.432 pp. This stress test uses no test labels and cannot predict the public score.
- **Implementation check.** A cache audit found 264 missing descriptors among 729 eligible test scenes. Features were regenerated. The [gallery regression tests](../research/tests/test_gallery.py) reject zero visual descriptors to avoid silently treating absent features as observations.

**Most informative follow-up.** Given the risk of [geographic leakage](https://arxiv.org/abs/2312.06420), reserve complete unseen route groups before training, keep all labelled references on the training side, and compare heads on identical training folds. Freeze the threshold and combination rule before inspecting the held-out groups. Report head IoU and incremental map IoU together. This would separate improvement on familiar routes from transfer to genuinely new drives.
