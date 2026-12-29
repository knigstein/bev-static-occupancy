# What is hidden behind a vehicle, and where should we look next?

**English** · [Русский](report.ru.md) · 29 December 2026 &nbsp; | &nbsp; [Overview](../README.md) · [Reproduction](reproduction.md) · [Tables](../results/)

## 1. Research question and findings

**Can past sensor measurements, road geometry and the movement of nearby vehicles tell us where a static obstacle might be when direct evidence is weak?**

The clearest result concerns the next measurement. Given one direction to inspect in a later scan, the learning objective affects whether we measure something familiar or reach an object missing from the current annotations. The experiment offers little evidence that we can reliably reconstruct hidden occupancy or infer a driver's intentions.

![Two policies choose a single sector before a blocking van moves past a cone.](figures/overview.svg)

*Figure 1. Illustrative road scene. At decision time the candidate cell has no usable return. Point locations in the next recorded scan are used for scoring.*

Across 5,950 nuScenes queries the policy trained to find new objects reached **297 of 985** eligible new objects. Training on any static return reached **204**. The policies disagreed on 239 objects, with 166 gains and 73 losses. The same change reduced the count of static cell–frame pairs covered from 1,849 to 1,681 out of 7,897. [Paired comparisons](../results/priority.csv)

**The denominator changes the conclusion.** The 985 objects are selected for having at least one eligible future point in the search area. In a separate evaluation we include every new object whose centre lies in that area, even if no point ever reaches it at the evaluation scan. Of these 1,877 objects, only 831 have an eligible point anywhere in the mask. The selected sector reaches **262 of 1,877 (14.0%)** versus 180 (9.6%). Another 154 objects contribute a point in the mask while their centre falls outside it, 70 beyond the grid and 84 in excluded cells. This accounts for the different numerators. [Point-level audit](../results/witness.csv)

### Measurements and splits

- **Data.** We aligned 10,199 archived sparse scans with 34,149 [nuScenes](https://www.nuscenes.org/nuscenes) keyframes in 850 scenes from 68 recording logs. Each of 6,800 queries has two previous measurements. The next-scan study uses 5,950 queries with nominal gaps of 1 or 1.5 s. We excluded 850 with a 2.5 s gap.
- **Inputs.** A 20 × 16 grid spans 6–46 m forward and 16 m to either side. Each cell is 2 × 2 m. We use LiDAR rings 15, 19, 21 and 23 and accepted returns from five radars. Elevated points lie beyond 3 m horizontally with height 0.30–2.50 m in ego coordinates. Low points have height from −0.50 m up to 0.30 m, excluding the upper endpoint. The latest sensor timestamp sets the input cutoff, at most 37.493 ms from the LiDAR frame for these queries. We did not measure compute latency. The camera competition uses a separate task and metric.
- **Labels.** Cones, barriers and vehicles marked parked count as static. A missing target label leaves occupancy unknown. A new ID has no annotation in this recorded scene up to and including the decision. It may have existed earlier in the physical world.
- **Validation.** An initial comparison held out 14 logs. Later exploratory tests used five folds grouped by complete logs within cities. Each prediction came from a model trained on other logs. These analyses reuse scenes explored earlier and roads can recur across logs. City transfer trains exclusively in the other city. Sensors, routes and capture conditions can change together.
- **External data.** [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) supplied only poses, annotations and point counts. We used 150 validation and 700 training sequences as two evaluation samples. We did not fit models on AV2 or test the raw-return sector policy there.
- **Uncertainty.** We resampled whole recordings within cities or whole AV2 sequences in 5,000 paired replicates. The two original contrasts use 97.5% intervals and their secondary families use 98.75% or 98.33%. Other intervals are 95%, conditional on fitted models, without a global adjustment across exploratory analyses. The [study plans](../protocols/plans.sha256) are local records made at successive stages. They were never publicly preregistered.

### Model and decision

[Cell features](../experiments/features.py) include distances and offsets to nearby returns, the drivable-area boundary and evidence of a closer elevated point. Ego poses align the two preceding scans. [Gradient boosting](../experiments/fit.py) uses 95 trees with up to 15 leaves each. We retain every positive and sample one sixth of the negatives with a shared random mask. Different labels can still select different training rows. The score adjustment `p / (6 − 5p)` accounts for sampling. We make no claim of calibrated risk.

For the [sector experiment](../experiments/sensor.py) we exclude cells with a current high, low or accepted radar point. A high point must be at least 2 m closer than the centre in the same or a neighbouring rounded degree of azimuth. A wall or a coincidental alignment can satisfy this rule. There are 773,558 candidates across 5,949 queries. All 5,950 queries remain in the evaluation. Other vehicles' annotated boxes, identities and trajectories do not enter this ranking.

We extrapolate ego velocity to estimate the next LiDAR origin. In axes stabilised to the original heading we sum cell scores in each of 24 equal azimuth sectors and choose the highest sum. To score it we compute each future point's direction from the recorded future origin. A hit requires an elevated point in the chosen sector, inside a candidate cell and inside the appropriate upright oriented 3D annotation box. A single object can contribute to several cells but counts only once in the ID metric. [Implementation](../experiments/priority.py)

A separate [two-head convolutional model](../experiments/neural.py) checks the earlier centre-ranking task. It uses 24 channels, three 3 × 3 layers and output maps for current and future centres. Four feature sets, five folds and three initialisations produced 60 fits of ten epochs each. All reported single-sector decisions use trees.

## 2. Related work

| Research area | What carries over to this study |
|---|---|
| [People as Sensors](https://arxiv.org/abs/1711.01022), [GOFI](https://arxiv.org/abs/2108.02530), [Itkina et al.](https://arxiv.org/abs/2109.02173) | Driver behaviour can inform hypotheses about hidden objects. Our question concerns the additional information in a change of motion after accounting for position, velocity, history and road geometry. |
| [BiVO](https://arxiv.org/abs/2210.14584), [Scene Informer](https://arxiv.org/abs/2309.13893), [MatchInformer](https://arxiv.org/abs/2601.21504) | Occluded-agent inference and matching have direct precedents. Our analysis separates unique objects from repeated observations. |
| [Roadwork memory](https://arxiv.org/abs/2101.06865), [Occupancy Flow Fields](https://arxiv.org/abs/2203.03875), [SCATR](https://arxiv.org/abs/2603.01485) | Past observations and new arrivals compete for attention. We hold the number of checks per group fixed to distinguish reallocation from ranking changes. |
| [Wang et al.](https://publikationen.bibliothek.kit.edu/1000129306/151795724#page=4), [Zhang and Fisac](https://roboticsproceedings.org/rss17/p066.pdf#page=7), [Khurana et al.](https://arxiv.org/abs/2302.13130) | Forecasting visibility and evaluating future LiDAR observations motivate separate tests for an open ray, a measured return and a return from the original blocker. |
| [Adaptive LiDAR Scanning](https://arxiv.org/abs/2508.01562), [CARE](https://arxiv.org/abs/2608.24282) | CARE already studies allocating beams between track maintenance and first observations, including stationary vehicles and detector evaluation. Our narrower test compares learning objectives with the same input types and includes cones and barriers. |
| [nuScenes schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md), [annotation instructions](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/instructions_nuscenes.md), [geographic overlap](https://arxiv.org/abs/2312.06420) | Annotation time, physical presence and sensor visibility differ. Route separation matters when assessing generalisation. |

The [extended reading notes](literature.md) cover industrial work, patents and the limits of these comparisons. A patent alone does not establish deployment. We make no claim of historical priority.

## 3. What each experiment tells us

### 3.1. One direction to inspect

A van can be an easy target for a second measurement. If we reward every static return, another hit on its rear door can be just as valuable to the model as the first point on a cone behind it. The [objective comparison](../results/priority.csv) changes the reward while preserving the input types and sector budget.

| Training target or scoring rule | All static cell–frames / 7,897 | Reachable new IDs / 985 | Strict subset / 430 |
|---|---:|---:|---:|
| Low surface | 1,444 | 233 | 86 |
| Any static return | 1,849 | 204 | 73 |
| Exclude current static centres from the positive targets | 1,781 | 194 | 72 |
| Exclude current footprints with a 0.5 m buffer | 1,775 | 247 | 85 |
| Return from a new ID | 1,681 | **297** | **108** |
| Any static score plus twice the new-ID score | 1,896 | 249 | 95 |

The strict group has no elevated LiDAR or accepted radar point in the cell or in the future footprint enlarged by 0.5 m across the current and two previous archived scans. We check the stored field of view. Low points nearby remain possible. The mixture gained 45 new IDs and 47 static cell–frames over training for all static returns. The interval for the latter change spans zero (−0.05 to +1.23 percentage points). We explored the weights on familiar recordings. [Plan](../protocols/priority_plan.md)

### 3.2. Transfer, point support and timing

![Gains on eight overlapping evaluation groups, with paired recording intervals](figures/transfer.svg)

*Figure 2. Within each row, both policies have the same search area and one sector. Dots show the change in coverage in percentage points for the new-ID objective relative to any static return. Lines are paired 95% intervals. The groups overlap.*

- **Dependence on individual drives.** Coverage improved in 34 logs, decreased in 12 and tied in 22. Leaving out one log at a time gave +8.41 to +10.02 percentage points. Boston contributed 210 versus 150 of 636 objects and Singapore 87 versus 54 of 349. [Recording counts](../results/logs/priority_logs.csv.gz)
- **Stronger baselines.** Choosing the sector with most candidates covered 237 objects. Location and ego motion within the same sensor mask reached 234. Adding the map and current scan reached 269, then history reached 297. [City transfer](../results/priority_city.csv) gave 237, 234, 223 and 223 respectively. The low-surface objective reached 251 across cities.
- **Alternate rings.** In 2,550 queries the [original rings](../results/priority_same.csv) gave 135 versus 86 of 503. Replacing only the evaluation returns with [rings 14, 18, 20 and 22](../results/priority_other.csv) gave 100 versus 59 of 379. The decisions and candidate mask stayed fixed. [Across cities](../results/priority_city_other.csv) the latter comparison gave 82 versus 68 with an interval spanning zero.
- **Training rows.** Retaining all negatives for both objectives gave 284 versus 192 of 985, a difference of +9.34 percentage points [4.27, 14.16]. In the strict group it gave 107 versus 76 of 430. [Sampling check](../results/witness.csv)
- **Timing.** For 648 of 985 objects the first annotation occurs between the decision and the evaluated scan. Only 337 first appear exactly at that scan. On those 337, coverage rose from 70 to 104 within cities, but changed from 74 to 71 across cities, where location alone reached 88.
- **More than one point.** Only 477 of 985 objects offered at least three eligible points anywhere. Requiring three selected points gave 128 versus 87 of 985. With exact first annotation at the scan this became 26 versus 22 of 337, below the location control at 33. [Point counts](../results/witness.csv)
- **Change of budget.** Ten cells instead of one sector gave 241 versus 189 new objects, with static coverage falling from 3,646 to 1,737 cell–frames. City transfer gave 175 versus 195. A sector spans multiple ranges, so ten cells and a sector may have different costs on real hardware.

### 3.3. Why memory can hurt

The initial task chose ten cells per frame to cover current static centres. A candidate had no elevated LiDAR or accepted radar point, but could have a low point. There were 11,912 positives among 1,813,758 candidates. A centre required support from the full LiDAR now or in the next four keyframes on the same static object with at most 0.75 m of centre drift. On the [held-out recordings](../results/held_contrasts.csv) memory gained 62 hits, from 880 to 942 of 2,384.

![Prior evidence accounts for gains in centre ranking and repeated measurements of the blocker account for gains in a separate sector experiment](figures/mechanism.svg)

*Figure 3. The panels have different tasks and scales. Left, extra current centres covered after adding two earlier scans. Right, extra static cell–frame hits when training for static instead of low returns on a separate mask based on annotated vehicles.*

Across [five folds](../results/fold_mechanism.csv) total hits rose from 4,111 to 4,292. The model assigned 18,452 checks to places with prior evidence, up from 10,043. Cells with no previous high or radar point lost 120 hits. Holding each group's original number of checks fixed within each frame and reranking with history gave 2,633 in that group versus 2,588 originally. Reallocation explained much of the loss. Evidence for a ranking benefit alone was inconclusive.

The [CNN](../results/cnn_oof_mechanism.csv) gained 169, lost 192 and lost 25 in the same three groups. Even at the old allocation, the second group lost 79. [Across replications](../results/replications.csv) the overall change was +1.52 percentage points for boosting and −0.40 for the CNN ensemble. With all negatives retained on the held fold the boosting effect was +0.25 [−0.90, 1.59].

A [future-centre test](../results/fold_test.csv) required a stable new ID, three future points on at least one frame and no recent elevated or radar evidence. It gave 160 versus 93 of 855. Training for a newly occupied centre location without requiring a new ID gave 154. The difference between 160 and 154 was inconclusive. In [112 geometrically occluded cases](../results/fold_rays.csv) both the early prediction model and location control reached 17. The [CNN ensemble](../results/cnn_oof_rays.csv) reached 20.

### 3.4. What a neighbouring vehicle reveals

**Manoeuvres.** With annotation-derived tracks, adding changes of speed and heading to position and velocity gave 950 versus 936 of 2,384 on the held task, +0.59 percentage points [−0.06, 1.33]. Across folds the counts were 4,235 versus 4,240. On 855 future objects the CNN reached 179 versus 161, but zeroing the acceleration inputs in the fitted model gave 188. Only 15 targets in six scenes met the [approach and manoeuvre criteria](../results/exposure.csv).

**Opening a line of sight.** In 344,949 cells a ray to the centre at height 0.6 m crossed an annotated vehicle. At one second, extrapolating vehicle velocities increased [opening IoU](../results/opening.csv) from 0.337 to 0.707 relative to moving only the ego vehicle. At two seconds it rose from 0.441 to 0.659. A related planar test on [700 AV2 sequences](../results/sight_train.csv) gave 0.386 to 0.786 at one second. These figures describe visibility, irrespective of occupancy.

**Measuring something useful.** Of 290,704 cells behind annotated vehicles, 19,953 received a low return in the next scan. The [one-sector model](../results/sector_fold.csv) increased low-return coverage from 8,757 to 9,011 when given a velocity-based opening feature. Static returns on the same decisions changed from 1,425 to 1,420 of 6,155. Training for static returns instead of low points then reached 1,890. The [original blocker analysis](../results/obstruction.csv) assigns a cell to the blocker group if any future point there falls inside the same vehicle that previously blocked the centre ray. That group gained 577, while other cells lost 107. [New static cell–frames](../results/stationary.csv) fell from 206 to 121 of 643.

### 3.5. Does a line of cones continue behind a vehicle?

We trained on nuScenes cones and barriers, then evaluated on AV2 cones and construction barrels with annotated positions and tracks. A visible marker needed three points. Targets required no annotated points in the preceding two seconds or now at the sampled 2 Hz frames, then a stable centre and at least three points in one frame over the next two seconds.

Of 416 targets in 169 scenes from the [700-sequence sample](../results/external_train.csv), ten checks per frame covered 30 using location, 74 with distance to a marker, 87 with richer neighbourhood features, 91 with velocities and 95 with manoeuvres. Training the neighbourhood model on all future markers gave 100 versus 87. The [150-sequence evaluation](../results/external_val.csv) gave 28 versus 23 of 100. Checking [intermediate 10 Hz frames](../results/external_train_10hz.csv) left 384 targets and 96 versus 82 hits in the larger sample.

Restricting candidates and targets to at least 2 m behind annotated vehicles and allowing three checks gave 34, 35 and 29 of 239 for proximity, line continuation and the neighbourhood model on [AV2](../results/behind_train_counts.csv). On [nuScenes](../results/behind_nu_counts.csv) the counts were 137, 154 and 206 of 676. The more complex representation did not transfer consistently. [Analytic tie averaging](../results/anchors_train.csv) further weakened evidence for proximity when only unobstructed markers were allowed.

## 4. Questions for the next study

1. **Can we shorten time to first confirmed detection without losing established tracks?** Freeze the objectives, location control, footprint exclusion and score mixture before evaluating new routes. Match the beam count, scan duration and detector. Report detection latency, missed new objects, dropped established tracks and false alarms per minute. Publish all targets, targets reachable by a full scan and actual detections separately. A gain that disappears against a simple control on new routes would challenge the hypothesis.
2. **When does predicting an opening yield a measurement of an object behind the blocker?** Replace annotated boxes with tracker outputs. Separate open rays, low returns, returns from the original blocker and first returns on a different object. Remove repeat hits from the reward and audit tracker errors. An independent view, such as synchronised roadside LiDAR, would help establish whether the object existed before the view opened.

The study supports a narrower claim about how learning objectives and counting rules change the apparent value of a second look. No physical beam allocation, downstream detector, planner or safety outcome was tested.

[Reproduction guide](reproduction.md) · [Public checks](../experiments/verify_public.py) · [Study plans](../protocols/) · [Extended bibliography](literature.md)
