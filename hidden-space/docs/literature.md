# What can other drivers tell us about an unseen obstacle?

**English** · [Русский](literature.ru.md) · 29 December 2026 &nbsp; | &nbsp; [Study report](report.md) · [Initial plan](../protocols/plan.md) · [Sector comparison](../protocols/priority_plan.md)

A van moves left. It could be passing a stationary vehicle, following a bend or changing lanes before a turn. Even without understanding that manoeuvre, a model could infer the road edge from the van's path. This motivates controls for position, velocity, road layout and prior observations.

## 1. Can visible traffic reveal something hidden?

| Prior work | Implication for the experiment |
|---|---|
| [People as Sensors](https://arxiv.org/pdf/1711.01022#page=2) and [Behavior Planning with Social Perception](https://arxiv.org/pdf/1905.00988#page=6) | Reactions can carry information about an occluded pedestrian. Include similar scenes without a target when assessing false alarms. |
| [GOFI](https://arxiv.org/pdf/2108.02530#page=5) and [Itkina et al.](https://arxiv.org/pdf/2109.02173#page=2) | Inferring hidden objects jointly with other agents' behaviour has direct precedents. GOFI includes passing a hidden stationary vehicle. |
| [BiVO](https://research.nvidia.com/labs/avg/publication/christianos.karkus.etal.icra2023/), its [planning evaluation](https://arxiv.org/pdf/2210.14584#page=4) and [Social Occlusion Inference with Vectorized Representation](https://arxiv.org/pdf/2303.10385#page=5) | Report how frequently knowledge of the occluded area could change a decision. |
| [Scene Informer](https://arxiv.org/abs/2309.13893) and [MatchInformer](https://arxiv.org/pdf/2601.21504#page=6) | Candidate generation and matching affect the score. Distinguish unique objects from repeat observations. |
| [Semantic Grid-Based Road Model Estimation](https://mediatum.ub.tum.de/doc/1487963/document.pdf) and [roadwork inference from GPS trajectories](https://doi.org/10.3390/su182412834) | Trajectories can reveal road layout and traffic flow. Localising one cone from a few seconds of traffic is a more demanding task. |

Our [manoeuvre test](../results/held_contrasts.csv) controls for current tracks and velocity. The [exposure counts](../results/exposure.csv) show how rarely an approaching vehicle was in a position to react to the target.

## 2. Memory and first appearance

- **Earlier evidence.** [Bai et al. on construction zones](https://arxiv.org/abs/2101.06865), [MotionSC](https://arxiv.org/abs/2203.07060) and [MemorySeg](https://arxiv.org/abs/2311.01556) motivate historical context. [BeyondSight](https://arxiv.org/pdf/2607.09138#page=8) considers persistence across annotation gaps. We separate places with and without earlier evidence and [hold each group's number of checks fixed](../results/fold_mechanism.csv).
- **New arrivals.** [Ren et al.](https://arxiv.org/abs/2109.01510) and [Occupancy Flow Fields](https://arxiv.org/pdf/2203.03875#page=3) motivate separate evaluation of future arrivals. [FutureDet](https://arxiv.org/abs/2203.16297) and [UnO](https://arxiv.org/abs/2406.08691) use future positions or measurements as supervision. Comparing the [Waymo renderer](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/utils/occupancy_flow_renderer.py) with the [Cam4DOcc label definition](https://arxiv.org/pdf/2311.17663#page=3) shows how requiring an earlier valid state changes the population scored.
- **Timing and planning.** [A Precursor-Aware Framework](https://www.techscience.com/cmc/v90n1/70050/html) distinguishes early cues from direct evidence. [What's Hidden Matters](https://arxiv.org/abs/2607.00283) and [Jia et al.](https://arxiv.org/abs/2605.22189) motivate measuring effects on planning. The first annotation, an actual return, a detector confirmation and a planner response have distinct timestamps.
- **Competition for attention.** [SCATR](https://arxiv.org/pdf/2603.01485#page=2) studies confidence on new objects in the presence of existing tracks. [CARE](https://arxiv.org/pdf/2608.24282#page=5) allocates LiDAR beams to tracks and new camera candidates, then evaluates a detector. The [reported comparison](https://arxiv.org/pdf/2608.24282#page=8) uses [five classes](https://arxiv.org/pdf/2608.24282#page=9) that exclude cones and barriers. Our narrower study includes these objects and measures how the training target affects coverage of actual returns.

## 3. Does a line of cones continue?

Grouping cones to infer a lane closure appears in applications from [Waymo](https://patents.google.com/patent/US20230419678A1/en) and [FAW](https://patents.google.com/patent/WO2025251501A1/en). [Wullrich et al.](https://arxiv.org/pdf/2604.02282#page=4) consider continuity of partially observed work zones. [WZPlanner](https://arxiv.org/abs/2609.19393) predicts roadwork boundaries and trajectories. Its [supplement](https://arxiv.org/pdf/2609.19393#page=13) illustrates why the number of independent drives matters in addition to the number of frames.

We ask whether a model can localise the next physical marker. Compare proximity to a visible marker, extending a row and [random choice when candidates tie](../results/anchors_train.csv). Report results when no nearby marker is available.

| Dataset | What to check before testing |
|---|---|
| [nuScenes](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/instructions_nuscenes.md?plain=1) | Distinguish neighbouring barrier sections, single instances and complete work zones. |
| [WorkZone3D](https://github.com/ssuralcmu/WorkZone3D) and [paper](https://www.researchgate.net/publication/403596731_WorkZone3D_A_Multimodal_Dataset_for_3D_Work_Zone_Perception_in_Autonomous_Driving) | Keep multi-frame labels on the evaluation side. Check route overlap with earlier tests. |
| [WorkIng](https://arxiv.org/abs/2610.41772), [code](https://github.com/cvims/WorkIng) and [data](https://doi.org/10.7910/DVN/PD1SGT) | Verify the available classes and independent routes before testing end-of-row cases or simulations. |
| [Argoverse 2 Sensor](https://argoverse.github.io/user-guide/datasets/sensor.html) and [classes](https://argoverse.github.io/user-guide/tasks/3d_object_detection.html) | Our [transfer study](../results/behind_train_counts.csv) uses cones and construction barrels. The taxonomy differs from nuScenes. |

## 4. When does an opening become a useful measurement?

[Wang, Fernandez Lopez and Stiller](https://publikationen.bibliothek.kit.edu/1000129306/151795724#page=4) and [Zhang and Fisac](https://roboticsproceedings.org/rss17/p066.pdf#page=7) forecast visibility under motion. Related designs appear in [Zoox EP3908493B1](https://patents.google.com/patent/EP3908493B1/en) and [Waymo US20260374365A1](https://patents.google.com/patent/US20260374365A1/en). A moving vehicle can reveal pavement, another part of the same vehicle or a new obstacle.

| Earlier approach | Test suggested by the literature |
|---|---|
| [Hu et al.](https://peiyunh.github.io/ff/index.html) and [Khurana et al.](https://arxiv.org/pdf/2302.13130#page=9) | Evaluate against subsequent LiDAR observations. At decision time estimate the future sensor origin from past poses. |
| [Ancha et al.](https://roboticsproceedings.org/rss17/p045.html) and [Shoouri et al.](https://ojs.aaai.org/index.php/AAAI/article/download/39735/43696#page=3) | Compare directed and simple search policies at the same cost. Include a detector before making a detection claim. |
| [ELLAS](https://pure.tudelft.nl/ws/portalfiles/portal/241040994/ELLAS_Enhancing_LiDAR_Perception_With_Location-Aware_Scanning_Profile_Adaptation.pdf#page=8) and [Hogendoorn et al.](https://doi.org/10.1109/VTC2025-Spring65109.2025.11174409) | On hardware measure the actual beam count and scan time. Selecting a fixed number of grid cells specifies neither cost. |

We distinguish [opening a ray](../results/opening.csv), [obtaining a low return](../results/ground.csv) and [measuring the original blocker](../results/obstruction.csv). Our main [sector model](../experiments/sensor.py) chooses candidates from measured data without labelled blocker geometry.

## 5. Industry context

[Yandex's perception overview](https://autonomy.yandex.ru/tech) and [autonomous trucking page](https://autonomy.yandex.ru/products/truck) discuss infrastructure, road changes and highway sensing. [Aurora](https://aurora.tech/newsroom/prioritizing-safety-a-spotlight-on-driverless-trucking-capabilities) describes highway debris. These examples motivate the application. They do not establish how the companies infer hidden static obstacles from other drivers' reactions.

Patent disclosures describe possible implementations. [Toyota US11513518B2](https://patents.google.com/patent/US11513518B2/en) and [Subaru US12275398B2](https://patents.google.com/patent/US12275398B2/en) use patterns in vehicle motion to reason about obstacles. [Bosch US20230001917A1](https://patents.google.com/patent/US20230001917A1/en) considers passing over an obstacle as well as avoiding it. [Zoox US12271204B1](https://patents.google.com/patent/US12271204B1/en) describes training with artificially obscured areas. Natural occlusion can produce a different distribution of missing evidence. A patent alone gives no evidence of deployment.

## 6. What would convince a sceptical reviewer?

1. **State what was observed.** The [nuScenes schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md#sample_annotation), [visibility field](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md#visibility) and [annotation instructions](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/instructions_nuscenes.md?plain=1) distinguish sensor support, camera visibility and scene-local identities. Report point support in the object footprint as well as in the grid cell.
2. **Explain the denominator.** Compare the [nuScenes detection protocol](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md) with [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D). Visibility masks and point thresholds affect which targets count. Publish [all eligible centres and reachable returns](../results/witness.csv) separately.
3. **Separate visits from routes.** [Lilja et al.](https://arxiv.org/abs/2312.06420) document geographic overlap in nuScenes. Holding out recordings limits temporal dependence. A test of unfamiliar roads also needs geographic separation.
4. **Check hidden occupancy independently.** A synchronised roadside view such as [TUMTraf-V2X](https://tum-traffic-dataset.github.io/tumtraf-v2x/) could provide a reference if the relevant classes occur often enough. [ROADWork](https://www.cs.cmu.edu/~roadwork/) motivates additional construction-zone scenarios. Verify positions and timing before using them as hidden-object labels.
5. **Keep the budget fixed.** Count gains, losses and repeat hits per object. Report false alarms per minute, time to confirmation, lost tracks and scenes with no target. Fix the decision rule before testing new routes.
