# Where should a vehicle look when the road is hidden?

**English** · [Русский](README.ru.md) &nbsp; | &nbsp; [Research report](docs/report.md) · [Reproduction](docs/reproduction.md) · [Results](results/) · [Camera project](../README.md)

A van blocks the view of a line of traffic cones. As it moves, the LiDAR will have another chance to see behind it. **If we could inspect only one direction, would we choose the van again or the next cone?**

We tested this question on 5,950 decisions in recorded nuScenes drives. Two models saw the same kinds of measurements and each chose one 15° sector. Training for objects that had yet to appear in the scene annotations increased coverage of reachable new objects from **204 to 297 out of 985**. The cost was lower coverage of static obstacles overall.

![A van obscures a cell. Two training objectives select directions before the next scan reveals a cone.](docs/figures/overview.svg)

*Figure 1. A schematic example. The model chooses a sector before the next stored scan. We then check whether a recorded LiDAR point in that sector falls inside an annotated obstacle. The scanner ran normally throughout the recording.*

## What counts as a hit?

We search for cones, barriers and parked vehicles. A **new** object has no earlier or current annotation in this scene. It may have been there for a long time. A **reachable** object has at least one eligible LiDAR point somewhere in the search area in the next scan. A hit requires such a point in the selected sector. **One point gives no guarantee that a detector would recognise the object.**

| What we count | Train for any static return | Train for new objects |
|---|---:|---:|
| [New objects with a reachable point](results/priority.csv) | 204 / 985 (20.7%) | **297 / 985 (30.2%)** |
| [New objects with their centre in the search area](results/witness.csv) | 180 / 1,877 (9.6%) | **262 / 1,877 (14.0%)** |
| [All static cell–frame pairs](results/priority.csv) | **1,849 / 7,897** | 1,681 / 7,897 |

The new policy gained 166 objects and lost 73, a net change of **+9.44 percentage points** in the first row.

The first two rows answer different questions. Of 1,877 new objects centred in the search area, only 831 had an eligible point there. Another 154 had a point inside but their centre outside. This is why the numerator changes too.

## How the model chooses a sector

1. **Define the search area.** Divide the road ahead into 2 × 2 m cells. Keep cells with no current sparse LiDAR or accepted radar return and a nearer elevated point in a similar direction.
2. **Score the cells.** Align two earlier scans to the current one. Combine sensor evidence, road geometry and ego motion. Train separate boosted trees for any static return and for a return from a new object. Other vehicles’ annotated tracks and boxes are excluded from the main ranking features.
3. **Choose once.** Estimate the next sensor position and sum cell scores in each of 24 directions. Select the highest sum. Evaluate against actual points 1 or 1.5 seconds later.

![The gain shrinks when models train in a different city. For first labels at the evaluation scan the interval spans zero.](docs/figures/transfer.svg)

*Figure 2. Coverage of new objects under the two objectives. Each dot shows the difference in percentage points. Lines show paired 95% bootstrap intervals over recordings. Rows overlap. The alternate rings change only the evaluation points.*

**Does the result travel?** When training in the other city, coverage rose from 190 to 223 out of 985. A simple model using location and ego motion within the same mask reached 234. For objects first annotated exactly at the evaluation scan, the change was 74 to 71 out of 337. These results leave generalisation to new routes open.

## Why more hits can be misleading

![History favours previously observed cells. In a separate test, the original blocking vehicle accounts for the aggregate gain.](docs/figures/mechanism.svg)

*Figure 3. Two separate tests with different units. Left, adding history to a ten-cell search increases hits where evidence already existed and reduces them elsewhere. Right, a sector search using annotated vehicle geometry gains 470 cell–frame hits overall. Cells with a return from the original blocking vehicle gain 577, while the remaining cells lose 107.*

Motion helps predict **when a line of sight opens**. We found much weaker evidence that a driver's manoeuvre reveals **what is behind the vehicle**. The [report](docs/report.md) describes the controls and the separate Argoverse 2 geometry tests. The next practical test would measure time to first confirmed detection on unseen routes while tracking losses on known objects.

## Verify the published results

Run from the repository root with Python 3.12. This path needs no dataset, model weights or GPU.

```bash
python -m pip install numpy pandas matplotlib
bash hidden-space/reproduce.sh public
```

The command checks the exported counts and intervals, then rebuilds the six SVGs. See [reproduction instructions](docs/reproduction.md) for training from source data. This study uses LiDAR and radar. The [four-camera competition](../README.md) uses a different dataset and metric.

[Experiment code](experiments/) · [Figure source](figures.py) · [Study plans](protocols/) · [Literature review](docs/literature.md)
