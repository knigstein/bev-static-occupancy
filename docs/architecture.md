# From camera pixels to the C101 grid

[Project](../README.md) · **English** · [Русский](architecture.ru.md) · [Experiments](experiments.md)

The task is binary semantic segmentation in vehicle coordinates. A lane barrier can be quite visible while its position on the ground is uncertain. Moving a long barrier by one cell creates a strip of false alarms beside a strip of misses. We therefore separate estimating occupancy from deciding which boundary cells to revise.

![Architecture across the camera, memory, calibration and refinement stages](figures/overview.svg)

*Figure 1. Information flow across successive models. The camera fields are schematic. The output panel shows the synthetic road from the rule experiment. Each later stage reads outputs from earlier stages.*

## 1. Coordinate system and sampling

One example is a synchronized set of four PNGs, each with a 3 × 4 intrinsic matrix and a 4 × 4 vehicle-to-camera transform. The order in [train_bev.py](../train_bev.py) is front middle, front far, left forward, right forward. The center of cell $(r,c)$ in meters is

$$
x=(r+0.5)\frac{150}{188},\qquad y=(c-62.5)\frac{100}{126}.
$$

Rows increase forward. Figures place the vehicle at the bottom center. For height $z$ and camera $i$ we compute

$$
(a,b,d)^T=K_i T_i (x,y,z,1)^T,\qquad (u,v)=(a/d,b/d).
$$

IPM counts a height as valid for view selection when $d>1$ and the projection leaves room for bilinear interpolation. A valid ground sample is mandatory. Once a view wins, IPM samples all five heights from that camera with zero padding beyond the image. Projection alone cannot tell whether another object occludes the point.

## 2. How the base maps were built

**Depth from the images.** Our [Lift–Splat–Shoot](https://arxiv.org/abs/2008.05711) variant uses a ConvNeXt-Base encoder on 384 × 768 images. Features at strides 8 and 16 are fused into 256 channels. Each feature location predicts a distribution over 112 depths. The model spreads context along the viewing ray, accumulates it in the grid, then decodes occupancy at full resolution.

**Complementary projections.** A second model, inspired by [FB-BEV](https://arxiv.org/abs/2308.02236), also queries the images from the grid. E2 uses soft depth supervision from Depth Anything 3 during training. An early submission mixed probabilities with weights 0.45, 0.25 and 0.30 for LSS v2, FB and E2 at a threshold of 0.365. C21.5 later averaged a reconstructed confidence map from this ensemble with C20 at epoch 4, using 512 × 1024 inputs. The original weights describe only the early mixture.

**Motion and repeated places.** Early CPU processing estimated planar shifts and rotations between maps within ten seconds, including later observations. ORB and visual descriptors retrieved possible matches, then RootSIFT and geometric consistency helped reject incorrect alignments. The system could transfer known map cells or estimate typical errors from similar regions. From C61 onward the gallery included other labelled validation drives. The query drive and duplicates were excluded from that lookup. This still creates dependencies between evaluation examples.

**Visual context.** K68 sampled features from layers 7 and 12 of frozen [DINOv2-S/14](https://arxiv.org/abs/2304.07193) at 336 × 672. PCA reduced each level to 48 channels. At heights 0, 1.2 and 2.7 m the head combined the mean and spread across valid cameras with a spatial pyramid and six samples along a ray. K70 compared a recurrent state carried along image columns with a local reset control. Separate outputs estimate occupancy and whether a reference label is likely to exist. The latter depends on the annotation process as well as geometry.

## 3. Thresholds and recovery of thin obstacles

C69 kept continuous scores including a far-range correction. C70 revised selected cells using camera agreement. C71 used the K70 coverage estimate to choose a frame threshold by maximizing the two-class IoU computed from expected counts when predicted coverage fell below 15%. C72 added calibration in the 15–35% regime. C73 varied its adjustment by forward distance, splitting at row 75 (about 60 m).

C75 reconsidered cells with both predicted classes in a 3 × 3 window. When C71 marked less than half the grid as occupied, C76 restored obstacles detected by C71 but removed by both C73 and C75. Later stages protect these restorations. This matters for narrow dividers that can disappear entirely after a threshold change.

## 4. A five-height road model for C83

![Five projections of a single vertical column and the two-scale residual network with a skip connection](figures/ipm.svg)

*Figure 2. The inverse perspective mapping (IPM) branch. Dimensions are height × width × channels. The same camera contributes all five samples so that the vertical color differences stay comparable.*

Per camera, let $v_0$ indicate valid ground projection, $q$ be the fraction of valid heights and $d_0$ be ground depth. We select the largest positive score

$$
s=\frac{f_x}{\max(1,d_0)}\,v_0\,(0.65+0.35q).
$$

The five heights are −0.45, 0, 0.45, 1.2 and 2.4 m. Fifteen BGR channels and log resolution are pooled over 2 × 2 cells. Two three-channel color differences plus forward and absolute lateral position give 24 channels. A 24-channel residual path preserves detail. A second path downsamples to 47 × 32 × 48. Bilinear upsampling, concatenation and a 1 × 1 convolution fuse both. A residual block, an eight-channel convolution and PixelShuffle produce two full-resolution outputs.

The network has **121,904 trainable parameters**. The loss combines occupancy binary cross-entropy on labelled cells, label-availability binary cross-entropy on the full grid and a smoothed overlap term on labelled cells.

$$
L=L_{\mathrm{occ}}+0.25L_{\mathrm{known}}+0.60(1-\mathrm{soft\ mIoU}).
$$

Inference averages the original prediction and the aligned prediction of the laterally flipped BEV input. C83 combines the occupancy score with local color and texture descriptors, earlier masks, C69 confidence and K68/K70 fields. Four ridge estimates cover two feature sets (77 and 142) and two training populations (all eligible and densely labelled). Separate coefficients apply to the two initial classes. Examples are weighted by an approximation to their effect on two-class IoU.

In the main branch we rank gains above 0.045. Additions and removals each have a budget of 0.75% of the summed K70 coverage weights per frame. A separate branch for two camera configurations combines standardized C69, K70 and texture scores with weights 0.4/0.3/0.3 and removes obstacles within a 5% budget. The [implementation](../train_bev.py) includes the optional C83 interface. Its upstream arrays and fitted regressions are required to run that interface.

## 5. From C83 to C100

| Stage | Decision |
|---|---|
| C85–C88 | Separate side-only cells from those also visible to front cameras. Use the part of S49 scores unexplained by existing features to adjust admission of new obstacles. |
| C90–C92 | Check additions and removals separately. Compare directional context and agreement of both S49 projections where history is missing. |
| C93–C95 | Restore earlier decisions where aligned evidence supports the reversal and conflicting evidence is absent. |
| C96–C98 | Revisit removals with N60. Require agreement near selected boundaries on drives lacking historical matches. |
| C99–C100 | Recover missed obstacles and reconsider boundaries under low predicted coverage. Freeze the resulting map for the final comparison. |

## 6. The C101 decision, cell by cell

Three near-field models each contribute two estimates. They share inputs, so agreement is a conservative filter rather than a statistical independence assumption.

| Model | Inputs and two variants |
|---|---|
| S49 | Two side cameras, five heights. Average valid samples or learn bounded offsets and weights over cameras and heights. |
| N60 | Four cropped camera views, four heights. Compare a reference fusion head with a learned camera weighting head. |
| W110 | Adapt S49 weights to a different PCA basis and crop, then fine-tune the decoder. One branch also uses dispersion over height hypotheses. |

![Example C100 and C101 patches with the six votes that remove a boundary cell](figures/boundary.svg)

*Figure 3. Illustrative scores on a synthetic road. At the outlined cell the pairs are 82/255 and 69/255 for S49, 51/255 and 76/255 for N60, 49/255 and 41/255 for W110. The selector sees these scores and the old map. The reference label is used only for evaluation.*

**Candidate selection.** Consider rows 0–47 in the side cameras’ field of view. Require a C100 boundary in a 3 × 3 window and positive estimated label coverage. Skip locked frames, protected cells, all previous edits including reversals, and cells with direct historical votes. The [rule implementation](../experiments/replay.py) starts from this candidate set.

**Primary rule.** Require no historical votes in a 7 × 7 window. For each model let $p$ denote its probability of occupancy. The probability supporting a flip is $p$ for a free cell and $1-p$ for an occupied cell. All four S49/N60 values supporting a flip must reach 148/255. Both epoch-12 W110 values must reach 166/255. If $m$ denotes the six signed margins above 0.5, rank by

$$
0.6\,\operatorname{mean}(m)+0.4\min_{k\in\{S49,N60,W110\}}\operatorname{mean}(m_k).
$$

**Secondary rule.** Only remove obstacles in rows 37–47 on frames without a map match. Substitute W110 epoch 2 and require the sum of the two occupancy bytes for each model to be at most 191. Rank lower total occupancy first.

**Budget.** For each direction separately, spend at most 0.75% of total predicted coverage in this step. Since C83 the overall cap is 5% on trips without matches in the main historical sources and 2.5% otherwise. The percentages refer to coverage weights. The fraction of affected cells varies. Keep the highest-ranked prefix within budget, merge the two lists and remove duplicates. If additional removals would overflow, discard that frame’s entire secondary increment.

On test, 20,828 primary and 572 additional changes survived. Across 2,000 frames C101 added 9,523 occupied cells and removed 11,877 relative to C100. That changes 0.045% of the grid entries. The private score increased from 62.6730 to 62.6901.

## 7. Limits of the evidence

Before 11 August 2021, the 28 training frames and two labelled validation frames contained only occupied labels wherever a label existed. The competition pipeline filled all 235 test maps from that period with ones. Another 99 late-August test frames were protected from later edits. These are assumptions about a particular annotation regime.

The project reused validation for model selection. Estimates from the two grouping schemes are correlated, and historical scores do not isolate the effect of each component. A clean generalization study would reserve entire routes before building any retrieval index and compare current-frame, past-only and offline predictions separately.

[Replay the final rules and inspect changed cells](experiments.md)
