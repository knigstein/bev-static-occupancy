# Predicting a change in visibility · 19:56 MSK

Post hoc. On the fixed nuScenes five-fold split use vehicle cuboids with ≥5 current lidar points as privileged blockers. Never use the future target centre, annotation time or future ego position as an input. Put a standard hypothetical endpoint 0.6 m above the ground at every cell centre. Trace current rays. Extrapolate ego at constant velocity over 1 and 2 s. Estimate other-vehicle translations by backward differences over approximately one second. For vehicles lacking support use zero velocity. Freeze yaw, ignore horizontal acceleration. Compare:

* EG, early-target model with geometry, measurements and road mask.
* EG + current blockage and distances to a blocker.
* The latter + forecast from ego translation with stationary blockers.
* Add forecast from translating other vehicles too.

The main test here is incremental value of blocker motion over ego-only motion. Freeze the last model but substitute ego-only forecasts for its motion channels. Include a grid-only prediction with current blockage, and compare to position alone. Report only as exploratory. Evaluate on fixed early guard, roadside markers and opening rays. Count once per object. Report generalization of actual visibility separately from annotated-centre search. This check assumes access to tracked vehicle boxes, so the same inputs are not guaranteed from sparse sensors.
