---
name: scale-free-plan
description: "Plan and result (2026-12-01) of scale-free solving: PoseSolver solves at one body size, so only the ratios of the lengths count; --scale in the regression script"
metadata:
  type: project
---

Status (2026-12-01): coded, uncommitted, not tried in the app. The user chose solver plus check, without a plan review. Step 3 of [[calibration-model-update-plan]], action 5 of [[pose-correction-problems]]. After [[arm-start-plan]] and [[joint-limits-plan]].

# Design
- `PoseSolver` scales the lengths so that shoulder-to-ankle is `C.IK_BODY_M` (1.35 m), solves there, and multiplies the result's positions by `scale`, so corrected poses keep the person's own size. `q` and `body` are at the solving size. Every constant in metres (depth, `INERTIA_SD_ROOT_POS`, root damping, the 0.3 step limit, rest rule, `IK_ARM_OFF_M`) is then for that size; none was changed.
- The scaled lengths are rounded to 1e-9 m. Without it the last digit of a scaled length differs, and tiny differences can move trapped frames.
- `tools/regression.py --scale`: lengths times `C.REGRESSION_SCALES` (0.8, 1.25) must change no measure by more than 0.01.
- The length fit is not touched: it needs the scale (typed height, MediaPipe's depth).

# Results (42 takes, frame by frame)
- Before: all lengths times 0.8 or 1.25 changed the px of 41 takes (by up to 0.85 and 1.23), wrists behind 0.8 / 0.2% to 2.6 / 0.7% and 1.7 / 0.9%. Now no measure changes, also in the held-out takes and whole takes (px of the 42).
- At its own size P001 is as before within chance: px 3.69, behind 0.80 / 0.19%, yaw 6.29 (6.21); three takes worse, three better against the code before (calib_20261130_123614 px 1.8 to 2.5; HalfSquat_001 and Walking_001 yaw). P003, P004 (one take each): px 1.59 to 1.61 and 1.84 to 1.88. Held out: the same.

# Tried and not taken
- Depth rescaled per frame by MediaPipe's own body length: px 3.6, but wrists behind 1.3 to 1.6% on the left. MediaPipe's body is 1.28 to 1.30 m for all three people, so it carries no size of its own; its depth stays as it is.
- Solving at 1.3, 1.2, 1.1 or 1.0 m with the depth rescaled: more takes worse the smaller. 1.3 without rescaling: 14 worse, 15 better. The result depends on this size (it sets the ratio of depth to body), so it is a tuned constant and not free of meaning.
