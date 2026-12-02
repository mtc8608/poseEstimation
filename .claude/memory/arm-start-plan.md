---
name: arm-start-plan
description: "Plan and result (2026-12-01) of the arm start and retry: arms in front of the body are tried when an arm is far from what is seen"
metadata:
  type: project
---

Status (2026-12-01): coded after "go ahead" from the user, so without a plan review; measured with [[regression-script-plan]]; uncommitted. Step 1 of [[calibration-model-update-plan]], action 2 of [[pose-correction-problems]].

# Plan
- **Goal:** a pose does not stay in a minimum with an arm behind the body (Squat_004, 008, 003, 006, 017, Lunges_003).
- **Trigger** (`_arm_off`, each arm): elbow, wrist and hand are off by more than `C.IK_ARM_OFF_PERCENT` of the torso in the image, or by more than `C.IK_ARM_OFF_M` in depth against MediaPipe's. Trapped arms miss the depth by 0.5 to 1.0 m, good ones by up to 0.3 m.
- **Retry** (`_Ik.other_arm`): from `C.IK_FORWARD_ARMS_DEG`, five poses of the arm in front of the body, the rest of the pose as it is; the cheapest wins if its cost is below a share of the present one: `C.IK_RETRY_SHARE` (0.5), at a start any gain (1.0). At most every `C.IK_RETRY_S` per arm. After a switch no velocity is expected.
- **Where:** `PoseSolver` only (Live, and the start of `correct_take`). The length fit is unchanged, see below.
- Not changed: limits, cone near 180 degrees, collisions, the frame that is the first to be wrong.

# Tried and not taken
- Start from MediaPipe's 3D points (R4): worked about as well alone (jumps 0.41 against 0.36), no gain on top of the forward arms. More code.
- Share 0.8: more switches (154 instead of 85) and jumps. Share 0.35: Squat_004 and 017 are not repaired. Trigger at 10% and 0.4 m: repairs less. Wait 0.5 s: one take much worse (calib_20261130_123628, 6 to 11 px).
- In the fit's starts too (`_Share.solve`): cost of 7 fits with and without: TShirt -6.5, P004 +5 (4 bad frames instead of 1), all takes of P001 +2 to 4, the others within 2.5. No clear gain, also when the fit's own cost chooses. Taken out; the fit is exactly the baseline's. P004 frame 21 is therefore still open.

# Results (P001, model version 9, frame by frame, 42 takes not held out; baseline in brackets)
- Wrists behind 0.8 / 0.2% of frames (10.5 / 7.8), px 3.7 (5.7), yaw error 6.2 degrees (7.2), arm jumps 0.27 / 0.23% (0.29 / 0.19). Whole take: 0.7 / 0.2%, 3.4 px.
- Squat_004: 5.6 px (19.6), behind 0 (100%); Squat_008 and 003, Lunges_003 and Squat_006 0; Squat_017 0 (56%).
- Held out: px 3.4 (5.6), wrists behind unchanged (2.2 / 1.1%), jumps 0.50 / 0.10% (0.36 / 0.21). PullDown_001 was looked at by mistake while choosing the trigger, not tuned on; 13% of Swing_002's left wrist stays behind.
- 12 takes are marked worse, all by small amounts: one or a few switch frames (short takes: one step is 0.3%), yaw 1 to 4.6 degrees in calib_20261130_123614, HalfSquat_001, Lunges_004, Squat_008 and Nothing_001. Open: TricepCurl_001 (5 jump frames on the right) and Nothing_001 (left behind 7.8 to 12.4%).
- Live: median 3.8 ms per frame as before. A frame with a retry costs 20 to 80 ms (Squat_017: 40 of 3405 frames over 33 ms), at most one per arm each 0.2 s.
- MediaPipe's depth is in the trigger, the cost and the measure, so "behind" is agreement with it. The lower pixel error does not use it.
- The baseline in `tools/` is still the one from before; `--save` is the user's.
