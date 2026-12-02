---
name: pose-correction-problems
description: "Findings of 2026-12-01 on wrong corrected poses (arms behind, torso turned, arms through the body) and the list of actions, with status"
metadata:
  type: project
---

Status (2026-12-01): action 1 is coded, the others only investigated. Found on P001 with model version 8 (from calib_TShirt_001); numbers are from the frame-by-frame solver unless said. Related: [[calibration-plan]], [[replay-inertia-plan]], [[rom-anthropometry-references]].

# Actions
Order recommended by the assistant, not yet approved by the user, except that action 1 was asked for.
1. **Shoulder ratio: the fit stalls.** Fixed in code (2026-12-01, [[fit-stall-plan]]); P001 still has to be refitted and saved by the user. Left: the cone near 180 degrees (a frame can sit in a wrong minimum; needs its own plan, also changes Live and Replay).
2. **Arm start and retry** (coded for Live and Replay 2026-12-01, [[arm-start-plan]]; the fit is not): `_init_root` leaves the arms hanging; `PoseSolver` has no check or retry, the fit has. The fit is affected too: P004 frame 21 of 30, too close to be retried.
3. **Joint limits** (trunk and neck done 2026-12-01, the rest tried and not taken, [[joint-limits-plan]]): finite, sourced limits for trunk (backwards, sideways), neck and shoulder adduction; tighter elbow (-22 now) and wrist; look at shoulder twist, which has one range for every arm position.
4. **Arms through the body**: no shapes or collisions; angle limits cannot prevent it. mink has `CollisionAvoidanceLimit`.
5. **Scale-free solving** (coded 2026-12-01, [[scale-free-plan]]; user's intent: ratios only, body = 1, so that absolute size does not matter): see below.
6. **Doubtful angles in takes that look right**: Squat_005, Squat_009 (shoulder twist at -107, elbow at -22), SquatHalf_001 (12 px).
7. **Stored `limits_deg` are never read**: the solver uses `constants.py`. Decide whether it should read them.
8. **Leftovers after a better arm start**: Squat_002 left elbow behind in 52% of frames, Squat_004 right in 37%; not checked whether wrong.
9. **Frame selection of the fit** (set aside by the user on 2026-12-01, after the stall): pick for pose variety and/or reject bad frames; see "Frame selection".

# Frame selection (`read_take`)
- Today: all frames with numbers for every joint, `FIT_FRAMES` of them evenly by position in the take, first and last included; pose and image quality are not considered. A point below visibility 0.3 has no weight; no frame is dropped later. A take's frames together count as 5 (`FIT_EFFECTIVE_FRAMES`), so more frames add no weight.
- So the time a pose is held decides its influence. Arms down / sideways / overhead at 300 frames: TShirt 43/36/21%, Shirtless 25/59/16%, 20261130_123614 15/46/38%, 20261130_123628 41/26/34%. No points were left out in any.
- Selection only decides whether the stall is triggered. Options: pose variety (same number from each group of similar poses), rejecting low scores or fast movement. Look again at how much the ratio depends on the frames once the stall is fixed (scratch: 0.254 at 100, 0.247 at 300).

# The fit stalls (2026-12-01, action 1)
- P001's model version 8 is the literature scaled to 175 cm: no length moved (cost of the lengths 0.00). It was still accepted, with `converged` true: rms 2.52% and worst frame 5.33%.
- (Before the fix.) `_descend` clamped the poses after each step, which the step did not know about. Without the clamp the first step lowers the cost, with it the cost rises (TShirt, 300 frames, damping 1: -29 without, +123 with; nearly all of it from the right shoulder). Every step is refused, at up to 8 dampings, and that counts as converged. The damping is one for all frames, so a few frames stop them all.
- The clamp shrinks the swing towards zero by the cone's ratio. With the arm overhead (177 degrees) a small turn towards extension, where the limit is 60, makes it drop to about 106. Physically that turn is tiny, as all directions meet at 180. 26 of 300 frames of calib_TShirt_001. `PoseSolver` uses the same clamp.
- It depends on which frames are picked (`FIT_FRAMES`; the setting is 300, the default 30): TShirt works at 30, 60, 80, stalls at 100, 150, 200, 300; Shirtless stalls at 30, 150, 300, works at 60, 80, 100, 200. Where it works the ratio is 0.242 to 0.248, the cost about 100 to 117 instead of 250 to 304.
- Scratch test of (a) without the clamp in the step, limits as a penalty: TShirt 300 gives 0.247 (33.1 cm), cost 106 instead of 285; TShirt 100 0.254, cost 123; P003 and P004 unchanged (cost within 1). No start from another width was tried.
- With those lengths Rotating_001 goes from 8.3 px and 33 degrees yaw error to 3.0 px and 8 degrees, no wrong-way frames. The torso is longer too (54.0 cm, was 49.7; shoulder/torso 0.614, the image shows 0.62), so the shoulder/body ratio to expect is 0.247, not 0.2345.
- The saved P003 and P004 models (made at other settings) are near what the fit gives now, so they did not stall.

# Arms behind the body (Squat_008, 003, 004, 012; partly 002, 006)
- Not signs, not left/right code: mirrored poses give mirrored points and limits exactly; MediaPipe has the arms in front. Mirroring the observation moves the failure to the other arm, so the difference between the sides is in the data.
- A local minimum, entered on the first frame: from hanging arms the image pulls the shoulder backwards and the weak, capped depth forwards. The arm ends at the extension limit (about -60) with the elbow at -22, and every next frame starts from there. The whole-take step does not escape.
- The right pose costs far less (Squat_008 frame 0: 18 against 202). Starting the first frame from the best of five arms-forward poses: wrist behind 100/100 to 0/0% in 008 and 004, 2/77 to 0/0 in 003; px 8.9 to 3.9, 20.4 to 5.5, 9.1 to 5.7.
- Not enough alone: depth SD 0.02 m, elbow limit 0, shoulder width 31 cm.

# Torso turned, wrong-way spin (Rotating_001)
- Facing the camera, the model's shoulders are at 35 degrees, MediaPipe's at 3. In the second spin the model turns the wrong way; in the whole-take result the trunk bends back 121 degrees.
- Shoulder width 37.35 cm (ratio 0.2825; prior 0.2827, SD 0.0245). The image's shoulder/torso ratio is 0.62, the model's 0.75, which gives about 31 cm (0.2345); the four calibration takes 30.2 to 32.4.
- Width alone, 37.35 to 31 (the other lengths still the literature's): px 8.3 to 3.1, yaw error 33 to 7 degrees, wrong-way frames 6 to 0%. 28 to 32 all work, from 33 it degrades. All lengths scaled by 0.5 to 2 at the same ratios: yaw error stays 33 to 36.
- Finite limits did not help it (yaw error 38). Test values, not sourced.

# Limits
- Enforced exactly (7649 final frames, worst excess 0): `SwingTwistLimit` and mink's box limits, `clamp` after each step, a penalty and a final clamp for whole takes. The ranges are the problem, see action 3.
- Share of frames at a limit: elbow extension 42%, wrist extension 43%, shoulder twist 23%.
- Forearm inside a rough torso ellipse in Rotating: corrected 7.6/6.7% (left/right), MediaPipe 0.4/0%; with the width at 31, 5/4%.

# Scale
- Absolute today: `PoseSolver` reads only `lengths_cm`, never `ratios`; only `body_relative` (3D view) normalises. Still in absolute units: depth (MediaPipe's metres, 10 cm SD; body 1.279 m there, 1.322 m in the model), `INERTIA_SD_ROOT_POS`, the root's damping, the 0.3 step limit.
- With the width at 31, scaling everything by 0.8 or 1.25 raises px from 3.1 to 5.6 or 7.5. Which of these terms does it is not known; scaling MediaPipe's depth along was not enough with the calibrated ratios.
