---
name: calibration-model-update-plan
description: "Proposed plan (2026-12-01) merging the action list on wrong poses with the literature recommendations: where they collide, what changes, order of work"
metadata:
  type: project
---

Status (2026-12-01): proposed. Only the choices under "Decided by the user" are approved; every step needs its own approved plan before code. Compares `pose-literature-recommendations.md` (R1 to R7, S = its sources) with the actions of [[pose-correction-problems]] and the open parts of [[calibration-plan]]. It replaces the order of those actions; their findings stand. Nothing was run but a read of the saved models against the priors. Code read at 431adaa.

# Decided by the user
- Order: fix the mistakes visible in the user's takes, then scale-free solving (action 5), then the comparison with lab data (R1), then the floor (R2).
- Floor: estimated per take, outside the length fit, and checked before the fit or Live are touched.
- Older memory files stay as they are for now (see "Stale").

# What was checked
- [repo] claims: hold, except
  - "Joint limits as the pose regulariser" is incomplete: the fit also has a pose prior (`FIT_SD_POSE_DEG`). `PoseSolver` has none.
  - "Evenly in time" (R5) is evenly by position among the frames with a person.
  - Shoulder ratio: the saved model is now version 9, all four takes, 0.2384, converged, rms 1.55%, worst frame 4.98%.
- Papers read: S6 (refinement, camera view, limitations, Table S1), S14 (to 5.3, rest as a summary), S17 (introduction), S19 (passages), S13 (release notes; its code only as a summary, and the two disagree).
- Not readable: S16 (blocked) and S12 (record page has no text). Claims resting on them are dropped. Not opened: the others; their claims are unverified.

# Collisions
| Topic | Recommendation | Our plan | Resolution |
|---|---|---|---|
| Arm start | R4: solve from MediaPipe's 3D points | Action 2: best of several arms-forward starts, plus retry | Both as candidates, lowest cost wins. R4 covers starts only; the missing check and retry in `PoseSolver` stays needed. MediaPipe's depth is the thing the model is to correct, so it must not be the only start |
| Frame selection | R5 | Action 9, set aside by the user | Stays set aside. The 15% rule must not be copied with our priors: it would reject P001's shoulder (-15.7%) and neck (-16%), and P003's hip width (+17%) and neck (-19%). In S14 it is measured from BlazePose-based starting ratios, not ANSUR's |
| Length priors | R3: move to MediaPipe's landmarks | no item; the stall was the cause of the wrong width | Low priority, see below |
| Joint limits | R7: twist range depends on swing | Actions 1 (left over) and 3 | Same step. R7 is only about the shoulder; trunk, neck, adduction, elbow and wrist of action 3 stay |
| Units | R2: floor terms in metres | Action 5: ratios only | Action 5 goes first, floor terms are then in body lengths |
| Floor in the fit | R2: plane as shared parameter | no item | Not now (user). `_descend` keeps every parameter above 0.01 and takes the vector to be LENGTHS, `to_height` rescales; a plane would be 3 values per take and not a length |
| Floor on Live | R2: plane from the calibration take | takes are imported phone videos | Estimate per take: nothing says that the camera did not move |
| Twist | R6: mark twist as not measured | [[calibration-plan]]: forearm and neck twist held at 0 | Compatible. But shoulder and hip twist are seen when the elbow or knee is bent, so the mark should come per frame from the solver's normal matrix, not be fixed per joint |
| Camera view | not in the brief | six calibration takes: front, side, slow turn and others | S6 evaluated only a 45 degree front-side view and found frontal and sagittal visually worse. That is for its pipeline, not ours; add one 45 degree calibration take |
| `q_*` in the CSV | not in the brief | open in [[calibration-plan]] | R1 needs angles, but `correct_take` already gives them; no need to wait |
| Actions 4, 6, 7, 8 | not in the brief | open | unchanged |

# Evidence that bears on the priorities
- **Priors (R3) matter little where there are several takes.** Share of a fitted length that comes from its prior, about (fitted SD / prior SD)²: shoulder width P001 2.4%, P004 8%, P003 16%. Corrected for that, one length at a time, the prior moves the width by about 0.15, 0.15 and 0.8 cm. Heel: 12%, 46% and 48%.
- The direction is the same in all three people: upper arm, forearm, shank, neck and shoulder width below the literature, torso and hip width above. Fits landmark offsets (R3) but three people cannot show it; none of them has a tape measurement.
- **Camera tilt (R2) is large.** `tilt_deg`: P001 4.8, P003 19.7, P004 21.0. It is tilt, lean and pelvic tilt together.
- **Shoulder width may change with the arm.** S14 models shoulder width, trunk side and spine as functions of arm elevation; ours is constant, and P001's ratio varies from 0.237 to 0.249 with the frames used, whose overhead share is 16 to 38%. The brief does not mention it. Hypothesis, untested.
- Limits (R7): S19 supports the shape, not numbers. Two subjects, no table, and its surface wrongly allows arms behind the back. It says that Wang et al. 1998 gives twist range as a function of swing; not read.
- Floor (R2): S6 has no floor plane; its terms are velocity, spread and height of heel and toe in contact. Its weights differ per activity (flat floor 100 walking, 10 squats, 50 sit-to-stand, none otherwise), so one weight for all is doubtful. S13 fits a line through contacts spread by walking, which a standing calibration take does not give.

# Order of work
0. **Regression script** (done, [[regression-script-plan]]; outside the app, recordings only read): for a fixed list of takes (Squat_002/003/004/008/012, Rotating_001, Squat_005/009, SquatHalf_001, the calibration takes) px rms, wrist-behind share, yaw error, share of frames at each limit. Today's numbers are the baseline, with model version 9.
1. **Arm start and retry** (coded, [[arm-start-plan]]; action 2 + R4): candidates = previous pose, torso start, arms-forward set, pose from MediaPipe's 3D points; keep the cheapest. Same in `_take_poses`. In `PoseSolver` a check that triggers a retry. Live's 5.5 to 6 ms per frame is the budget for it. Then look at actions 6 and 8 again.
2. **Limits and the cone near 180 degrees** (coded in part, [[joint-limits-plan]]; actions 1, 3 + R7): first finite, sourced ranges, then the shape. Swing-dependent twist only with a numeric source.
3. **Scale-free solving** (coded, [[scale-free-plan]]; action 5): list the absolute terms (depth, `INERTIA_SD_ROOT_POS`, root damping, the 0.3 step limit, the rest rule's `REST_SD_M_S`) and express them in body lengths. Pass: the same poses when all lengths are scaled by 0.8 and 1.25.
4. **Lab comparison** (R1): choose the dataset first; [[open-datasets-shortlist]] lacks the OpenCap and OpenCapBench data (S6, S7), whose licence and format are unchecked. Per-angle error, twists apart, also front against 45 degrees. Download only after the user says so.
5. **Floor, per take** (R2): contacts from foot points, plane from them; report its uncertainty and compare its vertical with `tilt_deg`. The terms in `correct_take` only if the plane is determined. The heel's position is mostly prior, so test toe only against heel and toe. The fit and Live: separate decisions after this.
6. **Later, not ordered:** calibration takes (six planned, plus 45 degrees), confidence per angle (R6), shoulder width against arm elevation, priors (R3, after tape measurements), frame selection (action 9), collisions (action 4), stored limits (action 7).

# Stale in other files (not corrected)
- [[pose-correction-problems]] and [[fit-stall-plan]]: "P001 still has to be refitted and saved". Version 9 was saved on 2026-12-01 at 13:10; P003 and P004 are still version 2, from before the stall fix.
- [[pose-correction-problems]]: numbers are from version 8.

# Open
- Which takes stay out of tuning, so that step 0 does not only measure what was tuned on.
- What a wrong arm is, where MediaPipe itself may be wrong (action 8).
- Who takes tape measurements for P001, P003 and P004; the form's fields are empty.
