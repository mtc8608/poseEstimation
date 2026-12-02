---
name: body-model-and-calibration
description: "How the body model, the length fit from calibration takes and the pose correction work today (2026-12-02), and the loose ends"
metadata:
  type: project
---

Code: `lib/modeling/kinematics.py` (module docstring lists the parts), values in `constants.py` region "Kinematic model and length fit". State on 2026-12-02, commit 63cd059.

# The body
- MuJoCo model built with `MjSpec` (`Body`), posed with mink. Free root at the pelvis; ball joints trunk, neck, shoulders, hips (swing-twist); hinges elbow, wrist (2), knee, ankle (2). Forearm and neck twist are held at 0: the model is fitted to the centre of the hand (mean of index and pinky knuckles) and of the head (mean of the ears), which do not show them, so the wrist takes up forearm rotation.
- 16 lengths (`LENGTHS`): shoulder and hip width, torso, neck, upper arm, forearm, thigh, shank per side, hand, ankle height, heel, foot. "Body" = torso + mean thigh + mean shank (shoulder to ankle).
- Joint limits `C.KIN_LIMITS_DEG`, with sources there: swing as an elliptical cone, twist as a range. Kept by `SwingTwistLimit` during mink steps and `clamp` after each; a soft penalty (`_limit_cost`, `_limit_rows`) in the whole-take solve and the length fit, then clamped.

# Calibration: fitting the lengths
- Calibration takes are `calib_*` takes, always MediaPipe. The Individuals tab's Fit button runs `kinematics.fit` on the chosen takes in the worker; Save writes `kinematic_model` with the next `version` into `subject.json` (`subjects.save_model`). The typed `*_cm` fields are tape measurements only; the fit never writes them.
- `read_take`: `C.FIT_FRAMES` (30) frames spread evenly over the frames with a person; a take counts as `C.FIT_EFFECTIVE_FRAMES` (5) independent frames.
- Cost per frame: image distance (pinhole, field of view from the take's info file or `C.CAMERA_HFOV_DEG`), weak depth against MediaPipe's relative to the hips (SD 0.10 m), a weak pose prior, the limit penalty; all robust (Huber). On the lengths: literature priors as ratios to body (`posesandbox_ratio_references.csv`, shoulder shifted from acromion by an assumed 3%, guessed priors for hip width, hand, heel, foot), left = right within 0.75%.
- Solve: starting poses by mink per frame (from the torso, the previous frame, raised arms for bad frames), then Levenberg-Marquardt on the lengths with the poses eliminated (Schur), split over `C.FIT_PROCESSES` helper processes. Bad frames (over 6% of the torso off) are restarted from neighbours and raised arms. A frame whose own step would raise its cost a lot takes a smaller share of it.
- Two stages: at MediaPipe's scale, then scaled to the typed height (soles to ears held, the literature adding what is above) and fitted on.
- Output: lengths and SDs, ratios, rms and worst-frame error in % of the torso, tilt, `converged`, `stalled` (all steps refused though gain was expected), `literature_only`. A model is used (`subjects.fit_problem`) if not stalled, rms <= 3% and worst frame <= 6%; `converged` is only a note.
- Saved models: P001 version 10 (calib_TShirt_001 only, shoulder ratio 0.248), P003 and P004 version 2 (from 2026-11-30, before the stall fix), P002 none.

# Correcting poses
- `PoseSolver` (Live, in the pipeline's IK thread; Replay, through `replay.correct`) replaces each MediaPipe pose by the model's best-fitting pose: constant bone lengths, joints in limits. It solves at a body of `C.IK_BODY_M` (1.35 m, tuned on P001), so only length ratios count; results are scaled back to the person's size, `q` stays at the solving size.
- Per frame: mink from the previous pose (5 steps; 40 from the torso's place at a start), inertia toward the pose the recent movement predicts, optional rest rule that holds still parts. If an arm is far off in the image or in depth against MediaPipe's, five arm-in-front poses are tried and the cheapest taken if clearly better (at most every 0.2 s per arm).
- `correct_take` (Replay): frame by frame first, then with "whole take" a Gauss-Newton over each gap-free run with accelerations between frames; optional Gaussian smoothing. Parameters are `kinematics.Correction`, Settings tab "Correction", tried on Replay's correction panel.
- Corrected points have score 1; world metres relative to the mid-hip with MediaPipe's axes. Takes on disk stay raw: nothing corrected is written to CSV.
- `retarget` and `draw_subject` put a take's corrected movement on generated bodies (Population tab).

# Checking changes
`.venv/bin/python -m tools.regression [--whole] [--fit] [--scale] [--held-out] [--saved-model] [--save]`: measures P001's takes (px error, wrists behind, body yaw, arm jumps, time at limits) against `tools/regression_baseline.json`, exit 1 if worse. Six takes are held out (`C.REGRESSION_HELD_OUT`). MediaPipe is the reference, so it measures disagreement with MediaPipe, not error against the truth. The baseline holds model version 9 lengths and predates the arm retry, so a run marks takes as worse until it is saved again with `--save` (the user's call).

# Loose ends and things still to try
- No ground truth: no tape measurements for anyone, no lab data. Nobody has looked at the corrected skeleton on video after the 2026-12-01 changes.
- Values tuned on P001's takes (inertia on P003/P004): `IK_BODY_M`, arm retry thresholds, priors, acceptance limits.
- Overhead arms: the swing cone near 180 degrees lets a small turn drop the arm; an overhead cap and a swing-dependent twist range were tried and not taken (no numeric source).
- Arms through the body: no collisions (mink has `CollisionAvoidanceLimit`).
- Shoulder adduction is unlimited (no readable source). Most-used limits: hip twist, ankle inversion.
- Odd takes: TricepCurl_001 (right arm jumps), Nothing_001 and Swing_002 (left wrist behind), Squat_005/009 (shoulder twist at its limit).
- The fit picks frames evenly in time, so the time a pose is held sets its weight; the shoulder ratio varies 0.237 to 0.249 with the frames.
- P003 and P004 not refitted since the stall fix; P004's frame 21 has its left arm behind.
- `limits_deg` is saved in the model but never read (the solver uses `constants.py`).
- Floor contact, camera tilt (P003, P004 about 20 degrees) and a 45-degree calibration view are not modelled or recorded.
- Joint angles are not written to the CSV (`q_*` columns stay blank).
