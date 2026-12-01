---
name: calibration-plan
description: "Approved plan (2026-11-29): calibration or pose takes, fitted fixed body lengths, live IK with MuJoCo and mink; three stages, gate after the fit"
metadata:
  type: project
---

# Calibration capture, fitted body lengths, live IK

Status (2026-11-29): stages 1 and 2 coded and tested without a webcam; the webcam check of Capture is pending. At the gate: no model has been saved for P001, waiting for the user's tape measurements. Stage 3: display part coded 2026-11-29 (see below), webcam check pending; the CSV part is not started.

## Centre points of head and hands (2026-11-30, user decision)
Replaces what the text below says about knuckles, ears, forearm and neck twist and the 38 DOF.
- `hand_width` and `head_width` are gone; the model is fitted to the mean of the ears and of each hand's index and pinky knuckles (`C.POINT_SOURCES`, lowest score). The literature's hand breadth is the full width of an open, flat hand, ours ran between knuckle points, and the fit did not determine it (5.4, 2.9 and 1.0 cm for P003, P004 and P001). Its rows stay in the ratio CSV, unused.
- Neck and forearm twist cannot be seen that way and are held at zero (user choice), as `(0, 0)` in `C.KIN_LIMITS_DEG`: the forearm's hinge is left out, the neck's twist is clamped. 36 DOF; the state columns stay, with zeros.
- Cost: the wrist takes up the forearm's rotation, so wrist angles are not true wrist movement; P003's left wrist reaches its ulnar limit.
- Saved models still work, their two widths are ignored. They have not been refitted; refitting and saving is the user's (P001's is after the rework below, P003's and P004's before it).

Since 2026-12-01 joint limits are a penalty in the length steps and a stalled fit is refused: [[fit-stall-plan]].

## Rework of the fit (2026-11-30)
Replaces what the text below says about height, start poses and the gate.
- **Height** (user: the model must have the typed height). Two stages: at MediaPipe's scale as before, then everything scaled to the height and fitted on with ankle + body + neck + ear-to-crown held at it. Ear-to-crown is ANSUR's average share. `body` varies around the literature's (SD of body/stature); fixing it pushed the gap into neck and ankle, and starting at the height got stuck (P004 9.5 px). The z column compares with the literature at the typed height. `sd_cm` then has the scale in it.
- **Local minima**: P001's raised-arm frames were trapped. Bad frames (over `C.FIT_RETRY_PERCENT` of the torso) are started again from the nearest good frames and from raised arms (Halton-spread); either one alone was enough on P001 once the raised poses were spread evenly. Joint limits unchanged.
- **Acceptance**: `rms_percent` <= 3 and `worst_percent` <= 6 of the torso's image length (`subjects.fit_problem`), from three people. `converged` is only a note; models without the numbers use it. P001 went from 17 px to 2.2 (1.4%).
- **Settings, tab Fit**: steps per stage (150, no documented reason), starting frames and raised poses, both limits.
- **Facing and tilt check**: holding turn or tilt up to 15 degrees off moves shoulder width <= 0.7 cm and torso <= 0.4 cm, so neither explains P001's shoulders (32.5 against 37.4 cm).

Deviations of stage 2 from the text below:
- Height constraint on shoulder height (user approved): ANSUR acromial height, 82.0% of stature, minus `C.ACROMION_OFFSET_CM`, an unsourced 4 cm. No ear-to-vertex.
- No camera tilt parameter (a free root already absorbs it) and no smoothness between frames (they are spread out): a weak pose prior (`C.FIT_SD_POSE_DEG`) settles twists and depth. The mean pelvis tilt is only reported.
- SDs count each take as `C.FIT_EFFECTIVE_FRAMES` frames; several prior means and all prior SDs are assumptions, marked in `constants.py`.
- mink gives each frame's starting pose; the length fit is own Levenberg-Marquardt. SciPy came in as a dependency but is not imported.

Findings on P001: rms 1.8 px; 50 to 70 degrees field of view moves the limb lengths by at most 1.4 cm. The depth term matters more: without it the forearms go from 23 to 26 cm and the torso from 56 to 52. Left/right agreement is imposed by a 1 cm prior, so it is no evidence. Hand width is not determined.

Stage 3 as built, by user decision (display only):
- `PoseSolver` corrects each frame of the webcam or a played file on the Live tab, not only pose takes; "Show corrected" checkbox, off at start, magenta, all points drawn. Files stay raw. Since [[live-signals-plan]] the pose is corrected whenever it can be, and can be plotted; the checkbox only controls the overlay.
- The gate became a rule: only converged models; otherwise the checkbox is red and disabled, with the reason in the status line. P001 (not converged) and P002 (no model) are red.
- The owner of a take's folder decides the model, else the active individual. The take's own field of view is used.
- mink with 5 steps per frame, 40 at a start; no pose prior. Inertia between frames since [[replay-inertia-plan]]. The own Levenberg-Marquardt with the prior got stuck on P001 and P004 (6 and 11 px rms).
- Not done, not asked: `q_*` and `model_version` in the CSV.

Findings of stage 3: IK 5.5 ms per frame, about 33 to 37 fps in playback with MediaPipe; 1.7 (P003) and 2.2 px rms (P004) on the takes they were fitted from, so not independent. Height scale against MediaPipe's differs by 1 to 4% and rescaling the depth made no difference. Twists jump: forearm and shoulder twist reach 26 to 34 degrees between frames at the 95th percentile.

## Context
Each person should have one set of fixed body lengths. Calibration takes set them; pose takes always use them. MediaPipe's raw medians are unsuitable: on P001's calibration take (`calib_20261129_115727`) the thighs differ by 3.3 cm left to right and segment scale ranges 2.2 to 3.1 px/cm. Verdicts: [[idea-ledger]]. Design background: [[kinematic-model-proposal]], [[rom-anthropometry-references]].

Work stays on `main` ([[always-use-main]]); no commits unless asked. Each stage stops for approval.

## Decided
- MuJoCo + mink (user choice over plain NumPy). No SciPy.
- Three stages with a gate after the fit.
- `calib_` / `pose_` filename prefix, chosen in the Capture prompt; Pose preselected.
- Fit button prompts for one or more calibration files, shows the result, writes only on Save.
- Fit refuses without height or with a non-MediaPipe take. Blank or "other" sex uses the mean of the male and female references.
- Calibration capture forces MediaPipe.
- Uncalibrated pose takes are allowed with a notice and blank `q_*`.
- Live IK writes `q_*` in the pose CSV, plus one model-version column. A refit never updates old takes.
- Custom swing-twist limits; zero is the anatomical position.
- Camera field of view is a constant, editable in Settings; default 60 degrees horizontal is an assumption.

## Verified facts
- Venv: Python 3.12, NumPy 2.5.5, mujoco 4.0.1, mink 1.4.0, daqp; all three pose models still run next to them. MuJoCo ignores a site's position if it was compiled at the body's origin, unless `site_sameframe` is reset.
- MuJoCo limits a ball joint by total rotation angle only; mink's `ConfigurationLimit` does the same. mink's `Task` and `Limit` can be subclassed.
- A synthetic NumPy IK workload of this size took about 3 ms per frame. mink's own cost is unmeasured.
- `subjects.save` keeps unknown keys, so `kinematic_model` survives form edits. `subjects.takes` and `FileClock` need no change for the prefix.

## Stage 1: Calibration or Pose at Capture (coded)
`C.TAKE_KINDS` and `C.CALIB_MODEL`; kind radio buttons and notice in `CapturePrompt`; `rec_kind` in `PoseApp`; prefix rule in `.claude/rules/recording-csv.md`.

## Stage 2: Model and fit
**Dependencies:** `mujoco` and `mink`, installed into `.venv`, only after approval. There is no requirements file; ask before adding one. First check: import both, and run the existing app's models alongside them.

**`lib/modeling/kinematics.py`** (new; no UI, no CSV writing)
- `build_model(lengths)`: MJCF via `MjSpec`. Free root at the pelvis; trunk and neck ball; per side shoulder ball, elbow hinge, forearm twist hinge, wrist 2 hinges, hip ball, knee hinge, ankle 2 hinges: 38 DOF, matching `C.STATE_COLUMNS`. Sites at the 18 points plus knuckles, heel and toe tip (forearm and foot twist).
- `SwingTwistLimit(mink.Limit)` and a clamp after each step. Limits from constants with their reference-pack row ids; no limit where the pack has none (neck). Rows 856 and 128 are not used.
- `ReprojectionTask(mink.Task)`: pixel error of the sites under the pinhole camera, weighted by visibility.
- `DepthTask(mink.Task)`: weak, robust residual on MediaPipe world depth relative to the hips.
- `to_state(q)`: MuJoCo configuration to the CSV columns (unit quaternion root, swing-twist degrees).
- `fit(takes, height_cm, sex)`: a generator yielding progress, so the UI stays responsive through `root.after` (no threads).

**Fit:** Levenberg-Marquardt over shared lengths, per-frame pose and per-take camera tilt, on about 30 spread frames per take, read from `_raw.csv`. MuJoCo gives point Jacobians; length derivatives follow from each parent's rotation. Terms:
1. 2D reprojection, robust, weighted by visibility.
2. Weak depth, as above.
3. Stature: ankle height + shank + thigh + hip-to-shoulder + shoulder-to-ear + ear-to-vertex = typed height, with slack. Ankle height is in the reference pack; ear-to-vertex is not and must be sourced before coding.
4. Length priors from de Leva joint-centre values scaled by height / sample stature (thigh, shank; forearm is radiale-stylion, so looser). Upper arm and hip width have no joint-centre reference: loose priors only.
5. Soft left/right equality.
6. Joint limits, and smoothness between frames for unobserved twist.

**Known limits:** camera tilt and body lean are inseparable from images alone. The fit assumes the person is upright on average in the first calibration take, so tilt is only as good as that. Trunk flexion and pelvic tilt stay inseparable. From P001 alone, depth, joint axes and twist rest on priors.

**`subject.json`:** nested `kinematic_model`: `version`, `created`, `source_takes`, `camera_hfov_deg`, `height_cm` and `sex` used, `lengths_cm` and `sd_cm` (the ten fields plus torso, neck, head, hand and foot), `limits_deg`, `rms_px`. Older files also have `filled_fields`, see below. `version` increases by one at each Save. Joint limits are stored so that the model can be rebuilt from this file alone.
- `lib/recordings/subjects.py`: `save_model(subject, model)`, through the existing `save`. Since 2026-11-29 (user decision) it no longer copies lengths into the `*_cm` fields: those hold tape measurements only. Copies made before, listed in `filled_fields` and unchanged since, are not shown and are cleared at the next model save.

**`interface/tabs/subjects_tab.py`:** "Fit model" button, enabled in view mode with an active person; state set in `_sync`. File dialog (multi-select, starts in the person's folder, filtered to `calib_*.csv`, raw files excluded). Result window: each length, SD, typed tape value and difference, rms in pixels; Save and Discard. Leaving the tab, or closing the window, cancels the fit.

**Constants and Settings:** `CAMERA_HFOV_DEG` (Settings, Camera), fit weights, frames per take, prior SDs.

### Gate
Fit P001. The user enters height and sex, and measures 2-3 segments by tape. Report: left/right differences, distance to tape, rms in pixels, sensitivity to 50, 60 and 70 degrees field of view. Stage 3 starts only if the user accepts the result.

## Stage 3: Live IK
- Measure first: mink solve time on P001's recorded frames, then the loop fps in the app. If MediaPipe plus IK does not hold the camera rate, stop and report.
- `lib/modeling/kinematics.py`, `PoseSolver`: builds the model once per person, warm-starts from the previous frame, runs a fixed iteration cap. Same tasks as the fit; resets after a gap.
- `interface/user_interface.py`: solver made before the countdown, when the person has a model and MediaPipe is selected; stepped after inference during a pose take. A solver failure blanks that frame's cells and does not stop the take. Calibration takes and 2D models stay blank.
- `constants.py`: append `model_version` to `POSE_CSV_HEADER`, after the state columns, so older columns keep their positions.
- `lib/common/take_csv.py`, `write_pose_row`: optional `state` and `model_version`; blank by default. It stays the only writer of the pose CSV.
- `.claude/rules/recording-csv.md`: state columns and the new one.

## Verification
- **Stage 1:** with a temporary recordings folder, record each kind; check prefix, forced MediaPipe, cancel, Add new, notice, Load playback of both. Needs the user at the camera.
- **Stage 2:** synthetic test in a scratch folder (no pytest installed, no test folder in the repo): known lengths and poses projected with noise must be recovered; FK lengths constant; limits respected; Jacobians match finite differences. Then `save_model` on a copy of P001: typed values kept, unknown keys kept. Then the gate.
- **Stage 3:** synthetic pose sequence recovered; P001 replay residuals and timing; a real pose take with `q_*` filled, lengths constant to rounding, `model_version` present; old CSVs still play.
- Existing recordings are never written; P001's `subject.json` changes only when the user presses Save.

## Open
- Whether the depth term stays as strong, decided at the gate.
- The six calibration takes: recorded after the prototype passes the gate.
