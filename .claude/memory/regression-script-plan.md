---
name: regression-script-plan
description: "Approved plan (2026-12-01): tools/regression.py measures the pose correction on P001's takes against a stored baseline, before and after changes"
metadata:
  type: project
---

Status (2026-12-01): coded, baseline saved (48 takes, frame by frame, whole take, length fit), uncommitted. Step 0 of [[calibration-model-update-plan]]; related: [[pose-correction-problems]].

# Regression script for the pose correction

## Context
Step 0 of `.claude/memory/calibration-model-update-plan.md`. The next steps change the pose correction (arm start, joint limits, scale-free solving). A script measures the correction on the user's own takes before and after, so that a fix that breaks something shows up.

Tried read-only (model version 9, frame by frame): 1.5 to 4.1 s per take. Squat_008 6.8 px and Squat_004 19.6 px, both with both wrists behind in 100% of frames (MediaPipe 0%); Squat_003 left 17%; Rotating_001 3.3 px. So the faults are still there and the measures find them.

**Outcome:** one command that prints a table, marks what got worse and ends with an error code. No app code changes.

## Decided by the user
- All P001 takes with a raw CSV; a few held out.
- Frame by frame; whole take with `--whole`.
- A copy of model version 9's lengths; `--saved-model` uses the saved one.
- `tools/regression.py`, `tools/regression_baseline.json`, kept by git. The baseline holds take names, numbers and body lengths: no name, height or sex.
- Arm jumps are counted. Length fit only with `--fit`, nothing saved.
- Worse is marked, exit code 1; the baseline changes only with `--save`.

## Chosen here
- Held out: Squat_010, Squat_015, Lunges_005, Curl_002, PullDown_001, Swing_002 (no finding so far rests on them). A normal run neither runs nor shows them; `--held-out` and `--save` do, and `--save` does not print them.
- `settings.json` must not change the numbers: the script applies `settings.defaults()` (with the user's recordings folder) through `settings.apply`.
- Time at joint limits is reported but never "worse": tighter limits raise it.
- Run with `.venv/bin/python -m tools.regression`, so no path hack is needed.

## Design

### `constants.py`: new region "Regression script (tools/regression.py)", before the settings region
`REGRESSION_SUBJECT` "P001", `REGRESSION_HELD_OUT`, `REGRESSION_BASELINE` (path), `REGRESSION_BEHIND` 0.05 body lengths, `REGRESSION_LIMIT_DEG` 0.5, `REGRESSION_LIMIT_RATIO` 0.99 (swing cone), `REGRESSION_JUMP_DEG_S` 600, `REGRESSION_TOLERANCE` per measure (px 0.3, behind 1 point, yaw 1°, jumps 0.2 points, fit rms 0.05 and worst 0.5 points). All assumptions, marked so. Another session is editing this file: read it again just before, edit in place.

### `tools/__init__.py` (empty) and `tools/regression.py`
- `take_inputs(subject, name)`: results, times, w, h, field of view, from `replay.read_raw`, `replay.FileClock`, `video.open_capture` (size only) and `subjects.info`. No video is decoded.
- `class Runner(lengths)`, the object of `lib.common.worker.Helpers`: `measure(name, whole)` corrects with `replay.correct` (`Correction.defaults()` with `whole` replaced) and returns `measures(...)`.
- `measures`, per take:
  - `frames`, `corrected`: found and corrected.
  - `px`: rms distance of corrected to observed points in the image, those with weight (`PoseSolver.observed`, `raw` of the result).
  - `behind_left/right`, percent: wrist more than the margin behind the torso (z of `body_relative`) where MediaPipe's is not.
  - `yaw_mean`, `yaw_p95`: difference of `body_yaw`, corrected against MediaPipe's, wrapped.
  - `jumps_left/right`, percent: steps where the upper arm's direction in torso axes turns more than the threshold faster than MediaPipe's; not across gaps over `C.INERTIA_MAX_GAP_S`.
  - `limits`: percent of frames at each end of each joint angle, from `state`; swing cones by `Ball.swing_ratio`, twists by `lo`/`hi`.
- `fit_measures`: `kinematics.read_take` of all calib takes, `kinematics.fit` with the person's height and sex read at run time; `lengths_cm`, rms, worst, converged, stalled.
- Baseline file: `lengths_cm` and `model_version` of the copy; `takes` per method; `fit`. Written with `lib.common.values.write_json`. The first `--save` copies the saved model's lengths; later ones keep them.
- `main`: arguments `[take ...] --whole --fit --held-out --saved-model --save`. Takes run side by side on `Helpers` (longest first, at most `C.FIT_PROCESSES`), stopped in `finally`. Prints a row per take (value, baseline, mark when worse), totals, pooled limits, and takes that are new or missing. `--save` with named takes or `--saved-model` is refused. Without a baseline, values only.
- Recordings are only read.

### Rules and memory
- `.claude/rules/code-reuse.md`: one line for the script.
- `.claude/memory/regression-script-plan.md` from this, with its line in `MEMORY.md`; one line of status in `calibration-model-update-plan.md`.

## Order
1. Memory file. 2. Constants. 3. Script. 4. Checks. 5. `--save` baseline (frame and `--whole`, `--fit`). 6. Rules, status. No commit.

## Verification
- Measures: synthetic poses in a scratch script: a wrist put behind, a turned torso (yaw difference known), an arm that flips, a pose at each limit.
- The five takes agree with the numbers above (px, wrists).
- Two runs, and 1 against 12 processes: identical values.
- A worse correction is caught: the scratch script puts the arm start wrong on purpose (monkeypatched) and checks marks and exit code; an unchanged run ends with 0.
- With a changed `settings.json` value (a patched `settings` in scratch, not the real file) the numbers stay the same.
- `recordings/` unchanged: names, sizes and times before and after.
- Run times of the frame, whole and fit runs are reported; jumps are reported even if 0, then the threshold is questionable.

# As built
- Run times, 22 CPUs: frame by frame about 30 s, whole take 120 s, fit 17 s. 1 and 12 processes and repeated runs give identical values.
- Baseline means over the 42 takes not held out, frame by frame: 5.70 px, wrists behind 10.5 / 7.8% (left/right), yaw error 7.2 degrees. Worst: Squat_004 19.6 px and 100% behind on both sides, Squat_008 100%, Squat_017 56%, Lunges_003 51%, Squat_006 44%.
- The wrong shoulder width of model version 8 (37.35 cm) is caught on Rotating_001, exit code 1. A bad arm start (shoulders at -55 degrees) was recovered from on the two takes tried, so it was no test.
- The baseline is of the code before the cleanup of the same day; after it all 48 takes and the fit are exactly the same.

- `--scale` was added later ([[scale-free-plan]]).

# Cleanup of the model and calibration code (user request, same day)
- No unused function, import or constant was found in it. Removed: `filled_fields` (an older save_model's), fallbacks for models without ratios, body length or error numbers (none is stored), and loops that drove a generator by hand (now `lib.common.worker.relayed`). Comments that no longer held were corrected.
- A model without `rms_percent` and `worst_percent` is now refused.
- Left: `limits_deg` in the model is still written and never read (action 7 of [[pose-correction-problems]]); `_image_residual` and `_data_cost` repeat a formula, but merging them changes the rounding; the rest of the app was only searched for unused names.
