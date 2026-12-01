---
name: replay-inertia-plan
description: "Approved design (2026-11-29): inertia in the pose solver, settings bar, Replay tab, MuJoCo 3D body with the neck at 0; three steps with a check after each"
metadata:
  type: project
---

Status (2026-11-29): all eight tasks coded and tested without a webcam; the user's check is pending. Related: [[calibration-plan]], [[live-signals-plan]].

As built, where it differs from the text below:
- Inertia values "B", chosen by the user: Live misses the target in one cell (P004 torso 1.7 mm against 1.6) but follows 1 Hz turns and nods at full size. The "steady" values met it but halved a 1 Hz turn and lagged 100 to 167 ms.
- With B the trunk joint's flexion shows 10 to 15% of its size (72% without inertia): the bend goes to pelvis and hips. Positions stay right (neck error 5 to 12 mm Live, under 1 mm whole-take). Trunk and hip joint angles are unreliable; a trunk SD of 12000 gives 88% but worse head jitter.
- Whole-take solve: joint limits are a stiff penalty and clamped once at the end (clamping each step stalled it); a limit also counts when a step would push through it.
- `FileClock` is in `lib/recordings/replay.py`; `FrameReader` checks every seek by the frame's time, as OpenCV's seeking was wrong on P004 in 12 of 40 cases. A video without CSV uses its own frame times. `ProgressWindow` has `on_open`.
- The 3D view draws the 18 corrected points with MuJoCo connectors, without shapes on `Body` or `PoseResult.q`: neck, shoulders and mid-hip are fixed to the trunk, so they give its axes exactly. EGL is loaded when first needed.
- Settings can be opened on any tab; while editing on Individuals, a save does not reload the list.

# Inertia, Replay tab and 3D body: design

## Intent
Corrected poses exist to reduce jitter but jitter more than MediaPipe's. Live becomes a
capture tab; a Replay tab plays takes back and forth with plots and a rotatable 3D body
whose torso stays still.

**Goals:** steadier corrected poses; settings bar above the tabs; Replay with transport,
plots, picker and 3D view.
**Non-goals:** corrected values in CSV (files stay raw); segment masses; normalised
plots; changes to image pixels; new pose models.
**Failure would be:** a steady pose that lags or flattens fast movement.

## Findings (P003, P004 calibration takes, also the fit's own data; no ground truth)
Median second difference in mm, positions relative to the mid-hip, original -> corrected:
torso 1.6 -> 5.9 and 1.6 -> 7.8; head 6.0 -> 11.1 and 6.8 -> 17.8; elbow/wrist
11.7 -> 13.3 and 11.2 -> 17.8; knee/ankle 9.4 -> 10.2 and 7.8 -> 11.1.
- Most of it is depth. Nothing in `PoseSolver` links frames except a weak `DampingTask`.
- Torso axes alone move the jitter into the limbs (P004 knee/ankle 20.8).
- Damping 5 instead of 0.1: torso 3.6, head 7.1 and 8.4; pixel error about the same.
- 11-frame zero-lag smoothing: 1.1 to 3.2 everywhere; movement loss not measured.
- EGL rendering works (0.6 ms, trivial scene), GLFW crashes. Not tested inside Tk.

## Approaches
- Inertia: inside the solver (chosen) or a filter after it (lags, ignores the image,
  can break limits).
- Replay: own class (chosen) or a mode of the Live loop (in-order frames fight scrubbing).
- 3D: MuJoCo off-screen (chosen) or matplotlib 3D (fallback if EGL fails).

## Decided by the user
- Unit-free inertia, no masses, for Live (past frames) and Replay (past and future).
- Trunk still bends. 3D origin: the neck point. 3D axes: the trunk's. Scale: body length.
  Normalised pose in the 3D view only.
- Replay reads the raw CSV; a video without one is run through the model once.
- Ticked signals are shared by both tabs.
- Order: inertia, then settings bar and Replay, then 3D. Stop for a check after each.
- Step 1 target: corrected jitter at or below the original in every group on both
  takes, pixel rms up by at most 0.3 px. If missed: stop and report.

## Step 1: inertia (`lib/modeling/kinematics.py`, `constants.py`)
- Live: an `InertiaTask(mink.Task)` pulling q to the pose predicted from the last two
  frames. SD per joint group = acceleration SD * dt^2, so true frame times matter:
  `PoseSolver.solve` gets the frame time. First frame, lost person, source or model
  switch: no prediction.
- Replay: `smooth_take(...)`, a generator (progress, cancellable): starts from the Live
  solution, then Gauss-Newton over all frames with the same residuals plus squared
  accelerations between neighbours, gaps excluded. Limits by `clamp`. Runtime unmeasured.
- Report: jitter table, pixel rms, IK ms per frame, and lag on a synthetic fast movement
  with known truth, for Live and Replay separately.
- Risk: the target's torso part may be out of reach for Live. MediaPipe's hips hardly
  move (0.4 mm) because its world origin is there; damping alone got 3.6.

## Step 2: settings bar and Replay tab
- Settings button in a bar above the notebook; greyed as today.
- `interface/tabs/replay_tab.py` (new). `SignalPlot` and `FileClock` move to a shared file in
  `interface/`. Load, and Play on the Individuals tab, open Replay. Live loses file
  playback and keeps Capture, models, both "Show" boxes, plots and picker.
- Controls: to start, frame back, play/pause, frame forward, to end, slider. Real-time
  pace from `FileClock`; display frames may be dropped, as poses are computed beforehand.
- Opening: `ProgressWindow`. Raw CSV if present; a take without one, or an outside video,
  is run once through the model selected in the top bar. Correction as today: folder owner's
  converged model, the take's field of view, MediaPipe only; otherwise the reason is shown.
- Video unmirrored; frame N of the video must be row N. cv2 seeking on phone H.264 is to
  be checked first; if inexact, decode in order and cache.
- Plots: the whole take with a cursor. Same picker widget, same stored selection.
- Entering Replay releases the camera, leaving it pauses. Locked during prompt, countdown
  and take.
- The same take can show different corrected curves here than were seen live: whole-take
  solve against causal solve.

## Step 3: 3D view
- EGL inside Tk is tested first. Capsules and spheres on `Body` (no masses, no contacts),
  rendered to an image in a Tk label. Drag rotates, wheel zooms, double-click resets.
- Points moved to the neck, turned by the trunk's rotation, divided by body length. Where
  there is no corrected pose the panel says why: so P001 (not converged) and P002 (no
  model) show no body.

## Left to the builder
Widget sizes, colours of the 3D parts, solver step counts, file name of the shared module.
Rules in `.claude/rules/` are updated with each step. Tests are scratch scripts;
recordings are never written; work on `main`, no commits unless asked.
Base: commit 87389d4 (live signals).

Settled with the design: all file playback moves to Replay; Replay plots show the whole take with a cursor.

# Implementation steps

**Constraints:** the rules in `.claude/rules/` hold; fixed values in `constants.py`; one thread, `root.after`; no SciPy import (decided in [[calibration-plan]]); no commits, no branch, no test folder; recordings are only read. Tests are scripts in the session's scratch folder, run with `.venv/bin/python -B`, on copies in a temporary recordings folder. Each task: write the test, see it fail, code, see it pass. Stop for the user's check after tasks 3, 6 and 8.

**Files:** `lib/modeling/kinematics.py` (inertia, whole-take smoothing, 3D transform), `lib/recordings/replay.py` (new: a take's poses), `interface/components/playback.py` (new: `SignalPlot`, `FileClock`, moved), `interface/tabs/replay_tab.py` (new), `interface/components/body_view.py` (new: 3D), `interface/user_interface.py`, `constants.py`, `settings.py`.

## Review focus
Conditions the design implies, each tested in the task named:
- Person lost for some frames: no prediction or acceleration across the gap (1, 2).
- Irregular frame times (webcam about 20 fps): SDs follow the true dt; equal times do not divide by zero (1, 2).
- Seeking in a phone video shows the frame of the same CSV row (4).
- Closing the window, switching tab or cancelling while a take is being opened: no crash, nothing half-open (5).
- No EGL, no converged model or a 2D model: the 3D panel gives the reason and the rest works (7).

## Task 1: Live inertia (`lib/modeling/kinematics.py`, `constants.py`, `interface/user_interface.py`)
- Constants (all assumptions, tuned in task 3): `INERTIA_SD_ROOT_POS` m/s², `INERTIA_SD_ROOT_ROT` and `INERTIA_SD_JOINT` (per joint group, with a default) deg/s², `INERTIA_VELOCITY_KEEP` (share of the velocity predicted to continue), `INERTIA_MAX_GAP_S`.
- `class InertiaTask(mink.Task)`: `set_target(q_pred, sd)` with `sd` (nv,) or no target (zero error). Error is the tangent difference `mj_differentiatePos`, Jacobian identity, divided by `sd`. Own class because mink's `PostureTask` may leave out the free joint (check). Root included.
- Prediction: q1 plus keep * dt / dt_prev * (q1 minus q2) in the tangent, then `clamp`; `sd = acceleration SD * dt²`.
- `PoseSolver.solve(res, t: float)`: seconds. `reset` also clears the history; dt <= 0 or above the maximum gap clears it. `PoseApp._correct(res, w, h, t)` passes `t_src`. The fit does not use the task.
- Test: constant-velocity synthetic movement recovered; after a gap the first frame equals the solve without inertia; uneven dt accepted; bone lengths constant, limits held; the fit's result on P003 unchanged.

## Task 2: Whole-take smoothing (`lib/modeling/kinematics.py`)
- `smooth_take(solver: PoseSolver, results: list[PoseResult], times: np.ndarray)`: generator of (fraction, text), returns `list[PoseResult | None]`, the corrected poses.
- Start from the Live solution. Gauss-Newton with step damping, robust residuals of the solver, plus for every three consecutive frames of a gap-free run the acceleration over its SD (identity approximation for the tangent derivatives). Block-pentadiagonal system by block Cholesky in NumPy. `clamp` after each step; a step that raises the cost is refused.
- `PoseResult` building is shared with `PoseSolver.solve` (one helper from q to result).
- Constants: `SMOOTH_ITERATIONS`, `SMOOTH_TOLERANCE`.
- Test: synthetic take with noise: error to the truth below the Live solution's; a 3 Hz arm swing keeps at least 95% of its amplitude; a gap splits the runs; cancelling the generator leaves the solver usable; runtime on P004's 358 frames reported.

## Task 3: Tune and report; stop for the user
- Script: the design's jitter table (original, corrected before, Live, smoothed) on P003 and P004, pixel rms against the raw points, IK ms, and lag in ms on the synthetic swing.
- Pass: every group at or below the original and pixel rms up by at most 0.3 px, Live and Replay each. A miss is reported with the numbers, not tuned around by hiding the metric.
- `coordinates.md`, [[calibration-plan]] updated.

## Task 4: Poses of a take (`lib/recordings/replay.py`)
- `class ReplayTake`: `path`, `model_key`, `unit`, `times`, `results`, `corrected`, `corrected_reason`, `w`, `h`, `body_model`.
- `read_raw(csv_path, w, h) -> (model_key, dict[int, PoseResult])`: raw rows to the same `PoseResult` as a model's (`to_common`, `raw` filled). ValueError if not a raw CSV.
- `open_take(path, model_key, body_model, hfov, reason)`: generator like `smooth_take`, returns a `ReplayTake`. Raw CSV if there is one, else a fresh `load_model(model_key)` over all frames, closed at the end also on cancel. Corrects only MediaPipe results with a body model.
- `class FrameReader`: `frame(i)`; sequential reads when `i` is next, else a seek. First check exactness of cv2 seeking on every stored video against in-order decoding; if any frame differs, decode in order from the nearest earlier checkpoint.
- Test: results from P003's raw CSV equal the pose CSV to its rounding; frames without rows are not found; `frame(i)` in random order equals in-order decoding; old layout without a raw CSV runs the model.

## Task 5: Settings bar and Replay tab
- Move `SignalPlot` and `FileClock` to `interface/components/playback.py`, code unchanged except: `SignalPlot.show_take(times, results, corrected, unit)` (whole take, x axis the take's length) and `set_cursor(t)` (a vertical line; only it is redrawn while playing, by blitting).
- `interface/tabs/replay_tab.py`, `class ReplayTab(parent, pick_context, on_signals)`: `frame`, `load_file()`, `open(path)`, `pause()`, `close()`, `set_selection(selection)`. `pick_context(path)` gives body model, field of view, reason and selected model from `PoseApp`.
- Controls as in the design; opening through `ProgressWindow`; `PLOT_CURSOR_FPS` and the slider in frames. Playing follows the clock and may skip display frames. Overlay boxes as on Live; unmirrored.
- Picker: one `SignalPicker` per tab; a change in one calls `set_selection` on the other without firing `on_change` again.
- `PoseApp`: bar with Settings above the notebook; Load, `play_file`, `end_file`, `file_clock` and the file branch of `_tick` removed; `_on_tab_changed` for three tabs; Individuals' Play calls `ReplayTab.open`. `_find_body_model` takes the path as a parameter.
- Test under Xvfb on copied takes: open, step, seek, play to the end; ticks shared; cancel while opening; closing the window while opening; Capture locks Replay; Live camera released and reopened (with a fake camera).

## Task 6: Rules, docstrings, measured speed; stop for the user
- `code-reuse.md`, `recording-csv.md`, module docstrings. Report fps of playback with 0, 6 and 20 curves and the opening time of P003 and P004. The webcam check is the user's.

## Task 7: 3D body
- EGL inside Tk first (script). If it fails, stop and ask about the matplotlib fallback.
- `Body(lengths, visible=False)`: with `visible`, capsules between the joints and spheres at the points, contacts off. `lib/modeling/kinematics.py`: `body_relative(body, q) -> (q_view)` that puts the neck point at 0 with the trunk's axes; lengths divided by body length for the drawing only. `PoseResult` gets `q` (full configuration) from the solver, needed to draw the pose.
- `interface/components/body_view.py`, `class BodyView(parent)`: `frame`, `show(body_model, q)`, `show_reason(text)`, `close()`. Off-screen `mujoco.Renderer`, drawn only when q or the camera changes; drag rotates, wheel zooms (limits in constants), double-click resets. Constants: size, colours, start camera.
- Test: neck and both shoulders still within 1e-6 over all frames of P004, body length 1; render time reported; missing EGL and missing model show a reason.

## Task 8: Join and final check; stop for the user
- `BodyView` in `ReplayTab`, following the cursor; switching takes swaps the model; closing frees the renderer. Playback fps reported with the 3D view. Memory status, `MEMORY.md` line and rules updated.
