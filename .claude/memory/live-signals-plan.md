---
name: live-signals-plan
description: "Approved design (2026-11-29): the Live tab's arm table and plots become a signal picker with configurable plots, original and corrected; coded, webcam check pending"
metadata:
  type: project
---

# Configurable signals on the Live tab

Superseded in part (2026-12-01): what is plotted, and where the picker and the numbers table are, is in [[custom-plots-plan]].

Status (2026-11-29): coded and tested without a webcam; the webcam check is pending. Work on `main` ([[always-use-main]]), no commits unless asked.

## Intent
The Live tab is tailored to one arm exercise. The user wants to choose what is tracked, organised by category and body region, with a colour per signal, and to overlay original and corrected versions that stay easy to tell apart. Why they want it beyond that was not stated.

Findings: corrected positions agree with MediaPipe's (each axis correlates 0.98 or more, median difference about 2 cm on P003 and P004), but point angles differ by a median of 3 to 22 degrees per joint (neck, knees and ankles most). IK and curves: 29.4, 29.5 and 27.7 fps with 0, 6 and 21 curves on a 30 fps file. Simulated webcam (P001's video, 4-frame buffer), 8 s take: 0, 7 and 23 frames dropped with 0, 6 and 20 curves; the old five plots with the corrected skeleton dropped 22. OpenCV's antialiased lines of thickness 1 and 3 come out about 1 and 5 px wide.

Changed after the review, so different from the steps below: `History` and `Track` (growing arrays) replace `Pose`, `Sample` and `pose`, and `curve` takes a track; the smoothing margin grows with a low speed EMA weight; dots below 3 px radius have no outline; ticking only rewrites the `plot_signals` entry of `settings.json`, and refuses if the file is not valid. On a frozen plot that holds corrected poses the corrected boxes stay enabled.

Left as they are, reported to the user: a corrected-only signal ticked with a 2D model cannot be unticked (greyed, ticks kept); a solver restart takes 40 to 47 ms, so a flickering detection costs frames.

**Non-goals:** CSV output of corrected values (files stay raw); smoothing the model's twists; root position and quaternion as signals; a numeric readout next to the signals (offered, not chosen).

## Approaches considered
- Plots: by quantity (chosen), by signal (clearer overlay, slow beyond about 8 axes), by region (dropped: mixes units).
- Values: keep every frame's poses and derive curves at redraw (chosen: a late tick shows its past, a frozen take stays explorable), or compute ticked signals only.
- Solver: on every frame when possible (chosen, about 5.5 ms per frame), or only when needed.

## Decided by the user
- Arm table and arm plots both go; picker where the table was, plots below.
- Signals: position x, y, z and speed of the 18 points; point angles; the model's joint angles, corrected only.
- Point angles, unsigned, 180 = straight: per side elbow, wrist (elbow-wrist-hand), shoulder (hip-shoulder-elbow), hip (shoulder-hip-knee), knee, ankle (knee-ankle-foot); neck (head-neck-mid-hip).
- Picker: region tabs (head and trunk, left arm, right arm, left leg, right leg), category sections inside. Nothing ticked at first.
- One colour per signal; the original in a lighter shade, the corrected in the full colour on top.
- Thickness, plots and skeleton: original 2.4 pt and 3 px, corrected half (px rounded down, at least 1). Settings minimum for bone thickness becomes 2. Corrected joint dots half radius.
- Exported videos share the thicker original skeleton.
- Corrected positions in the fitted model's own metres, relative to the hip midpoint. Known consequence: a 1 to 4% scale gap against MediaPipe.
- Corrected curves continue where the original has a gap.
- Ticks and colours persist in `settings.json`.

## Design
- `lib/ui/signals.py` replaces `lib/arm_metrics.py`: registry (id, label, region, category, quantity, has original) and one function from stored frames to a curve. Keeps the speed EMA and the gap rules.
- `lib/modeling/kinematics.py`, `PoseSolver.solve`: adds `world` (model points minus mid-hip) and the joint angles of `to_state`, carried on `PoseResult`.
- `interface/components/signal_picker.py` (new): scrollable region tabs; rows with original, corrected and colour controls. Corrected is greyed without a usable model or MediaPipe; ticks are kept.
- `interface/user_interface.py`: `ArmTable` removed, `ArmPlot` becomes `SignalPlot`: one axis per ticked quantity (x, y, z, speed, angle, model angle; at most 6), legend per axis. "Show corrected" only controls the overlay.
- `lib/common/drawing.py`, `draw_skeleton`: thickness and joint radius parameters.
- `settings.py`: one `plot_signals` entry, kept by `save`, not in the Settings window, untouched by Reset to defaults. Written when a choice changes.

## Assistant's calls, approved with the design
- Frames are kept 1 s beyond the window, so the speed smoothing does not restart at its left edge.
- A newly ticked signal takes the next free colour of a fixed palette; the original is it blended towards white.
- `ARM_SCORE_THRESHOLD` becomes `SIGNAL_SCORE_THRESHOLD`; the Settings labels lose the arm wording.
- Unused `ARM_*` and `PLOT_COLOUR_LEFT/RIGHT` go, with the Settings `linked` option that only served them.
- `.claude/rules/` (code-reuse, constants, coordinates) and the module docstring are updated to match.

## Verification
Synthetic poses with known angles and speeds; settings round trip; playback of an existing take with several signals ticked, reporting fps. Recordings are never written. The webcam check needs the user.

# Implementation steps

**Baseline:** the working tree of 2026-11-29 16:40, with the uncommitted "Show corrected" work. No commits, no test folder in the repo: tests are scripts in the session's scratch folder (as for [[calibration-plan]]), run with `.venv/bin/python`. The rules in `.claude/rules/` hold. Each task: write the test, see it fail, code, see it pass.

## Review focus
Conditions the design implies, each with a check in the task that owns it:
- The active individual changes while live: corrected curves must not join two people's models (task 5).
- `settings.json` has an unknown signal or a bad colour: that entry is ignored, the app starts (task 3).
- `settings.json` cannot be written: status text, no crash (task 5).
- A signal is ticked or recoloured on a frozen plot: it redraws at once (task 5).
- MoveNet or YOLO, or no person: blank curves, no exception (task 1).

## Task 1: Signals
Files: create `lib/ui/signals.py`, delete `lib/arm_metrics.py` (its last user goes in task 5; delete it there), `constants.py`.
- `class Pose(NamedTuple)`: `pos` (18, 3), `score` (18,), `state` (32,) or None. `class Sample(NamedTuple)`: `t`, `original: Pose | None`, `corrected: Pose | None`.
- `pose(res: PoseResult | None) -> Pose | None`: None when nothing was found or `pos` is None.
- `@dataclass(frozen=True) Signal`: `id`, `label`, `region`, `category`, `quantity`, `has_original`.
- `SIGNALS: dict[str, Signal]`. Ids: `<point>.x`, `.y`, `.z`, `.speed`; `<joint>.angle` (`left_elbow.angle` ... `neck.angle`); the column name for the 32 columns `C.STATE_COLUMNS[7:]`. Count: 18 * 4 + 13 + 32 = 117.
- `curve(signal_id, version, samples, unit) -> np.ndarray` with `version` `"original"` or `"corrected"`; NaN where missing. An angle uses x and y only when `unit` is `"px"`. Speed: displacement per time step, EMA with `C.SPEED_EMA_ALPHA`, restarts after a gap. Points below `C.SIGNAL_SCORE_THRESHOLD` are missing.
- Constants: `SIGNAL_REGIONS`, `SIGNAL_CATEGORIES`, `SIGNAL_QUANTITIES`, `SIGNAL_ANGLES` (joint -> three points), `SIGNAL_SCORE_THRESHOLD`, `PLOT_SMOOTHING_MARGIN_S = 1.0`.
- Test: 117 ids, each in one region; right-angle elbow gives 90, straight gives 180; a point moving 1 m/s at 30 fps gives 1.0 within 1%; a low score gives NaN and restarts speed; corrected continues there; px samples give blank z; None poses give NaN.

## Task 2: Corrected 3D output
Files: `lib/modeling/models.py`, `lib/modeling/kinematics.py`.
- `PoseResult(..., state=None)`: (32,) degrees in the order of `C.STATE_COLUMNS[7:]`.
- `PoseSolver.solve`: `world` = model points minus the mean of both hip sites, passed through `to_common` (unit becomes `"m"`); `state` from `to_state`.
- Test on a stored take of P003 or P004 (read only): mid-hip of `pos` is 0 within 1e-6; upper arm length constant over frames within 1e-6 m; `state` finite, 32 long; image points identical to before the change.

## Task 3: Settings and thickness
Files: `settings.py`, `constants.py`, `lib/common/drawing.py`.
- `settings.plot_signals() -> dict` and `settings.save_plot_signals(value: dict)`: id -> `{"original": bool, "corrected": bool, "colour": "#rrggbb"}`. `load` drops malformed entries with a printed line; `save` keeps the key; both writers use one atomic helper. Ids are checked by the picker, as `settings.py` must not import constants.
- `BONE_THICKNESS_PX = 3`, its Settings range 2 to 30; `CORRECTED_SCALE = 0.5`; `PLOT_LINE_WIDTH_PT = 2.4`; `PLOT_PALETTE` (10 hex colours); `PLOT_ORIGINAL_TINT = 0.5` (share of white).
- Remove `ARM_*`, `PLOT_COLOUR_LEFT`, `PLOT_COLOUR_RIGHT` and `Field.linked` in task 5, when nothing uses them. Labels: "Signal score threshold", "Speed smoothing (EMA weight)".
- `draw_skeleton(..., colour=None, scale=1.0)`: `max(1, int(C.BONE_THICKNESS_PX * scale))`, the same for the joint radius. The export call is unchanged.
- Test: `save` keeps `plot_signals`; reset does not touch it; malformed entry ignored; drawn line widths 3 and 1 px.

## Task 4: Picker
Files: create `interface/components/signal_picker.py`.
- `class SignalPicker(parent, selection: dict, on_change)`: `frame`, `selection`, `set_available(corrected: bool)`. `on_change(selection)` is called after every tick or colour change.
- Region tabs (ttk.Notebook), each a scrolled frame as high as the video; sections by category; row: label, original (`-` when the signal has none), corrected, swatch opening `colorchooser`. First tick assigns the first unused `C.PLOT_PALETTE` colour. Ids not in `SIGNALS` are dropped.
- Test under Xvfb or the desktop: ticks produce the expected dict; greyed corrected keeps its tick.

## Task 5: Live tab
Files: `interface/user_interface.py`, `constants.py`, `settings.py`, delete `lib/arm_metrics.py`.
- `class SignalPlot(parent)`: `clear(t_origin, unit)`, `add(t_now, original, corrected, rolling)`, `set_selection(selection)`, `redraw()`. Axes rebuilt only when the set of ticked quantities changes; text hint when none is ticked. Curves are computed over the visible window plus the margin only. Original: tinted colour, 2.4 pt, below; corrected: full colour, 1.2 pt, above. Legend per axis, font 7.
- `PoseApp`: `arm_tracker` and `ArmTable` go; `_correct` always solves when `_can_correct`; `_compose` draws the corrected skeleton only if "Show corrected" is ticked, with `scale=C.CORRECTED_SCALE`. When the solver is rebuilt for another model or size and the plot is not frozen, the plot is cleared. `_sync_buttons` calls `picker.set_available`.
- `_signals_changed(selection)`: `plot.set_selection`, `plot.redraw`, `settings.save_plot_signals`; OSError goes to `status_rec`.
- Docstring of the module rewritten for the new layout; `Arm table and plots` section replaced.
- Test: the app on a copied take in a temporary recordings folder, ticks set from code: curves present for both versions; file end freezes, a new tick on the frozen plot draws; changed individual clears; read-only settings gives a status text. Report loop fps with 0, 6 and 20 curves.

## Task 6: Rules and memory
Files: `.claude/rules/code-reuse.md`, `constants.md`, `coordinates.md`, `.claude/memory/calibration-plan.md` (its stage 3 notes say table and plots stay raw), this file's status, `idea-ledger.md` is not changed unless the user asks.
- Check: no mention of `arm_metrics`, `ArmTracker`, `ARM_` or `PLOT_COLOUR_` is left in code, rules or docstrings.
- Then the user's webcam check: live, with a converged individual, ticking and colouring while moving.
