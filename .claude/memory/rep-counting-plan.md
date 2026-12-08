---
name: rep-counting-plan
description: "Approved plan (2026-12-07, extended 2026-12-08): rep counting on Live and Replay by one of four methods (phases, angle peaks, autocorrelation, signal peaks), Reps card with a Movement | Reps table; coded, webcam and window check pending"
metadata:
  type: project
---

Approved 2026-12-07, after [[live-predict-plan]] (it counts on the held labels of Live's predict
thread) and [[movement-model-plan]] (which listed rep counting as later work). No ledger entry:
the user went straight from the brainstorm to plan and implement.

## Goal
Count repetitions live, per top-level movement, whenever Live's Predict card is On (no capture
needed). A "Reps" card in Live's controls column: method drop-down, Reset, Movement | Reps table.
Never saved to disk.

## Decisions (made with the user)
- Three methods, **one at a time** (`C.REPS_METHODS`): Phases, Angle peaks, Autocorrelation. The
  method is kept in settings.json under `live_predict` (`"reps_method"`).
- **Rows**: the top-level labels of the selected model's `config["nodes"]` that have both an
  `Eccentric` and a `Concentric` below them (`reps.movements`). Others (Swing, Nothing) have no row.
- **Which movement**: always the model's held label at level 1; every method needs Predict On.
- **Phases**: a rep counts when a Concentric **ends**, after an Eccentric and a Concentric of at
  least `C.REPS_MIN_PHASE_FRAMES` (3) each, within one movement.
- **Angle peaks**: one angle **per variant** (the node holding the phases, e.g. Lunge>Left: left
  knee), learned when the model loads, in the predictor process, from the **train split arrays** of
  the model's dataset (`train.npz`: top = Eccentric progress <= 0.1, bottom >= 0.9; the angle whose
  medians lie furthest apart against their spread). Rep: down past 70% of the swing, back past 30%.
  If the dataset is gone, the method shows why and counts nothing.
- **Autocorrelation**: numpy only, no RepNet download. A learned counter with its own dataset and
  Train tab (full-length takes) was raised by the user and put aside: fix the untrained one first.
- **Reset** button only; another model or method also starts from 0.
- Defaults are constants (not Settings fields).

### Changed during coding, each asked and approved (2026-12-07)
Found on P001/pose_Squat_002 (36 annotated squats): model_006 calls the standing pause between
squats Nothing, and flickers to Row/Lunge for under a second 17 times mid-set.
- Autocorrelation keeps the angles of **every frame with a pose**, whatever its label; it starts
  over only when another counted movement settles, or none was seen for one window.
- Autocorrelation uses the angles' **first principal component** (not the mean autocorrelation of
  z-scored angles, which found 6 of 36), window **12 s**, least r **0.4** (was 8 s, 0.5).
- Angle peaks keeps its armed rep **through Nothing** (follows the last variant's angle).
- Angle peaks and Autocorrelation: another movement **settles** only after it was seen for
  `C.REPS_SWITCH_S` (2 s); Nothing frames neither add to that time nor clear it. Variants within
  the settled movement switch at once.

### Added 2026-12-08, each approved by the user (while writing artifacts/posesandbox-rep-counting-explained.html)
- **Signal peaks** (`"signal"`, `SignalCounter(AutocorrCounter)`): RecoFit-style (Morris et al. 2014)
  peak counting on the same PC1; peaks spaced >= 0.75 periods (highest first), >= 0.5 x the 40th
  percentile height, above z 0.5, at least 0.5 s old; each counted once (`last_peak`), so peaks
  skipped while there was no period are caught up while still in the 12 s window. Constants
  `REPS_SIGNAL_*`; `REPS_SIGNAL_TYPICAL` (40) was added beyond the approved list.
- `period` split into `principal` + `signal_period` (shared by both period counters).
- **Angle peaks**: a variant switch within the movement that follows the **same angle** keeps the
  armed rep (Squat ArmsStraight/ArmsCross/ArmsBar all use the right knee).
- **Autocorrelation**: once per restart, when the first period is found, credits the whole periods
  the kept angles already span (`credited`); crediting on every new period over-counted (85/36).
- **Tried and dropped**: a Progress method (count from predicted Eccentric/Concentric progress;
  never beat Phases) and letting the first movement settle at once (false Row/Lunge reps).

## Design (as built)
- `constants.py`, region Reps: `REPS_*`.
- `lib/learning/reps.py` (numpy only): `movements`, `variants`, `Peak`, `learn_peaks`, `Counter`
  (with `_settle`), `PhaseCounter`, `PeakCounter`, `principal`, `signal_period`, `period`,
  `AutocorrCounter` (with `_keep`), `SignalCounter`, `make`, `count`.
- `interface/processes/predict_process.py`: "ready" answer is now
  `("ready", frames, levels, nodes, peaks or problem text)`.
- `interface/processes/pipeline.py`: `Pipeline.set_reps(method)`, `reset_reps()`; `_Model` keeps
  `nodes`, `peaks`, `loaded`, the last frame's `state`/`valid`; the predict thread rebuilds the
  counter on (model loaded, method, reset) change and sets `Result.reps = (method, counts, problem)`.
- `interface/components/reps_card.py`: `RepsCard` (Combobox, Reset, Treeview, note).
- `interface/user_interface.py`: card under Predict, `_store_live_predict`, `_reps_method_chosen`,
  `_reps_reset`, `reps_card.show(result.reps)` in `_show_frame`, greyed with the Predict card.
- Rules: code-reuse (Movement models bullet), constants (`live_predict` keeps the method);
  settings.py docstring.

## Replay (added 2026-12-07, decisions made with the user)
- The same `RepsCard` on Replay, after the Predict card, **without Reset** (`on_reset` optional).
- Shows the **whole-take totals**, not a count up to the shown frame.
- Counted **with Predict**: `lib.learning.predict.predict` now returns `(levels, reps data)`, the
  data being nodes, peaks (or why not), held paths, state, t, valid; `reps.count` runs a counter
  over every frame. Another method counts again at once in the window process (no new Predict).
  Clear, another take, Reanalyze empty it.
- **One method for both tabs**: the `live_predict` `"reps_method"`; either card sets the other
  (`RepsCard.set_method`, `ReplayTab.show_reps_method`, `PoseApp._replay_reps_method`).
- Checked offline: the predict job + `reps.count` on model_006 give the counts listed below.
  Not checked: the Replay window itself.

## Status
Coded 2026-12-07. Checked offline on model_006 (counts / annotated Concentric segments):
P001/pose_Squat_002 (36): Phases 30, Angle peaks 29 (+1 false Row), Autocorrelation 26;
P001/pose_Squat_001 (2): 2, 1, 0; P001/pose_Squat_018 (13): 13, 9, 6; P001/pose_Lunges_001 (4):
3, 0, 1. The live pipeline fed from pose_Squat_002 at 30 fps counted Phases 31 Squat (+1 Lunge)
and Angle peaks 30 Squat (+1 Row), both before the 2 s settling. Not checked: the window itself (Reps card,
method switch, Reset) and a webcam session, both for the user.

Recounted 2026-12-08 with the changes above (Squat_002 / Squat_018 / Squat_001 / Lunges_001):
Phases 30 / 13 / 2 / 3; Angle peaks 33 (+1 Row) / 11 / 1 / 0; Autocorrelation 28 / 7 / 0 / 2;
Signal peaks 34 / 11 / 0 / 3. Not checked in the app: the fourth method in the Reps card.

## Open
- Both period methods count the first reps of a set only once a period is found (~1.5 periods), late.
- Angle peaks counts 0 on Lunges_001: the learned knee per side is not the one that bends (dataset or side labels?).
- The counts follow model_006's errors (Row/Lunge flicker); a better model helps all four.
- A learned repetition counter (full-length dataset + Train tab) if the untrained one falls short.
