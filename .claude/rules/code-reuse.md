---
paths:
  - "**/*.py"
---

# Code reuse

Extend what exists. Add a new class or file only when the behaviour cannot be
expressed by parameterising something already here.

- **Fixed value**: `constants.py`, see `.claude/rules/constants.md`.
- **Pose logic**: `lib/models.py` (`PoseResult`, model wrappers),
  `lib/signals.py` (what can be plotted), `lib/utils.py` (camera, drawing, smoothing,
  CSV). No main loop and no command-line handling in `lib/`.
- **Wiring**: `interface/user_interface.py` (Tkinter) calls `lib/`.
- **Individuals**: `lib/subjects.py` (fields, checks, files); their UI is
  `interface/subjects_tab.py`.
- **Signal picker** of the Live and Replay tabs: `interface/signal_picker.py`; the plots
  are `SignalPlot` in `interface/playback.py`.
- **New model**: a wrapper in `lib/models.py` whose `process()` returns a
  `PoseResult` passed through `to_common` (the 18 points of `C.POINT_NAMES`),
  plus its joint list (`joint_names`), an entry in `C.POSE_MODELS` and one in `load_model`.
  Drawing, CSV and plots then work unchanged.
- **CSV**: see `.claude/rules/recording-csv.md`.
- **Drawing**: `draw_skeleton`, `put_label`, `side_colour`.
- **Smoothing**: `Ema`.
- **Signals**: an entry in `SIGNALS` (a new angle: `C.SIGNAL_ANGLES`), values from `curve`.
- **Playback**: `lib/replay.py` (poses of a video, `FileClock`, `FrameReader`); the tab is
  `interface/replay_tab.py`, its 3D body `interface/body_view.py`. Get frames by number from `FrameReader`: OpenCV's seeking is
  not exact on phone videos.
- **UI threading**: one thread. The loop is `_tick` rescheduled with
  `root.after`; no threads, no locks.
- **UI button state**: set only in `_sync_buttons` (Replay and Individuals tab: `_sync`); the
  picker's boxes through its `set_available`, called there.
- **UI plots**: matplotlib `Figure` with `FigureCanvasTkAgg`, not pyplot. Keep
  redraws paced by `C.PLOT_REDRAW_EVERY`; on Replay only the cursor is redrawn.
