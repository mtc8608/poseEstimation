---
paths:
  - "**/*.py"
---

# Code reuse

Extend what exists. Add a new class or file only when the behaviour cannot be
expressed by parameterising something already here.

- **Fixed value**: `constants.py`, see [[constants]].
- **Pose logic**: `lib/models.py` (`PoseResult`, model wrappers),
  `lib/arm_metrics.py` (arm metrics), `lib/utils.py` (camera, drawing, smoothing,
  CSV). No main loop and no command-line handling in `lib/`.
- **Wiring**: `interface/user_interface.py` (Tkinter) calls `lib/`.
- **Individuals**: `lib/subjects.py` (fields, checks, files); their UI is
  `interface/subjects_tab.py`.
- **New model**: a wrapper in `lib/models.py` whose `process()` returns a
  `PoseResult` passed through `to_common` (the 18 points of `C.POINT_NAMES`),
  plus its joint list (`joint_names`), an entry in `C.POSE_MODELS` and one in `load_model`.
  Drawing, CSV, table and plots then work unchanged.
- **CSV**: `write_pose_row` (the 18 points, wide), `write_rows` (a model's own joints, long).
- **Drawing**: `draw_skeleton`, `put_label`, `side_colour`.
- **Smoothing**: `Ema`.
- **Arm metrics**: `ArmTracker`, `elbow_angle_deg`.
- **File playback timing**: `FileClock` (in `interface/user_interface.py`).
- **UI threading**: one thread. The loop is `_tick` rescheduled with
  `root.after`; no threads, no locks.
- **UI button state**: set only in `_sync_buttons`.
- **UI plots**: matplotlib `Figure` with `FigureCanvasTkAgg`, not pyplot. Keep
  redraws paced by `C.PLOT_REDRAW_EVERY`.
