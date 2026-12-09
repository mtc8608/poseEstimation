---
paths:
  - "**/*.py"
---

# Code reuse

Extend what exists. Add a new class or file only when the behaviour cannot be
expressed by parameterising something already here.

- **Fixed value**: `constants.py`, see `.claude/rules/constants.md`.
- **Pose logic**: `lib/modeling/models.py` (`PoseResult`, model wrappers),
  `lib/ui/signals.py` (what can be plotted). Shared by modeling and UI, in `lib/common/`:
  `camera.py`, `drawing.py`, `smoothing.py`, `take_csv.py`. No main loop and no command-line
  handling in `lib/`.
- **Wiring**: `interface/user_interface.py` (Tkinter) calls `lib/`.
- **Individuals**: `lib/recordings/subjects.py` (fields, checks, files); their UI is
  `interface/tabs/subjects_tab.py`.
- **Windows, lists and forms**: `interface/components/widgets.py` (`Popup`, `raise_open`, `ProgressWindow`,
  `ScrollArea`, `RowList`, `ViewCard`, `TakeForm`, `radio_row`, `show_image`, `fit_image` (a frame scaled to its room, Live and
  `VideoTab`), `video_types`, `check_form`, `mark`). The Predict and Overlay cards of Replay and Live: `interface/components/predict_card.py`
  and `interface/components/overlay_card.py` (with `predicted_lines`).
- **Pop-ups never block the main window**: a window of the app is a `Popup` (no grab, no `wait_window`) that hands
  its result to `on_closed(result)`; a `ProgressWindow` steps its job between the main window's events and calls
  `on_end(result)`. One of a kind is open at a time: its opener keeps it, and its button brings it to the front
  (`raise_open`). Native dialogs (confirmations, file pickers, colour chooser, name prompts) stay modal.
- **Tree of folders and videos** (Replay, Population, Dataset): `interface/components/file_tree.py`, placed
  beside a tab by `with_tree`; options: no open, no "Other file...", several rows (`selected()`). It only reads, the rest is the tab's.
- **Number checks and JSON files**: `lib/common/values.py`; it must not import `constants`.
- **Signal picker and table of numbers** of Replay: `interface/components/signals_window.py` with
  `interface/components/signal_picker.py`. Its ticks are also those of the 3D trails, not of the plots.
- **Plots**: what is plotted is a `Layout` of `lib/ui/layouts.py` (checks, file); the one
  `PlotWindow` of `interface/components/playback.py` arranges it, `interface/components/plot_editor.py` is the pop-up
  of a plot, and the `SignalFigure` of `interface/processes/plot_process.py` draws it in its own
  process. It changes nothing in the tabs. How all plots look is the `Style` of
  `lib/ui/plot_style.py`, with a field per choice: the file and `interface/components/style_window.py` follow.
- **Facts about a video** without opening it: `lib.recordings.replay.describe`.
- **New model**: a wrapper in `lib/modeling/models.py` whose `process()` returns a
  `PoseResult` passed through `to_common` (the 18 points of `C.POINT_NAMES`),
  plus its joint list (`joint_names`), an entry in `C.POSE_MODELS` and one in `load_model`.
  Drawing, CSV and plots then work unchanged.
- **CSV**: see `.claude/rules/recording-csv.md`.
- **Drawing**: `draw_poses`, `draw_skeleton`, `put_label`, `side_colour`.
- **Smoothing**: `Ema`.
- **Correcting poses**: a parameter is a field of `kinematics.Correction`, its constant and a
  Settings field of the tab "Correction"; the panel and the Live tab follow.
- **Physical model** (masses, gravity, floor, forces): `lib/modeling/dynamics.py`, its own module (approved
  exception), on `kinematics.Body` from outside. The Kinematic model stays as it is (`tools/regression.py`
  must give the same numbers); the Physical one is `PhysicalSolver` and `correct_take_physical`, switched by
  `Correction.physical`, through `_Run`'s seams (`extra_cost`, `extra_system`) and `correct_take`'s `make_run`.
  Replay: `replay.correct_take` (floor, forces, overlay points); Live: `_Floor` in the pipeline's IK thread;
  generated data: `retarget`'s `keep` (`dynamics.keeper`). Signals of category "dynamics" read
  `PoseResult.dynamics`; the overlay "Floor and forces" is `drawing.draw_floor`.
- **Signals**: an entry in `SIGNALS` (a new angle: `C.SIGNAL_ANGLES`), values from `curve`.
- **Playback**: `lib/recordings/replay.py` (poses of a video, `FileClock`, `FrameReader`); a tab
  that plays a video extends `VideoTab` (`interface/tabs/video_tab.py`, with its `Timeline`):
  `interface/tabs/replay_tab.py`, `interface/tabs/population_tab.py`, `interface/tabs/cut_tab.py` and
  `interface/tabs/annotate_tab.py`; the last two mark a range with `VideoTab._marks`, and the timeline
  draws chunks in lanes. Its `tree` and
  `playback` options give the tree of videos and the Playback card (`interface/components/playback_card.py`, Loop and speed).
  A View card with its plots window, Signals window, 3D bodies (`interface/components/body_view.py`) and Save video is a
  `ViewArea` (`interface/components/view_area.py`): Replay has one, Population two. Never copy code between these tabs:
  make it a component. The parameters are `interface/components/correction_panel.py`. Get frames by number from `FrameReader`: OpenCV's seeking is
  not exact on phone videos.
- **Threads and processes**: only Tk's thread touches widgets; `_tick`, rescheduled with
  `root.after`, shows what the others did. The Live work is in the threads of
  `interface/processes/pipeline.py` (no other threads, locks only there); long jobs of the other tabs run
  in the process of `lib/common/worker.py` (`Worker.run`, the steps for a `ProgressWindow`), one job at a
  time: `run` refuses a second (`busy`, `title`), and the tabs' `_sync` follow it through `watch`, so their job
  buttons are off while it is busy. Training has a `Worker` of its own (the Train tab's), so the other tabs go on
  meanwhile; `Worker.finish` throws `Finish` into the job, which ends it early keeping what it has (training:
  the best epoch), or is cancelled if it does not catch it. A worker may
  start `Helpers`, which it must stop, for the parallel parts (the fit does).
  The search job (`lib.learning.search.search`) runs its trials in `Worker`s of its own, inside the Train tab's
  worker, and stops them on every exit path.
  These two, the helpers and `serve` in `interface/processes/plot_process.py`, `interface/processes/results_process.py` and
  `interface/processes/predict_process.py` (Live's movement model, started by the pipeline's predict thread) are the only loops outside the UI.
  Processes are spawned, through `lib.common.worker.spawn`; what they run must not import Tk.
  Frames in the pipeline are never written to.
- **Writing videos**: `lib.recordings.video.write`; `convert` (copies) and the saved videos of plots use it.
- **Saved video of a take's plots, camera video and 3D bodies**: `interface/processes/plot_video.py`, a job of the
  worker, started by `ViewArea.save_video`. The 3D bodies are drawn by `BodyScene` of
  `lib/ui/body_scene.py`, on Replay too; where a cursor is, by `cursor_at` of `interface/processes/plot_process.py`.
- **Generated subjects**: `kinematics.draw_subject` (lengths) and `kinematics.retarget` (a take's corrected
  poses, by their `PoseResult.q`, on another body); the movement's noise is `kinematics.Variation` and
  `vary_movement`, a kind of noise a field there and an entry in `C.GENERATED_VARIATIONS`. Its sex and noise
  boxes are the `GenerationCard` (`interface/components/generation_card.py`) of the Population and Dataset tabs.
- **Datasets** of generated subjects: `lib/recordings/dataset.py` (`build`, a job of the worker), its UI
  `interface/tabs/dataset_tab.py`, whose Datasets list under the tree holds those written (`train.datasets`); a click
  loads one's takes (`dataset.take_video`) and settings into the cards, Delete deletes it (`train.delete`); a take's corrected poses without its video: `lib.recordings.replay.read_movement`.
- **Movement models**: `lib/learning/` (`features`, `net_config`, `networks`, `metrics`, `train`, `search`, `predict`, `results`, `reps`, `net_diagram`), the only place that
  imports torch, and only inside the jobs of the worker or Live's predictor process (`predict.Predictor`); their UI is `interface/tabs/train_tab.py` (also where both are deleted, `train.delete`; its Search, the
  hyperparameter search of `search` (Optuna, imported inside the job only; the space `C.SEARCH_SPACE`), shown in
  `interface/components/search_window.py`), their predictions
  the Predict card and timeline lanes of `interface/tabs/replay_tab.py`, and live the predict thread of the pipeline with Live's
  Predict card (a held label every Nth frame, over the last frames the network sees; `predict.Hold`); the repetitions counted in that thread (`reps`, a counter per method of `C.REPS_METHODS`: Phases and Angle peaks on the held labels, the angle peaks learned in the predictor process from the model's dataset; Autocorrelation and Signal peaks, `reps.PERIODIC`, without labels on every frame with a corrected pose, their set's start and end a `reps.Periodic` from the card's boxes) and shown on Live's Reps card (one method) and Replay's table of every method (`RepsTable`, its boxes in a pop-up), both in `interface/components/reps_card.py`, sharing the boxes' widget (`PeriodicBoxes`); Replay counts both `PERIODIC` ones in one job of the worker, `reps.count_job`; never saved. Training and predicting share `features.py`; Replay and the
  results decode a frame's label path alike, by `metrics.decode`. scikit-learn is imported inside the functions of `metrics`. A trained
  model's results are its Results window (`interface/components/results_window.py`, one per model, `open_results`), whose pages
  `interface/processes/results_process.py` draws in a process of its own. A network's settings: a default in
  `C.MODEL_NET_DEFAULTS`, a field in `net_config.PAGES` (its tab on the Train tab and its check follow) and its use in
  `networks.py`, with its box and parameter count in `net_diagram.py` (the Train tab's Diagram window,
  `interface/components/net_diagram_window.py`); at the defaults the networks keep their weights' names, so older models load.
- **Regression script** of the pose correction: `tools/regression.py`, run from the command line; outside the app, it only
  reads recordings. A change of the correction, the model or the fit is compared with its baseline.
- **Import of videos, and of clips**: `lib/recordings/importing.py`.
- **Labelled segments of a video**: `lib/recordings/annotations.py` (file, checks, tree of labels and
  `C.LABELS_FILE`, lanes); the tree is made in `interface/components/labels_window.py`.
- **UI button state**: set only in `_sync_buttons` (Replay, Cut, Annotate and Individuals tab: `_sync`); the
  picker's boxes through `set_available` of its window, called there.
- **UI plots**: matplotlib `Figure`, not pyplot; drawn in a process. Keep redraws on Live
  paced by `C.PLOT_REDRAW_EVERY`; the cursors of Replay (lines, dots) are drawn by Tk over the picture.
