---
name: custom-plots-plan
description: "Approved plan (2026-12-01), coded, user check pending: custom plots in named layouts (grid, time or x against y, edited in pop-ups, plots.json; built-in Squat and Arms), Signals window for picker and table, body angle on the video"
metadata:
  type: project
---

Status (2026-12-01): all coded and tested under Xvfb with a simulated camera; the user's check is pending. Not committed. Measured with the Squat layout: playback of a 113 s take 30.1 fps (worst gap 38 ms) with the window closed, at the start size and at 1920 x 1080; Live 30.0 fps, none dropped, window closed or open. A drawing takes 0.3 to 0.5 s in its own process, so Live's plots lag by that.

As built, where it differs from the text below: `yaw_text` and `yaw_lines` are in `lib/modeling/kinematics.py` (`lib/common/drawing.py` cannot import it); `SignalsWindow` also takes `on_opened`; the buttons of the cells are hidden beside a text (no video, other tabs), the toolbar is not; a file's grid over `C.LAYOUT_CELLS_MAX` is left out; `has_original` and its curves are handled by `layouts.versions`; trails also mark the joint of a ticked angle, as before. Yaw found: Rotating_001 median 4.8 original, 30.4 corrected.

 Builds on [[plots-window-plan]], whose work is not committed yet. Related: [[live-signals-plan]], [[correction-panel-plan]], [[always-use-main]].

Added on the user's request (2026-12-09): a built-in "Arms" layout for the curl and the pull-down (`layouts.arms()`, 3 x 3: elbow angles, shoulder angles, hand height `wrist.y`; shoulder against elbow, left against right elbow, elbow drift `elbow.z`/`elbow.x`; trunk swing `q_trunk_swing_x/y_deg` corrected only, shoulder shrug `shoulder.y`, tempo `wrist.speed`). Chosen from curl/pull-down studies: a strict curl keeps the shoulder angle and trunk still, a pull-down moves the shoulder with the elbow. `layouts.BUILT_IN` lists the built-in layouts; `plots.json` keeps `seeded`, the built-in names it has had, and `load` adds one it never had once (`Layouts.new_built_in`, saved at start by `_load_layouts`); a deleted or renamed one stays gone, a user layout of that name is kept, a file without `seeded` had only Squat. Tested on synthetic poses, not yet on a real Curl or PullDown take.

Added on the user's request (2026-12-01): a Style button with a pop-up (`interface/components/style_window.py`, `lib/ui/plot_style.py`; every change counts at once, saved in `plots.json` for all layouts), text doubled (titles 22, labels 20, numbers and legend 18 px), margins that grow with the text, and a Legend button next to Edit. Legends start hidden; a `plots.json` without a style has all of its legends hidden when loaded. Titles and labels too long for their place get smaller. The original's lighter shade is towards the background's colour.

> **For agentic workers:** use superpowers:executing-plans or superpowers:subagent-driven-development, task by task. Steps use `- [ ]`.

**Goal:** the user arranges plots in a grid, each over time or x against y, and edits them in pop-ups; the picker and the numbers table move to a window; the video shows how far the body is turned from the camera.

**Architecture:** `lib/ui/layouts.py` holds and checks layouts. `PlotWindow` gets a toolbar and buttons per cell, changes the layout and sends it to `SignalFigure` in its process, which draws it and answers where the cursors go. The Signals window belongs to Replay.

**Stack:** Tkinter, matplotlib Agg, NumPy. Nothing new to install.

# Design

## Why
The table seemed stuck: it has 5 rows, 2 of them headers, no scrolling, and prints both versions whatever is ticked (checked on the real widget). Plots were fixed: one per quantity, over time only. Ported from manuBeat (`PlotSandbox.tsx`: JSON grid, click to edit) and CardioPulmonaryModel (`buildPlot`, `oneAgainstAnotherMulti`: free x-y pairs).

## Approaches
- Edit inside the plots window (chosen): the result is in view. A separate tab splits editing from seeing.
- Free (x, y) pairs per curve (chosen); one shared x per plot was dropped.
- Cursor dots by Tk over the picture (chosen), as the cursor line today: no redraw while playing.

## Decided by the user
- Several named layouts, shared by Live and Replay, in `plots.json` (git-ignored), loaded at start, the last used one shown.
- Rows and columns have + and -, added empty, no upper limit; removing the last one asks if plots are lost. Rows always fit the window (no scrolling).
- Add and Edit open a pop-up. All curves of a plot are against time, or all against signals. Left and right y axis.
- First start: layout "Squat", 3 x 3 (table in task 1).
- Replay: a "Signals" button under Plots in the View card opens one window with the picker above the numbers table. Ticks drive only the trails and the table. Live has no picker. Table: whole take, scrolls and grows, only ticked versions ("-" otherwise), angles named ("left knee angle").
- Ticks are cleared once at the first start, then saved as before.
- Trails stay as they are.
- Body angle (yaw) at the top right of the video on Live and Replay, always: original and corrected, with left or right. Not in exports. No trunk lean, shank or valgus signals now.

## Calls made by the assistant, approved with the design
- Every change saves at once. An unreadable `plots.json` is reported and never overwritten; a bad plot is skipped, reported and written back unchanged.
- Plots may span cells; overlaps are refused. The last layout cannot be deleted.
- Dot on Replay only; Live's x-y curves show the last `C.PLOT_WINDOW_S` seconds.
- Correction takes the picker's place on Replay; that space on Live stays empty.
- "-" for a 2D model or unsure hips or shoulders.

# Global constraints
- `.claude/rules/` hold; fixed values in `constants.py`; only Tk's thread touches widgets; `plot_process.py` imports neither Tk nor pose models.
- Work on `main`, no commits unless asked, no test folder: tests are scratch scripts, run with `.venv/bin/python -B`, on copies of takes in a temporary recordings folder, with `settings.SETTINGS_FILE` and `C.PLOTS_FILE` pointed at temporary files. `recordings/`, `settings.json` and the real `plots.json` are never written by tests.
- UI tests run under Xvfb if there is one, else on the desktop display.
- Each task: write the test, see it fail, code, see it pass.

# Review focus
1. A 2D model or a take without a body model: x-y plots with blank curves draw, no dot, no exception (tasks 2, 3).
2. `plots.json` broken, or from another version with unknown signals: the app starts, says so, and the file's content survives the next save (task 1).
3. Another take, a layout change or a resize while a drawing is under way: no cursor is placed with the old picture's paths on the new one (task 3).
4. Removing a row that a spanning plot reaches into: asked about, as that plot is lost (tasks 1, 4).
5. The plots process dies, or the window closes, while the pop-up is open: OK still saves the layout (task 4).

# Known beforehand
- [[pose-correction-problems]]: with today's fit the corrected torso is turned wrongly (Rotating_001: 35 degrees against MediaPipe's 3 when facing the camera). The body angle will show this; it is not a fault of task 6, and the two lines need not agree.
- Work on that list may change `lib/modeling/kinematics.py` and `PoseSolver` at the same time: re-read the files before task 6.

# Tasks

## Task 1: Layouts
Files: create `lib/ui/layouts.py`; `constants.py`, `.gitignore` (`/plots.json`), `lib/ui/signals.py`.

Produces (all frozen dataclasses, picklable):
- `Curve(x: str, y: str, version: str, axis: str, colour: str)`; `x` is `layouts.TIME = "t"` or a signal id; version `original|corrected|both`; axis `left|right`. `versions(curve) -> tuple[str, ...]`: without `"original"` if x or y has none.
- `Plot(row, column, width, height, title, legend, curves: tuple)`; rows and columns from 1. `over_time -> bool`.
- `Layout(rows, columns, plots: tuple, skipped: tuple = ())`: `at(row, column) -> Plot | None`, `free_cells()`, `put(plot, old=None) -> Layout` (ValueError: outside the grid, overlap, mixed time and signals, no curves), `without(plot)`, `resized(rows, columns)` drops plots that no longer fit whole, `lost(rows, columns) -> tuple`. At least 1 x 1.
- `Layouts(current: str, layouts: dict, skipped: dict)`; names: not blank, unique (ValueError).
- `load(path) -> (Layouts, list[str])` (problems; missing file: Squat and no problem), `save(path, layouts)`, `squat() -> Layout`. `read_json` and `write_json` of `lib/common/values.py`.
- `C.PLOTS_FILE`. `lib/ui/signals.py`: angle labels end in " angle"; `axis_label(ids, unit) -> str`: the quantity's text of today's `_set_titles` if all share it, else the units joined by ", ".

File form:
```json
{"current": "Squat", "layouts": {"Squat": {"rows": 3, "columns": 3, "plots": [
  {"row": 1, "column": 1, "width": 1, "height": 1, "title": "Hip against knee", "legend": true,
   "curves": [{"x": "left_knee.angle", "y": "left_hip.angle", "version": "both",
               "axis": "left", "colour": "#1f77b4"}]}]}}}
```
Squat (both versions, left axis; L = `C.PLOT_PALETTE[0]`, R = `[1]`; left and right unless given):

| | 1 | 2 | 3 |
|---|---|---|---|
| 1 | Knee angles: `knee.angle` over t | Hip angles: `hip.angle` over t | Ankle angles: `ankle.angle` over t |
| 2 | Depth: `knee.y` over t | Hip against knee: x `knee.angle`, y `hip.angle` | Ankle against knee: x `knee.angle`, y `ankle.angle` |
| 3 | Left against right knee: x `right_knee.angle`, y `left_knee.angle`, one curve, L | Knees and ankles sideways: `knee.x`, `ankle.x` over t, ankles in `[2]`, `[3]` | Tempo: `ankle.speed` over t |

Depth has y downwards: 0 is the knee level with the mid-hip. Sources and limits of the choice are in the design talk: MediaPipe's squat knee angle agrees only moderately (ICC 0.77), valgus is not validated; no "good" lines are drawn.

- [ ] Test: round trip equal; `squat()` has 9 plots and 19 curves, 38 drawn versions; every id exists; labels of `SIGNALS` unique; `put` refuses overlap, outside, mixed, empty; `lost` finds a spanning plot; version "both" of `q_left_knee_flexion_deg` gives only corrected.
- [ ] Test: broken JSON gives Squat, one problem, and `save` raises ValueError without touching the file; an unknown signal or bad colour skips that plot with a problem, and `save` writes its raw entry back; a malformed layout likewise.
- [ ] Code; tests pass.

## Task 2: Drawing a layout
Files: `interface/processes/plot_process.py`, `constants.py`.
- `SignalFigure.set_layout(layout: Layout)` replaces `set_selection`; `clear`, `show_take`, `add`, `resize`, `update` keep their signatures. `has_corrected` goes.
- `marks() -> list`, replaces `boxes()`, empty without a whole take, called after the drawing: `("line", (left, top, right, bottom))` per time plot; `("dot", path, colour)` per drawn x-y curve, `path` (frames, 2) float32 in pixels, NaN where there is none.
- `serve` answers `((w, h), marks, times)` then the bytes; `times` the take's (frames,) or None.
- Cells are equal parts of the figure; a plot covers its span less `C.PLOT_MARGINS_IN`, now `(0.6, 0.55, 0.45, 0.35)`. The right axis is a `twinx`. Axis labels from `signals.axis_label`, title from the plot; a missing title is blank. Empty cells are blank.
- `update` computes each (signal, version) once per drawing. Rolling x-y curves use the same shown frames. Limits: time plots as now, x-y autoscaled on both axes.
- `PLOT_COLUMNS` goes; `SIGNAL_QUANTITIES` too if nothing uses it.
- [ ] Test on a stored take: 38 lines in Squat; a time curve equals `signals.curve`; an x-y line's x and y equal both curves; `marks` has 6 lines and 10 dots; a dot's path, put back through `transData.inverted()`, equals the curve within 1e-2 of its range; a px take and a take without corrected poses draw.
- [ ] Code; tests pass. Report drawing ms of Squat for the longest squat take and for a Live window of 10 s.

## Task 3: Cursors and layout in the window
Files: `interface/components/playback.py`, `interface/user_interface.py`.
- `PlotWindow(parent, on_opened, on_closed, layouts, on_layouts)`: `on_layouts(layouts) -> str` saves and returns a problem or "". `set_selection` becomes the window's own `_set_layout`; a new process gets the layout first. `has_corrected` goes.
- `set_cursor(t)`: line as now; dot (`C.PLOT_DOT_PX = 5`, the curve's colour, outline `C.PLOT_CURSOR_COLOUR`) at the last frame with time <= t, hidden where the path is NaN. Paths and `times` are those of the picture shown, replaced together.
- A failed save shows its text in the window's toolbar.
- [ ] Test: the dot's place for three times equals the path; NaN hides it; a new take and a resize sent while busy never mix paths; no body model draws.
- [ ] Code; tests pass.

## Task 4: Editing
Files: create `interface/components/plot_editor.py`; `interface/components/playback.py`, `constants.py`.
- `PlotEditor(parent, layout, plot, row, column)`, a `Modal`; `.result` is the new `Plot` or None. `plot` None: a new one at row, column, with one time curve. Title, width, height, legend; per curve: x, y (Comboboxes of `Time` and the labels of `SIGNALS`; typing filters by part of the text), version, axis, colour (colorchooser), remove; `+ Curve` takes the next free palette colour. OK checks through `Layout.put`; what is wrong shows in `error_label` and the window stays.
- Toolbar: layout Combobox; New, Rename, Copy, Delete (names asked with `simpledialog`, Delete asks first, greyed for the last one); `Rows - +`, `Columns - +` (- greyed at 1). New is an empty 2 x 2.
- Over the picture, by `canvas.create_window`: `+ Add plot` in every free cell; `Edit` and `x` at the top right of every plot. `x` asks first. Buttons are placed from the cells, without waiting for the process, and hidden while a text is shown.
- Every change: new `Layouts`, `on_layouts`, `set_layout`, redraw. Edits are possible without a take and during one.
- [ ] Test, driven through the widgets: add, edit, move by span, overlap refused, remove, + and - with and without the question, New, Copy, Rename, Delete; `plots.json` equals the state after each; blank or double names refused; the process killed while the editor is open, then OK: saved, no exception.
- [ ] Code; tests pass.

## Task 5: Signals window, Live and Replay
Files: create `interface/components/signals_window.py`; `signal_picker.py`, `replay_tab.py`, `user_interface.py`, `widgets.py`, `settings.py` (docstring), `constants.py`.
- `SignalsWindow(parent, selection, on_change)`: `open()`, `close()`, `is_open`, `selection`, `set_available(corrected: bool)`, `show_numbers(rows)`, where `rows` is a list of (label, {version: summary or None}). Ordinary window like `PlotWindow`; picker above, `tk.Text` with a scrollbar that takes the rest. Replay makes the table's text there; nothing is summarised while it is closed.
- `signal_picker.clean(selection) -> dict`, from the constructor; `SignalPicker.set_selection` goes.
- `ViewCard(parent, on_plots, command=None, on_signals=None)`: the Signals button only with `on_signals`, so Replay only.
- Replay: the picker tab and `numbers` go; Correction sits beside the 3D view without a notebook; `set_selection` marks the trails and the table. Live: picker, its `set_available` and `_signals_changed`'s plot part go.
- `PoseApp`: loads the layouts; problems go to the status lines. If `C.PLOTS_FILE` is missing it is saved, and then, only if that worked, `settings.save_plot_signals({})`.
- `REPLAY_NUMBERS_ROWS` goes or becomes the table's least height.
- [ ] Test: 7 ticks all reachable; an unticked version shows "-"; ticks set the trails with the window open and after closing; the window follows a new take and Reanalyze; first start clears the ticks once, a second start does not; `plots.json` not writable: ticks kept, text shown; Settings' save keeps the ticks.
- [ ] Code; tests pass.

## Task 6: Body angle
Files: `lib/modeling/kinematics.py`, `lib/common/drawing.py`, `replay_tab.py`, `user_interface.py`.
- `body_yaw(res: PoseResult | None) -> float | None`: degrees, positive to the person's left, 0 facing the camera, ±180 facing away. Sum of the unit vectors (dx, dz) of left minus right hip and left minus right shoulder, `atan2(dz, dx)`. None without metres, with one of the four below `C.SIGNAL_SCORE_THRESHOLD`, or a vector without length. It is against the camera's axis, not the line of sight, so a person at the image's edge differs by that angle.
- `yaw_text(name, yaw) -> str`: `original 34° left`; 0 and 180 without a side; `original -`. OpenCV's font has no °, so the text says `34 deg left`.
- `put_label(..., right=False)`: lines end at the image's right edge less `origin[0]`.
- Replay `_draw_text`, Live `_compose` after the flip. The corrected line only with a corrected pose.
- [ ] Test: a synthetic pose turned by 0, 30, -90 and 180 degrees gives these within 1e-6; mirrored display does not change the text; px and low scores give "-"; on P001 front-view squats report the median and spread of both versions; text inside the image at 640 and 320 px width.
- [ ] Code; tests pass.

## Task 7: Measure, rules, memory; stop for the user
- [ ] Playback fps (30 fps take, Squat layout, window closed / 1200 x 800 / 1920 x 1080) and Live fps and dropped frames with a simulated camera; compare with the 30.0 fps of [[plots-window-plan]]. Worse than 29 fps on playback: report before tuning.
- [ ] Module docstrings (`user_interface.py`, `replay_tab.py`, `playback.py`, `plot_process.py`, `signal_picker.py`, `body_view.py`); `code-reuse.md` (picker, plots, layouts, editor, table), `constants.md` (`plots.json` overrides nothing), `coordinates.md` (yaw). Status here, and one line each in [[plots-window-plan]], [[live-signals-plan]] and [[correction-panel-plan]] that this replaces their picker and plot parts.
- [ ] Pointer searches: nothing left of `PLOT_COLUMNS`, `has_corrected` in the window, the old `set_selection` of the plots.
- [ ] The user's check: editing plots, Replay cursors, Live, focus between the windows.
