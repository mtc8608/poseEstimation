---
name: plots-window-plan
description: "Approved plan (2026-12-01): one plots window for Live and Replay instead of the strips, a description of the clicked file, Playback and View cards"
metadata:
  type: project
---

Superseded in part (2026-12-01): what is plotted, and where the picker and the numbers table are, is in [[custom-plots-plan]].

Status (2026-12-01): all coded and tested under Xvfb with a simulated camera; the user's check is pending (webcam, focus between the windows under GNOME on Wayland). Not committed. Measured on a 113 s take with 4 signals: playback 30.0 fps, worst gap about 41 ms, with the window closed, at 1200 x 800 and at 1920 x 1080. Related: [[replay-inertia-plan]], [[threaded-pipeline-plan]], [[live-signals-plan]].

# Plots window, file description, Replay cards

**Goal:** more and bigger plots, in a window of their own, with the main window still usable; a short description of a file clicked in Replay's tree.

## Decided by the user
- The strips go on Live and Replay. One window for both, an ordinary one: no grab, not kept in front. It follows the current tab and is empty on Individuals and Cut.
- It only reads: open take, ticks, colours, Reanalyze and cursor go in, nothing comes back.
- Two-column grid, one plot per quantity. The freed space stays empty.
- Starts at 1200 x 800 px, which is `PLOT_FIGSIZE_IN` at `PLOT_DPI` (Settings keeps the fields); reopened in the same run it has its last size.
- Drawn in a process for both tabs (proposed: in-process for Replay, less code), the cursor by Tk over the picture.
- The process runs only while the window is open. Live collects nothing while it is closed and starts empty; a finished take is frozen only if it is open.
- Numbers table stays on Replay.
- Description: below the tree, take facts and note; blank for a folder; double click still opens.
- Replay: a Playback card (buttons and time / progress bar / Loop and Speed) and a View card (Show skeleton, Show corrected, Plots). Live: the same View card next to Capture.

## Review focus
- Replay's take must not be wiped by a Live `clear` (a change of individual or settings on another tab).
- A large take must not block Tk while the process still starts: it is sent after the first answer.
- The process dies, or the window closes while a drawing is under way: text or nothing, no exception.
- Closing the window with a frozen take releases the freeze.
- Videos without CSV or info, outside `recordings/`, or unreadable still get a description.

## Tasks
Tests are scratch scripts on copies under Xvfb; recordings are only read; no commits.
1. `lib/recordings/replay.py`: `describe(path: Path) -> str`, a line per fact. Duration and frames: last row of the take's CSV, else the video's header; nothing is decoded. `interface/components/file_tree.py`: the panel (`REPLAY_FACTS_ROWS`), on `<<TreeviewSelect>>`.
2. `interface/processes/plot_process.py`: `SignalFigure.show_take(history, unit)`, grid in `set_selection`, margins in inches; `serve` answers ((w, h), boxes of the axes in pixels, time limits), then the bytes. Boxes only for a whole take.
3. `interface/components/playback.py`: `PlotWindow(parent, on_opened, on_closed)` replaces `SignalPlot` and `LivePlot`: `open`, `close`, `is_open`, `clear`, `add`, `show_take(history, unit, name)`, `show_text`, `set_cursor`, `set_selection`, `settings_changed`, `redraw`, `has_corrected`.
4. `interface/components/widgets.py`: `ViewCard(parent, on_plots, command=None)`. `interface/tabs/video_tab.py`: hook `_controls_parent`. `replay_tab.py` and `user_interface.py` use them; `PoseApp._feed_plots` fills the window when it opens and on a change of tab.
5. Docstrings, `code-reuse.md`, this status. Report playback fps with the window closed, at 1200 x 800 and at full screen.
