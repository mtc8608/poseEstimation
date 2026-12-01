---
name: cut-tab-plan
description: "Approved plan (2026-11-30): code-reuse sweep of the whole app, then a Cut tab that breaks long videos into takes; coded, user check pending"
metadata:
  type: project
---

Status (2026-11-30): sweep committed (7d54c1d); Cut tab and notes coded and tested without a webcam. Pending: the user's check, including scrubbing the two real WhatsApp videos, which were never opened here. Related: [[import-convert-plan]], [[replay-inertia-plan]], [[threaded-pipeline-plan]].

# Cut tab, built on a code-reuse sweep of the app

## Goal
Long phone videos hold many poses. The Cut tab breaks them into ordinary takes of an existing or new individual. The user wants as little duplicate code as possible: where two places do similar work, one independent version is called from both, the more complex one with fewer inputs.

## Decided by the user
- Clips are ordinary takes: both CSVs, info file, Pose or Calibration, with a note. The source is never changed.
- Save per chunk and Save all, one code path. Saved rows stay listed; on failure or cancel saved ones stay saved, the rest stay queued.
- Frame-exact, re-encoded to H.264 (crf 18), no sound. Stream copy was rejected: it starts at keyframes.
- Note in `<take>_info.json`, shown and editable on Individuals, also for older takes.
- Name: kind + the video's time + the chunk's start, next free second if taken.
- Pose chunks use the model of the top bar, calibrations `C.CALIB_MODEL`.
- Unsaved chunks: asked before another video or closing; kept over tab switches; not on disk.
- Whole-app sweep; `VideoTab` base class; one `Timeline` on Replay and Cut.
- Agents were planned for the waves, but launching them was blocked; done in one session.

## As built
- `lib/common/values.py`, `lib/common/take_csv.py` (`TakeWriter`, `raw_rows`, `cell`), `worker.scaled`, `drawing.draw_poses`; `video.open_capture`, `frame_step`; `interface/components/widgets.py`; `interface/tabs/video_tab.py`; `interface/tabs/cut_tab.py`.
- `open_take` without a model key gives the video only. `video.frames` and `convert` take `first` and `last`; while skipping, `frames` yields a frame of None now and then, so a cancel stays quick.
- Cut refuses a video in an individual's folder: webcam takes have true times only in their CSV.
- Note is off for a take without a pose CSV: an info file alone would block its in-place import.
- A Cancel button on Cut clears the marked range or ends the changing of a chunk (not in the plan).

## Deviations and findings
- `run_steps` was not needed: `ProgressWindow` keeps its `result`.
- Not condensed: the repair of frame times in `video.frames` and `FrameReader.times` (streaming against an array), and the hand-scaled progress of export and import.
- The sweep grew the code (6452 to 6669 lines without blanks and comments); part of that is groundwork for Cut.
- `subjects.info` now also refuses un-encodable escapes, as `subject.json` did.

## Not included
Stored marks, filmstrip, keyboard shortcuts, sound, cutting existing takes.
