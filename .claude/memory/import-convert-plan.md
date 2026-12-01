---
name: import-convert-plan
description: "Approved plan (2026-11-29): Import and Convert buttons, per-take field of view, PyAV; coded, user check pending"
metadata:
  type: project
---

Status (2026-11-29): step 0 done (P003's CSVs written and checked). Steps 1 to 4 coded and tested with temporary folders, and the windows driven by script without the webcam. Pending: the user's check of the real windows and of an export sent through WhatsApp. PyAV 19.0.2 installed with `uv pip install -p .venv/bin/python av` (the venv has no pip).

Changes after approval, by the user: Convert became Export, a window with a format choice; a video already in that format is copied unchanged; optional second video with the skeleton from the take's CSV (unmirrored, no label). `lib.recordings.subjects` has `info_text` instead of `save_info`, as `import_take` writes the file under a temporary name.

Open: exports keep the file's own times, so webcam takes (nominal 30 fps, often about 20 real) play too fast when exported. Related: [[calibration-plan]], [[skeleton-and-recordings]].

# Import and Convert buttons

## Context
Videos from phones (WhatsApp) should become takes without moving files by hand.
Fit needs `calib_*_raw.csv`, so importing means running MediaPipe, not only copying.
Webcam takes are MPEG-4 Part 2 (`mp4v`), which WhatsApp does not accept; a Convert
button makes copies in the other format. P003 exists and has
`calib_20261129_154615.mp4` (H.264, 464x832, 342 frames, 11.4 s) without CSVs.

Work on `main`; no commits. Another session edited `lib/recordings/subjects.py` and
`interface/tabs/subjects_tab.py` today: re-read before each edit; stop and ask if they
are still changing.

## Decided by the user
- P003's CSVs are generated now; Import must do the same later.
- Import button, kind Pose or Calibration. Whole video, one CSV row per frame.
- `.mp4` is copied byte for byte; `.mov`, `.avi`, `.mkv` become H.264 `.mp4`.
- Name `<kind>_YYYYMMDD_HHMMSS`: time from the file name, else modification date,
  editable in the prompt.
- Field of view (FOV): presets plus editable number, stored in a sidecar file.
- Convert button, both directions, originals untouched. Flat `exports/` folder, the
  person's ID at the start of the name. Encoder: PyAV.

## Proposed here (approved with this plan)
- Webcam recording stays `mp4v`.
- Export name: `P003_calib_20261129_154615_mp4v.mp4` or `..._h264.mp4`. An existing
  export is refused, never overwritten. Audio is dropped.
- Pose imports use the model selected in the top bar, as Capture does; calibration
  uses `C.CALIB_MODEL`. A new model instance per import keeps tracking state out.
- A video already in the person's folder with a valid name and no CSVs is processed
  in place: no copy, kind taken from its prefix.
- An existing target name is refused. Cancel or failure removes only files made by
  this import. Files are written under temporary names and renamed at the end.
- FOV presets (assumptions): phone portrait 41, phone landscape 67, webcam 60.
  Portrait video preselects 41; landscape preselects 67.

## Step 0: P003's CSVs, first thing after approval
Throwaway script in the scratchpad, outside the repo: reads the video, runs a fresh
`load_model("mediapipe")`, writes both CSVs with `write_pose_row`, `write_rows` and
the headers in `constants.py`. Open mode `x`, so nothing is overwritten. This is a
one-off exception to the "only user_interface.py writes rows" rule, at the user's
request. `t_s` is `CAP_PROP_POS_MSEC` after each read, minus the first.
Check: 342 pose rows, 342 x 33 raw rows, `kinematics.read_take` accepts the file,
`FileClock` ends near 11.37 s. `subject.json` and the video unchanged.

## Step 1: PyAV
Ask before `pip install av` into `.venv`. First check: it imports next to OpenCV,
MediaPipe, LiteRT and MuJoCo, and has `libx264` and `mpeg4`. If not, stop and ask.

## Step 2: lib (no UI)
- `lib/recordings/video.py` (new): `codec(path)`; `convert(src, dst, codec)`, a generator
  yielding progress. One output frame per decoded frame, `yuv420p`, source
  timestamps kept, rotation applied, odd sizes padded to even. Counts frames in
  and out; a mismatch is an error.
- `lib/recordings/subjects.py`: `info`, `save_info` for `<stem>_info.json`
  (`camera_hfov_deg`, `source_file`); `take_files` includes it so Delete removes it.
- `lib/modeling/kinematics.py`: `Take` gets `hfov_deg` (None: use `C.CAMERA_HFOV_DEG`), so
  takes from different cameras fit together. `_Fit` uses it per take. The model block
  records the angle per take as `take_hfov_deg`; `camera_hfov_deg` stays, as the
  global fallback. FitWindow shows the angle of each take.
- `constants.py`: `EXPORTS_DIR`, `FOV_PRESETS`, `INFO_SUFFIX`, codec names, import
  types. `settings.py`: `EXPORTS_DIR` folder field. `.gitignore`: `/exports/`.

## Step 3: UI
- `interface/tabs/subjects_tab.py`: Import and Convert beside Play and Delete, states in
  `_sync` (Import: active, readable person in view mode; Convert: takes selected).
  `ImportPrompt` (kind, time, FOV) and `ProgressWindow`, following `FitWindow`:
  modal, generator stepped with `after`, cancellable. Convert picks the direction
  from each file's codec; other codecs go to H.264.
- `interface/user_interface.py`: `import_take`, a generator passed to the tab as a
  callback like `on_play`. It owns the CSV writing, so the rule holds.
- `.claude/rules/recording-csv.md`: imports, sidecar, take length (webcam only),
  `exports/`. Module docstrings updated.

## Step 4: P003's info file
Write `calib_20261129_154615_info.json` with 41 degrees via `save_info`, since step 0
runs before that exists.

## Not included
- Conversion of existing recordings in place; webcam recording in H.264.
- The fit sometimes ends at 9-12 px instead of 2 (seen on P003 at 50-67 degrees,
  depending on frames picked): looks like local minima. Separate task.
- Measuring cameras. Reprojection error does not show the FOV (2 px at 36 and at 60).

## Verification
- Temporary recordings and exports folders, never the real ones.
- Import: P003's video copied in as an outside file gives the same CSVs as step 0
  (MediaPipe determinism to be checked; else compare within tolerance). In-place
  import, name clash, cancel halfway, unreadable file, `.mov`, rotated video.
- Convert: mp4v to h264 and back, equal frame counts and sizes, clash refused,
  hash of the original unchanged. The user sends one export through WhatsApp.
- Fit: existing P001 takes give the same result as before (no sidecar); P003 uses 41;
  a two-camera fit runs. Old takes still play; Delete removes the sidecar.
- Launch the app for a real Import and Convert; the user checks the windows.

