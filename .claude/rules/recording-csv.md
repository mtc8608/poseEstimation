---
paths:
  - "**/*.py"
---

# Recordings and CSV

- **Layout**: a take has two CSVs. Change a header and its writer together, and
  check `FileClock` and `read_raw` (`lib/recordings/replay.py`) and `read_take` (`lib/modeling/kinematics.py`),
  which read them.
  - `<stem>.csv`, wide: one row per frame, columns `C.POSE_CSV_HEADER`, written by
    `lib.common.take_csv.write_pose_row`. The 18 points of `C.POINT_NAMES`, then
    `C.STATE_COLUMNS`, which stay blank until the kinematic model exists.
  - `<stem>_raw.csv`, long: one row per joint of the model's own list per frame,
    columns `C.RAW_CSV_HEADER`, written by `lib.common.take_csv.write_rows`.
- **Where written**: only `interface/processes/pipeline.py` (recorder thread) and `lib/recordings/importing.py` write takes, through `lib.common.take_csv.TakeWriter`, which calls the two writers. Do not write CSV rows anywhere else.
- **Not detected**: a frame without a person has a row with blank point cells in
  `<stem>.csv` and no rows in the raw file. Low-score joints are still written,
  with their score.
- **Empty cells**: `z_rel` and `world_*` are empty for MoveNet and YOLO. A take holds
  one model. A point it cannot give (hands and feet with MoveNet or YOLO) has only
  empty cells.
- **Older layout** (long `<stem>.csv`, maybe no `_raw.csv`) must still play.
- **Time**: `frame` and `t_s` count from the start of the take. `t_s` is the true frame time; `C.VIDEO_FPS` is only nominal.
- **Individuals**: each has a folder `recordings/P###/` with their takes and
  `subject.json`. A take goes to the folder of the person chosen at Capture.
- **UI takes**: the `.csv` and `.mp4` share a stem, and CSV frame N is video
  frame N. The video is the raw frame: unmirrored, no overlays.
- **Names**: `<kind>_<Note>_<number>`, from `lib.recordings.subjects.take_name`: the note in CamelCase
  (`C.NO_NOTE_NAME` without one), the number one above the last of that kind and note in
  the folder, from 001. Older takes have date and time instead; `take_kind` accepts both.
- **Kind of take**: the stem's prefix is the `C.TAKE_KINDS` key chosen at Capture,
  `pose_` or `calib_` (calibration, recorded with `C.CALIB_MODEL`).
- **Take length**: webcam calibration takes hold frames with 0 <= t_s < `C.CAPTURE_DURATION_S`; webcam
  pose takes have no limit and end when the user presses Stop (`Take.limit_s`, `Pipeline.stop_take`);
  imported takes hold the whole video, those of the Cut tab exactly the chosen frames.
- **Imports** (Individuals tab, `lib.recordings.importing.import_take`): the video is copied unchanged
  if it is an `.mp4`, else converted to H.264 (`lib/recordings/video.py`). `t_s` is the file's own
  time. `<stem>_info.json` holds the camera's horizontal field of view, which the fit
  uses instead of `C.CAMERA_HFOV_DEG`, and the original file name. Takes without one
  are normal.
- **Clips** (Cut tab, `import_take` with a `Clip`): always re-encoded to H.264; `t_s` counts
  from the first frame of the clip. The info file also has `source_start_s`,
  `source_end_s` and the note.
- **Note** of a take: `note` in `<stem>_info.json`, left out when blank. Changing it on the
  Individuals tab renames the take's files and its `source_takes` entries (`lib.recordings.subjects.rename_take`).
- **Exports** go to `C.EXPORTS_DIR` as `P###_<stem>[_skeleton]_<format>.mp4`, those of Save video
  as `[P###_]<stem>_plots_<number>.mp4`; an existing one is never overwritten. The takes themselves are not changed.
- **Datasets** (Dataset tab): written only by `lib.recordings.dataset.build`, into `C.DATASETS_DIR/<name>/`
  (`<split>.npz`: the split's windows packed and padded, with `length`, per-frame `labels` multi-hot over the
  manifest's `nodes` and `progress`; `index.csv`, a row per window with the `classes` it holds; `manifest.json`, with `class_counts`
  per split), never into `recordings/`.
  Written in `.<name>.partial` and renamed when done; a failed or cancelled one removes only that folder. An existing
  dataset is never overwritten. They are not takes: the CSV rules above do not apply to them.
- **Trained models** (Train tab): written only by `lib.learning.train.train`, into `C.TRAINED_DIR/<name>/`
  (`model.pt`; `config.json`, with the tuned `thresholds`; `metrics.json`; `history.csv`, a row per epoch,
  appended as it trains; `predictions.npz`, the Validation and Test outputs per window), the same way:
  `.<name>.partial` first, never overwritten. A dataset is only read. A search's trials are such models,
  `search_###_t###`, written by `train.train` called from `lib.learning.search.search`; its record
  `C.SEARCHES_DIR/<name>/study.json` is written only by `search`, never overwritten; beside it, while the search runs,
  `C.SEARCH_PREPARED/` (the dataset's scaled arrays, `train.prepare`, memory-mapped by the trials), deleted when it ends. After training the one thing written
  into a model's folder is its `C.RESULTS_DIR_NAME/` cache of intervals, only by `lib.learning.results`
  from the Results window's process.
- **Deleting datasets and trained models**: only by the user's Delete buttons on the Train tab (datasets also on the
  Dataset tab's Datasets list), and by a search, which deletes its own completed trials that are best on neither
  Validation loss nor Validation macro F1 when it ends (`lib.learning.search._thin`); both through
  `lib.learning.train.delete`, which refuses any folder not directly in `C.DATASETS_DIR` or `C.TRAINED_DIR`.
  It is permanent. Models trained on a deleted dataset are kept.
- **Annotations** (Annotate tab): `<stem>.json` beside a video (`C.ANNOTATION_SUFFIX`), written only
  by `lib.recordings.annotations.save`, on every change; deleted when its last segment is removed.
  `frames`, and `segments` of `first`/`last` (frame numbers, both included; frame N is CSV row N),
  `t_first`/`t_last` (the CSV's `t_s`, else the file's own time) and `labels` (1 to
  `C.ANNOTATE_LEVELS` levels, broadest first). Segments may overlap. They belong to the take:
  `take_files` lists the file, so Delete removes it and `rename_take` renames it.
- **Live predictions** (Live tab, Predict card On during a take): `<stem>_predicted.json` beside the take
  (`C.PREDICTED_SUFFIX`), written only by `lib.learning.predict.save_live` from the predict thread of
  `interface/processes/pipeline.py` when the take ends, and only if the model ran on one of its frames:
  `model`, `threshold` ("tuned" or a number), `hold_frames`, `every_frames`, `frames` (= the CSV's rows) and
  `levels`, per level the chunks `[first, last, label path]` as `predict.predict` returns them. Never
  overwritten. It belongs to the take: `take_files` lists it, so Delete removes it and `rename_take` renames it.
- **Floor of a take**: `<stem>_floor.json` beside the take (`C.FLOOR_SUFFIX`), written only by
  `lib.recordings.replay.take_floor` (through `lib.recordings.subjects.save_floor`) when Replay opens a take
  without one fitted for the person's body model (its `model_version`), or on Recompute floor, which
  overwrites it; Live writes none. `normal`, `offset_m` (camera metres at the person's size), `method`
  ("static"), `frames`, `window_s`, `model_version`, `tilt_deg`, `created`. Fitted on seconds 1–3 of the
  take (else 0–2), the person taken to stand still; none if those have too few poses. It belongs to the
  take: `take_files` lists it, so Delete removes it and `rename_take` renames it.
- **Closing**: release the video writer and close both CSVs on every exit path. The recorder
  does so when a take ends, fails or the pipeline stops.
- **No gaps between files**: a frame refused because too much is waiting
  (`C.TAKE_QUEUE_MB`) is in neither file; frames are numbered as they are written.
- **`recordings/` is data**: never overwrite, edit or delete existing files. The
  editable files are `subject.json`, written only by `lib/recordings/subjects.py`, and the note in
  `<stem>_info.json`, only by `lib.recordings.subjects.save_note`, which keeps its other keys, `<stem>.json`, only
  by `lib.recordings.annotations.save`, and `<stem>_floor.json`, only by `lib.recordings.replay.take_floor`. File
  names change only through `lib.recordings.subjects.rename_take`. The one exception to deleting: the
  user's Delete button on the Individuals tab, through `lib.recordings.subjects.delete_files`. It is permanent.
