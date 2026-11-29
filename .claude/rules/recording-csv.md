---
paths:
  - "**/*.py"
---

# Recordings and CSV

- **Layout**: long format, one row per joint, per model, per frame. The columns
  are `C.CSV_HEADER`, in both of a take's files: `<stem>.csv` has the 18 points of
  `C.POINT_NAMES`, `<stem>_raw.csv` the model's own joints. `lib.utils.write_rows` writes them in that order. Change
  both together, and check `FileClock`, which reads `frame` and `t_s`.
- **One writer**: `interface/user_interface.py` uses `write_rows`. Do not write CSV rows anywhere else.
- **No rows for a model on a frame** means not detected. Low-score joints are
  still written, with their score.
- **Empty cells**: `z_rel` and `world_*` are empty for MoveNet and YOLO. A take holds
  one model. A point it cannot give (hands and feet with MoveNet or YOLO) has a row
  with only its name. Older takes have no `_raw.csv`; their `.csv` has the 33 MediaPipe joints.
- **Time**: `frame` and `t_s` count from the start of the take. `t_s` is the true frame time; `C.VIDEO_FPS` is only nominal.
- **Individuals**: each has a folder `recordings/P###/` with their takes and
  `subject.json`. A take goes to the folder of the person chosen at Capture.
- **UI takes**: the `.csv` and `.mp4` share a stem, and CSV frame N is video
  frame N. The video is the raw frame: unmirrored, no overlays.
- **Take length**: frames with 0 <= t_s < `C.CAPTURE_DURATION_S`.
- **Closing**: release the video writer and close both CSVs on every exit path.
- **`recordings/` is data**: never overwrite, edit or delete existing files. The
  one editable file is `subject.json`, written only by `lib/subjects.py`.
