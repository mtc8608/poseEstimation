---
paths:
  - "**/*.py"
---

# Recordings and CSV

- **Layout**: long format, one row per joint, per model, per frame. The columns
  are `C.CSV_HEADER`; `lib.utils.write_rows` writes them in that order. Change
  both together, and check `FileClock`, which reads `frame` and `t_s`.
- **One writer**: `user_interface.py` uses `write_rows`. Do not write CSV rows anywhere else.
- **No rows for a model on a frame** means not detected. Low-score joints are
  still written, with their score.
- **Empty cells**: `z_rel` and `world_*` are empty for MoveNet and YOLO. A take holds
  one model; joints it does not have get no rows.
- **Time**: `frame` and `t_s` count from the start of the take. `t_s` is the true frame time; `C.VIDEO_FPS` is only nominal.
- **Individuals**: each has a folder `recordings/P###/` with their takes and
  `subject.json`. A take goes to the folder of the person chosen at Capture.
- **UI takes**: the `.csv` and `.mp4` share a stem, and CSV frame N is video
  frame N. The video is the raw frame: unmirrored, no overlays.
- **Take length**: frames with 0 <= t_s < `C.CAPTURE_DURATION_S`.
- **Closing**: release the video writer and close the CSV on every exit path.
- **`recordings/` is data**: never overwrite, edit or delete existing files. The
  one editable file is `subject.json`, written only by `lib/subjects.py`.
