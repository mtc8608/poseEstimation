---
name: live-predict-plan
description: "Approved plan (2026-12-06): Live tab subject drop-down, live movement prediction in its own process, shared Predict and Overlay cards, <stem>_predicted.json during takes, video filling the window with controls on the right; coded, capture check pending"
metadata:
  type: project
---

Approved 2026-12-06, after [[movement-model-plan]] and [[threaded-pipeline-plan]]. Status: coded 2026-12-06. Checked: imports, live prediction at camera rate (model_006: predict 3 ms,
loads in ~6 s), streaming windows vs whole-take predict 247/248 frames equal on P001 pose_ArmSwing_001,
save_live into a scratch folder (and its refusal to overwrite). Not checked: a real capture writing
`<stem>_predicted.json`, Replay's Predict button after the card was extracted.

## Context
Live took its subject silently from the Individuals tab (a label like "P001"), could not run a trained
movement model (Train tab) on the camera, and had none of Replay's Overlay ticks. Goal: a subject drop-down
on Live; a Predict card so a trained model predicts the movement frame by frame live, saved beside the
take during a capture; Replay's Overlay card reused on Live.

## Decisions (made with the user)
- **Subject**: a drop-down in Live's controls replaces the active label: "(none)" plus every individual,
  selecting through `subjects_tab.select(id)` so Live and Individuals stay in step and the body model follows.
  Greyed out during the Capture prompt, countdown and take. The Capture prompt still asks who is recorded
  and sets the box.
- **Where torch runs**: a spawned predictor process (`lib.common.worker.spawn`), like the results and plot
  processes; not a pipeline thread, not the shared Worker.
- **Streaming**: rerun the causal net over a rolling buffer of the last `receptive_frames(config)` frames
  (at least `C.LIVE_PREDICT_MIN_FRAMES`), keep the last frame's output. With GRU variants the GRU restarts
  each window: an approximation of true streaming.
- **Needs corrected poses**: MediaPipe plus an accepted body model, as Show corrected.
- **Predict card**: Replay's model box, Tuned, Threshold, Hold frames become a component. Replay keeps
  Predict/Clear; Live adds an On tick and an "Every N frames" field. Live and Replay have independent state;
  Live's values are kept in settings.json (`live_predict`), Replay's stay unsaved.
- **Stride**: "Every N frames" applies always; during a take every Nth frame is queued, never dropped, and
  the label holds in between. Outside a take stale frames are dropped as before.
- **Overlay card**: Replay's card becomes a component taking a list of keys. Live shows Predicted poses,
  Orientation and Text px (no Annotations); ticks and text height shared with Replay. On Live the
  Orientation tick now governs the yaw lines.
- **Output**: overlay lines only ("pose N: label"); during a capture also `<stem>_predicted.json`.
  Replay does not read that file (not now).

- **Layout (asked during coding)**: the live video fills the window and resizes with it (scaled by
  `widgets.fit_image`, also used by `VideoTab._show`; text drawn after scaling); the controls are a column
  right of the video (4:3 picture), status lines at the bottom.

## Design
- constants: `PREDICTED_SUFFIX`, `PREDICT_EVERY_FRAMES`, `PREDICT_EVERY_MAX`, `LIVE_PREDICT_MIN_FRAMES`, `LIVE_OVERLAYS`.
- settings: `live_predict()` / `save_live_predict()` like `overlay()` / `save_overlay()`.
- `lib/learning/predict.py`: `Hold` (stateful, `hold()` loops over it), `Predictor` (load once, `paths()` on
  arrays; `predict()` uses it), `save_live()` writing `{model, threshold, hold_frames, every_frames, frames, levels}`.
- `interface/processes/predict_process.py`: `serve(conn)`, requests `("model", dir, threshold)` and
  `("window", state, world, t, valid)`.
- `interface/processes/pipeline.py`: `Prediction` config, `set_prediction()`, a 5th thread `predict` after ik
  that owns the process, buffer, stride, hold and per-take labels, saves the file at the take's end and
  reports `("saved_predicted", take, error)`; `Result.predicted`.
- `interface/components/predict_card.py`, `interface/components/overlay_card.py` (with `predicted_lines`);
  Replay switched to them.
- `interface/user_interface.py`: subject box, cards, overlay drawing in `_compose`, saved-file text.
- `lib/recordings/subjects.py`: `take_files` lists `<stem>_predicted.json`.
- Rules: recording-csv (Live predictions bullet), code-reuse (process, components, 5 threads), constants (`live_predict`).

## Implementation order
1. constants, settings  2. predict.py  3. cards, Replay switched  4. predict process, pipeline thread
5. Live wiring  6. take_files, rules.

## Verification
Imports; Replay unchanged; offline frame-by-frame `Predictor` vs whole-take `predict()` on a recorded take;
webcam check by the user (subject box, On, Every, saved file frames = CSV rows, rename/delete carry it).
