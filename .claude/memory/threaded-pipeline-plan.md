---
name: threaded-pipeline-plan
description: "Approved plan (2026-11-29): Live as camera, model, IK and recorder threads, plots in a process, offline jobs in a worker; measurements"
metadata:
  type: project
---

Status (2026-11-29): all six steps coded and tested without a webcam; the user's webcam check is pending (real delay, a full take, "Hold frame rate"). The stops in the order below were skipped: the user asked for implementation to completion. Related: [[replay-inertia-plan]], [[live-signals-plan]], [[always-use-main]].

As built, where it differs from the text below:
- Plots of a take freeze when its last pose is through the IK thread and its files are closed.
- Files of a take are opened with "x", so an existing take cannot be overwritten.
- A cancelled job that takes longer than `C.WORKER_STOP_S` goes on tidying up; `Worker.note` says so until it ends.
- The pixel-identical check of the plots and the byte-identical check of the CSVs against the serial code passed for all three models.

Measured in the real app, simulated 30 fps camera (4-frame buffer, 480x640), one run: MediaPipe with 0, 6 and 20 signals median 30 to 31 ms, p95 40 ms, worst UI gap 8 to 32 ms; YOLO p95 41 ms. With 12 busy processes p95 98 ms. During a take p95 39 ms quiet but 360 ms with 12 busy processes, since every frame is kept; none lost. During takes single UI stalls of 59 to 100 ms, inside `_show_frame`, cause not found. Replay opening P004 took 8.8 s with a worst window gap of 45 ms.

# Threaded Live pipeline, plot process, background worker

## Context
Everything runs on Tk's thread: camera read, model, IK, recording, drawing and plots take turns. The user wants the CPU used in parallel, for **low live latency first**. The request was a study and a plan; nothing is coded until separately asked.

Base: working tree of 2026-11-29 18:10. All eight Replay tasks are coded, uncommitted; the user's Replay check is still noted as pending. Live only handles the camera.

## What the study found
Core Ultra 7 155H, 22 threads. Per-part times on P004's frames (576x1024).

| Measured | Result |
|---|---|
| MediaPipe / MoveNet / YOLO, per frame | 13-15 / 2.5 / 27 ms |
| IK / video write / drawing / Tk image / 3D view (Replay) | 6-7 / 3 / 0.4 / 5 / 5 ms |
| Plot redraw, 6 / 20 signals, both versions | 48 / 95 ms; the curves are only 1-3 ms of it |
| MediaPipe + IK in two threads | neither slows the other |
| All three models run from another thread | same results on 60 frames each |
| Webcam | 20 fps (50 ms), though it reports 30 |
| Loop slower than the webcam | frames 180-300 ms old: the 4-frame buffer goes stale |
| `CAP_PROP_BUFFERSIZE = 1` | 10 fps: do not use |
| Replay open of P004 / fit of one take | 7.9 / 2.4 s |
| Imports of a worker / plot child | 0.8 s, 152 MB / 0.4 s, 91 MB |

Capture to screen: simulated 30 fps camera, 480x640, 6 signals, recorder not included, range of two 11 s runs:

| Layout | Quiet: median / p95 / worst UI gap | 12 busy processes: median / p95 / shown |
|---|---|---|
| Today | 35 / 77-80 / 95-112 ms | 291-335 / 471-520 ms / 15 fps |
| Today + plot process | 26-27 / 36-39 / 56-57 ms | 284-322 / 416-461 ms / 14-16 fps |
| Threads + plot process, model and IK together | 29 / 36-42 / 12-13 ms | 86-88 / 121-122 ms / 18 fps |
| **Threads + plot process, model and IK split** | **29 / 38 / 15-32 ms** | **93 / 136 ms / 24 fps** |

An earlier figure given to the user (78 ms median and 145 ms p95 today) came from runs while another session was working. The table above replaces it.

- **Quiet machine: the plot process gives the whole latency gain.** Threads add smoothness (UI gap).
- **Busy machine, or any loop slower than the camera: threads matter.** Stale frames are dropped instead of queuing, so delay falls about 3x. Splitting IK then shows 24 fps instead of 18.
- **Threads without the plot process are worse than today** (p95 92-102 against 73 ms): the redraw competes for the GIL.
- 22 threads cannot be filled: about 26 ms of work per 33 ms frame. A 0.5 ms GIL switch interval did not help.
- The camera adds about 51 ms before `read()` returns; software cannot remove that.
- 20 fps probably comes from the webcam's dynamic-framerate control (it is on). Not proven: it was read, not changed.
- **GPU:** MediaPipe's GPU delegate fails on both chips (LiteRT tensor-buffer error). OpenCV has no CUDA; OpenCL was not tried.
- Limits: simulated camera, one machine, synthetic load.

## Decided by the user
- Threads: camera, model, IK, recorder, and Tk for display only. Live plots in a separate process.
- Live drops stale frames. A take keeps every frame; overflow is counted and shown.
- `t_s` stays the time `read()` returned.
- "Hold frame rate" setting, off by default.
- Replay opening, fit and import run in a background process, without parallel solving.
- Threads live in `interface/processes/pipeline.py`.

## Design

```
camera --Inbox--> model --Inbox--> IK --> results --> Tk (poll) --> plot process
                    \--queue--> recorder                  ^ image |
```

### `interface/processes/pipeline.py` (new, no Tk)
- `Packet`: `t`, `image` (never written to), `config`, `take`, `res`, `corrected`, `ik_text`.
- `Config` (frozen): model key, model, body model, field of view, reason, generation. `configure()` swaps it whole. A packet gets its config from the model thread, and later stages use that one. Tk ignores packets of an older generation, so units and body models never mix in a curve. IK rebuilds its solver when the config or frame size changes.
- `Inbox` (deque + `Condition`): outside a take, a new packet replaces the waiting one. Packets of a take are all kept, up to `C.TAKE_QUEUE_MB`. Beyond that the frame is refused at the **camera** inbox only, before it has a number, and counted.
- **Camera thread** owns the capture: reads, stamps and releases it in its own `finally` (releasing during a read is unsafe). It also decides a take's bounds: frame 0 is the first at or after the countdown's end, and 0 <= t_s < `C.CAPTURE_DURATION_S`.
- **Model thread:** `model.process`, then IK inbox and recorder. The recorder and, for take packets, IK queues block when full, so drops happen in one place.
- **IK thread:** the body of today's `_correct`. A failed solve blanks that frame only.
- **Recorder thread:** opens the files on a take's first packet, writes, closes them in `finally`. It numbers frames as it writes, so CSV row N stays video frame N. The file code of `start_capture` and `stop_capture` moves here.
- **Results:** a bounded list; only the newest packet keeps its image.
- **Events to Tk:** take started, saved, failed; stage failed.
- `stop()`: camera first, then the rest drains so a take under way is saved. A camera thread that does not end in `C.CAMERA_STOP_S` blocks reopening, with a message.

### `interface/user_interface.py`
- `_tick` polls every `C.UI_TICK_MS`: handle events, add all new poses to the plot, show the newest frame. It no longer reads, infers or writes.
- `csv_writer is not None` becomes a take state: none, countdown, recording, saving. Buttons stay locked until saved. `_sync_buttons` remains the only setter.
- Status line: camera fps, shown fps, delay (`t` to shown), frames dropped.

### `interface/processes/plot_process.py` (new) and `interface/components/playback.py`
- The Tk-free part of `SignalPlot` becomes `SignalFigure` in `plot_process.py`. `SignalPlot` (Replay) puts it on a Tk canvas as now, with its cursor.
- `LivePlot` replaces it on Live, with the same methods (`clear`, `add`, `set_selection`, `redraw`, `has_corrected`). Its changes collect in a list and go out only when the child is idle, so sending cannot block Tk. The child returns RGB bytes; Tk shows them in a label. It also sends resizes.
- If the child dies, Live goes on, the plot area gives the reason, and the next `clear` starts a new child.

### `lib/common/worker.py` (new)
- `spawn` only (forking with threads and native libraries is unsafe). The child applies a settings snapshot **before** importing the rest, and exits when its pipe closes.
- `settings.py`: `snapshot()` and `apply(values)`; after Save, live values go to the plot process. Worker jobs carry a snapshot.
- `run.py`: the import moves under the `__main__` guard. Otherwise every child imports Tk and all models.
- `run(target, *args)` is a generator of (fraction, text) with the job's result, so `ProgressWindow` and the fit window keep working. It waits at most 5 ms per step.
- One worker, started with the window and kept warm. Closing the generator asks it to cancel; its own generator closes and removes part files. The wait is capped at `C.WORKER_STOP_S`, with a message if it is still cleaning up.

### Offline jobs
- `lib/recordings/replay.py`: `FrameReader` can be pickled (drops its capture, reopens on arrival), so `open_take` can return its `ReplayTake`. `ReplayTab._open_steps` calls it through the worker.
- `interface/components/body_view.py` is not touched: its OpenGL context belongs to Tk's thread.
- `kinematics.fit`: as it is, called through the worker.
- `PoseApp.import_take` moves to `lib/recordings/importing.py` with the model key as a parameter; `PoseApp` keeps a one-line wrapper.

### Camera setting
- `CAMERA_HOLD_FPS` (bool, off), used when the camera opens. On Linux it sets V4L2 control `0x009a0903` to 0 through an ioctl, and restores the old value on close. Unsupported: ignored, with a status text. A crash leaves it set; the setting's comment says so.

### Rules to change
- `code-reuse.md`: UI threading; loops in `interface/processes/pipeline.py` and `lib/common/worker.py`; only Tk's thread touches widgets; Live plots.
- `recording-csv.md`: where the CSV writers are called; closing.
- `constants.md`: `settings.snapshot()` passes values to child processes and is not a second override.

## Order
1. `run.py` guard, `lib/common/worker.py`, settings snapshot.
2. Plot process. **Stop and report:** this should give most of the gain at little risk.
3. `interface/processes/pipeline.py`, tested without Tk on a fake camera.
4. Wire it into Live, with the take states and status line. **Stop for the webcam check.**
5. Camera setting.
6. Offline jobs; then rules, docstrings and memory. **Stop for the final check.**

Before step 1: the user's Replay check, as steps 2, 4 and 6 edit the same uncommitted files.

## Verification
Scratch scripts run with `.venv/bin/python -B` on copied takes; `recordings/` is only read. No test folder, commits or branch.

- **Latency:** the benchmark above plus the recorder; 0, 6 and 20 signals; all three models. Pass with MediaPipe and 6 signals: quiet p95 <= 50 ms and worst UI gap <= 50 ms; with 12 busy processes p95 <= 160 ms.
- **Take integrity:** fake camera with numbered frames, with a slow model and a slow disk. Row N = video frame N, `t_s` from 0 to under 10, no loss below the memory limit; above it the count matches the gaps.
- **Equivalence:** MediaPipe, with every frame fed as take frames: pose and raw CSVs match today's serial code.
- **Races:** 200 random model switches, individual changes, countdown cancels, tab changes and closes. No hang, no curve mixing two configs, no file left open.
- **Failures:** camera unplugged, unwritable folder, plot child killed, worker killed, cancel during import (no `.part` left).
- **Settings:** a live plot setting reaches the child; a restart setting does not.
- **Replay:** cursor, playing and the 3D view unchanged after the `SignalFigure` split and after opening through the worker.
- **Webcam (user):** real delay, a full take, and fps and brightness with "Hold frame rate" on. If fps does not rise, remove the setting.

## Not proposed
- GPU: see above. YOLO might gain, with a new dependency; untested.
- A process per stage: frames would need shared memory, and MediaPipe and IK already overlap in threads.
- Free-threaded Python: support in this stack was not checked.
- Parallel smoothing: 3x on isolated Jacobians, but the block solver is sequential. Possible later.
- Fewer OpenCV threads: YOLO 27 ms with 22, 31 ms with 4. Reconsider only if YOLO starves other stages.
