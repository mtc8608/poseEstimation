---
name: reduced-skeleton-plan
description: "Design and remaining plan (remade 2026-11-29 against b05fa99): turn the 18-point pose CSV into one row per frame with 39 blank kinematic-state columns; built in df7dee4, existing takes converted, webcam check pending"
metadata:
  type: project
---

# Wide Pose CSV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax. Work inline on `main`; spawn no agents unless the user asks.

**Goal:** Write each take's 18 points as one row per frame, with columns reserved for the state of the future kinematic model.

**Architecture:** `to_common` already gives every model's result as 18 points. A new `write_pose_row` writes that result to `<stem>.csv`. `write_rows` keeps writing `<stem>_raw.csv` in the long layout.

**Tech stack:** Python 3.12 (project `.venv`), NumPy, Tkinter. No new dependencies.

**Spec:** the Design section below.

## Already built (commits fcd5662, 734afb9, b05fa99; do not redo)

- 18 points: `C.POINT_NAMES` (`head`, `neck`, then left, then right: shoulder, elbow, wrist, hand, hip, knee, ankle, foot), `C.POINT_EDGES`, `C.POINT_SOURCES`. Head is the ear mean, neck the shoulder mean, hand the pinky/index mean, foot is `foot_index`; score is the lowest of the sources.
- `to_common` in `lib/models.py`; `PoseResult.raw` has the model's own joints. MediaPipe, MoveNet and YOLO are selectable, one per take.
- `<stem>_raw.csv` (`C.RAW_CSV_SUFFIX`); no take if either CSV cannot be opened; `subjects.takes` skips raw files; drawing, table and plots use the 18 points.
- UI in `interface/`, started with `run.py`.

## Status (2026-11-29)

Both tasks are built (df7dee4). At the user's request the two existing takes (P001, P002) were converted: the old long CSV was renamed `_raw.csv` unchanged and the wide CSV built from it. Tested with those recordings, including as the camera; a capture from a physical webcam is still unchecked. The sections below describe the state before the change.

## Design

**Why:** set the file structure now; [[kinematic-model-proposal]] fills the state columns later. Head+neck, hands and feet are single rigid blocks.

**`<stem>.csv`**, 204 columns: `frame`, `t_s`, `model`; 18 points x 9 fields (162), named `<point>_<field>`; 39 state columns, always blank for now. Exactly one row per frame. A frame without a person has blank point cells.

| Per 300-frame take | Today | After |
|---|---|---|
| `<stem>.csv` | 5,400 | **300** |
| `<stem>_raw.csv`, MediaPipe (33 joints) | 9,900 | 9,900 |
| `<stem>_raw.csv`, MoveNet or YOLO (17 joints) | 5,100 | 5,100 |

Header rows are not counted. Long-file counts assume a person in every frame.

**State columns**, in order (prefix `q_`; degrees unless `_m` or quaternion):
- `root_x_m`, `root_y_m`, `root_z_m`, `root_qw`, `root_qx`, `root_qy`, `root_qz`
- `trunk_`, then `neck_`: `swing_x_deg`, `swing_y_deg`, `twist_deg`
- left, then right: `<side>_shoulder_swing_x_deg`, `_shoulder_swing_y_deg`, `_shoulder_twist_deg`, `_elbow_flexion_deg`, `_forearm_twist_deg`, `_wrist_flexion_deg`, `_wrist_deviation_deg`, `_hip_swing_x_deg`, `_hip_swing_y_deg`, `_hip_twist_deg`, `_knee_flexion_deg`, `_ankle_flexion_deg`, `_ankle_inversion_deg`

39 columns are 38 degrees of freedom (the quaternion has one redundant value).

**Approaches:** A, a second writer for the wide file beside `write_rows` (picked: the raw file and its writer stay as they are). B, keep the long file and convert to wide afterwards (two layouts of the same data, nowhere to store the state). C, one long file with point and state rows (empty columns; the user chose wide).

**User decisions:** wide; 9 fields per point; swing/twist ball joints; 39 state columns; raw in a second CSV; a row for every frame.

**My calls, to check:** degrees; quaternion order w, x, y, z; `CSV_HEADER` renamed `RAW_CSV_HEADER`; a point the model cannot give has nine blank cells.

**Non-goals:** computing any state value, the kinematic model, its axes, signs and neutral pose, bone lengths for hand, foot, torso or neck, converting old takes.

**Known limits:** only MediaPipe has world coordinates, so MoveNet and YOLO takes cannot feed the 3D fit as designed. Hip-centred data cannot observe root translation. MediaPipe `presence` is not in the raw file (the proposal allows it as a fit weight; visibility is there).

## Global Constraints

- Follow `.claude/rules/`. Fixed values in `constants.py`.
- [[always-use-main]]: work and commit on `main`, no branch or worktree. Remote `origin` is `git@github.com:mtc8608/poseEstimation.git`; `gh` is not installed.
- Before starting: `git fetch`, then stop and ask if `main` is behind `origin/main`, or if files this plan touches have uncommitted changes.
- Existing files in `recordings/` are never changed. Old takes (33-joint long `.csv`, no raw) must still play with their own frame times.
- Tests are scratch scripts in `$S` (session scratchpad), run from there with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/cabsman/Documents/projects/poseSandbox <project>/.venv/bin/python <script>`, writing only to temp folders.
- Any step not pinned here: ask the user first.

## Review Focus

1. No person in view: a blank row in `<stem>.csv`, none in the raw file (Tasks 1, 2).
2. MoveNet or YOLO: hand, foot, `z_rel` and `world_*` cells blank (Task 1).
3. A frame with no person at the start or end of a take still has its `t_s` (Task 2).
4. Load on an old long take and on a new wide take: frame times equal the CSV's (Task 2).
5. Raw CSV cannot be opened: still no take and no leftover file (Task 2).

---

### Task 1: Wide layout and writer

**Files:** Modify `constants.py` (CSV region, module docstring if it names the header), `lib/utils.py`. Test `$S/test_csv.py`.

**Interfaces (produces):**

```python
# constants.py
RAW_CSV_HEADER                # today's CSV_HEADER, renamed, same 14 columns
POINT_FIELDS = ("x_norm", "y_norm", "x_px", "y_px", "z_rel", "score",
                "world_x_m", "world_y_m", "world_z_m")
STATE_COLUMNS: list[str]      # the 39, in the order above
POSE_CSV_HEADER: list[str]    # 204
# lib/utils.py
def write_pose_row(writer, frame_idx, t_s, model_name, res: PoseResult, w, h)
```

Number formats as in `write_rows`. `res` is the 18-point result. The NaN branch of `write_rows` is then unused (raw joints are never NaN): remove it and its docstring sentence. Until Task 2 the UI still needs the old header, so commit both tasks together.

- [x] **Step 1: Write the failing test** (`csv.DictReader` on a `StringIO`; `res = to_common(...)` of random MediaPipe, and of COCO, joints):

```python
assert len(C.STATE_COLUMNS) == 39 and len(C.RAW_CSV_HEADER) == 14
assert len(C.POSE_CSV_HEADER) == len(set(C.POSE_CSV_HEADER)) == 204
assert C.POSE_CSV_HEADER[:4] == ["frame", "t_s", "model", "head_x_norm"]
assert C.POSE_CSV_HEADER[-39:] == C.STATE_COLUMNS
assert C.STATE_COLUMNS[3] == "q_root_qw"
assert C.STATE_COLUMNS[-1] == "q_right_ankle_inversion_deg"
P = C.POINT_NAMES.index
# MediaPipe
assert row["left_hand_world_x_m"] == f"{res.world[P('left_hand'), 0]:.5f}"
assert row["neck_x_px"] == f"{res.xy_norm[P('neck'), 0] * 640:.1f}"
assert all(row[c] == "" for c in C.STATE_COLUMNS)
# not found: exactly one row
assert [row["frame"], row["t_s"], row["model"]] == ["7", "0.2500", "mediapipe"]
assert sum(v != "" for v in row.values()) == 3
# COCO
assert all(coco[f"left_hand_{f}"] == "" for f in C.POINT_FIELDS)
assert coco["left_wrist_score"] != "" and coco["left_wrist_world_x_m"] == ""
assert coco["left_wrist_z_rel"] == ""
```

- [x] **Step 2: Run it.** Expected: `AttributeError` for `STATE_COLUMNS`.
- [x] **Step 3: Implement.**
- [x] **Step 4: Run it.** Expected: exits 0.

### Task 2: Record the wide file

**Files:** Modify `interface/user_interface.py` (import, `start_capture`, `_tick`, `FileClock` docstring, module docstring), `.claude/rules/recording-csv.md`, `.claude/rules/code-reuse.md`. Test `$S/test_take.py`, `$S/test_video.py`.

**Interfaces:** Consumes Task 1.

- `start_capture` writes `POSE_CSV_HEADER` to the main file and `RAW_CSV_HEADER` to the raw one. `_tick` calls `write_pose_row` on every recorded frame; the raw call is unchanged. `FileClock`'s code needs no change.

- [x] **Step 1: Write the failing test `test_take.py`**: replace `open_camera` (noise frames), `load_model` (stub with `unit`, `joint_names`, `close`; `process` returns `to_common` of random joints, and `PoseResult()` on the first, every fifth and all late frames) and `CapturePrompt` in `interface.user_interface`; temp recordings folder with P001; `COUNTDOWN_S=0`, `CAPTURE_DURATION_S=0.5`; pump `root.update()`. Cases:
  - files are exactly `.csv`, `_raw.csv`, `.mp4` and `subject.json`; `.csv` rows == mp4 frames, with `frame` 0..N-1; raw rows == 33 x frames with a person.
  - `FileClock(mp4, 30).times` equals the `.csv` `t_s` values, to 1e-9.
  - `subjects.takes` gives one name.
  - `open` patched in `interface.user_interface` to raise `OSError` for `_raw.csv`: no new files, status starts "Could not start the take", `frame_idx` still rising.
  - `FileClock` on a temp copy of `recordings/P001/pose_20261129_115727.*`: 300 times, equal to its CSV's.
- [x] **Step 2: Write `test_video.py`**: real `MediaPipePose` over a temp copy of that mp4, `write_pose_row` per frame (timestamps from `FileClock`) to a temp CSV: 300 rows, 204 columns, and more than 290 rows with a `left_wrist_score`.
- [x] **Step 3: Run both.** Expected: `test_take.py` fails on the row count; `test_video.py` passes (it needs only Task 1).
- [x] **Step 4: Implement**, and update the docstrings. `grep -rnw CSV_HEADER --include=*.py .` (excluding `.venv`) finds nothing.
- [x] **Step 5: Update the rules.** recording-csv: the two layouts, their headers and writers; a frame without a person has a blank row in `.csv` and none in the raw file; state columns are blank; takes from before this are long. code-reuse: `write_pose_row`, `write_rows`.
- [x] **Step 6: Run all three scripts.** Expected: each exits 0. Check `git status` shows only the planned files.
- [x] **Step 7: Commit on `main`**: "Write the pose CSV as one row per frame with kinematic-state columns". Stage only the planned files.
- [ ] **Step 8: Check with the user on the real camera** (one take per model, then Load it). Report as unverified until they have. Push to `origin/main` only after they say so.
