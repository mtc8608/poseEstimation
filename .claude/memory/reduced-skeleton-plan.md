---
name: reduced-skeleton-plan
description: "Design and implementation plan (2026-11-29): 18-point skeleton, wide pose CSV with 39 empty kinematic-state columns, raw long CSV beside each take; plan awaiting approval"
metadata:
  type: project
---

# Reduced Skeleton and Pose CSV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax. The user picks the method; spawn no agents unless they choose it.

**Goal:** Show and record 18 body points instead of 33 landmarks, in a one-row-per-frame CSV that already has the columns of the future kinematic model.

**Architecture:** Models still return raw results. `reduce_pose` in `lib/models.py` makes the 18-point result used for drawing and the pose CSV. The raw result still feeds the arm metrics and goes to a second CSV in today's long layout.

**Tech stack:** Python 3.12 (project `.venv`), NumPy, OpenCV, Tkinter. No new dependencies.

**Spec:** the Design section below.

## Design

**Why:** head detail, fingers and toes are not wanted: head+neck, each hand and each foot are single rigid blocks. The file structure is set now; [[kinematic-model-proposal]] fills the state columns later.

| Point (in column order) | MediaPipe sources | MoveNet sources |
|---|---|---|
| head_neck | left_ear, right_ear | same |
| neck_base | left_shoulder, right_shoulder | same |
| left/right shoulder, elbow, wrist, hip, knee, ankle | same name | same name |
| left/right hand | pinky + index of that side | none |
| left/right foot | foot_index of that side | none |

Order: head_neck, neck_base, then for left, then right: shoulder, elbow, wrist, hand, hip, knee, ankle, foot.

- A derived point is the mean of its sources (xy, z and world); its score is their minimum. A point with no source is NaN with score 0.
- Edges: head_neck-neck_base, neck_base-shoulder, shoulder-elbow-wrist-hand, shoulder-hip, hip-hip, hip-knee-ankle-foot.

**`pose_<time>.csv`**, wide, 204 columns: `frame`, `t_s`, `model`; 18 points x 9 fields (162); 39 state columns, always blank for now. One row per model per frame, so a 10 s take at 30 fps is 300 rows plus the header (MediaPipe only). A frame without a person keeps its row, with all point cells blank.

**`pose_<time>_raw.csv`**: today's long layout and `write_rows`, unchanged (9,900 rows for 300 frames with a person). Kept because the model's inverse kinematics needs knuckles and heels for twist.

State columns, in order (`q_` prefix; degrees unless `_m` or quaternion):
- root: `q_root_x_m`, `_y_m`, `_z_m`; `q_root_qw`, `_qx`, `_qy`, `_qz`
- `q_trunk_` and `q_neck_` + `swing_x_deg`, `swing_y_deg`, `twist_deg`
- per side (left, then right): shoulder swing_x, swing_y, twist; elbow_flexion; forearm_twist; wrist_flexion, wrist_deviation; hip swing_x, swing_y, twist; knee_flexion; ankle_flexion, ankle_inversion

39 columns are 38 degrees of freedom (the quaternion has one redundant value).

**Approaches:** A, one reducer after the models (picked by the user: one definition, raw stays available). B, reduce in the wrappers (arm tracker and raw file need rework). C, filter at each output (two definitions drift).

**User decisions:** 18 points; 9 fields per point; swing/twist for ball joints; 39 state columns; raw in a second CSV; rows for undetected frames.

**My calls, to check:** degrees; quaternion order w, x, y, z; minimum score; `_raw.csv` suffix; hand = pinky/index knuckle mean; foot = foot_index; if either CSV cannot be opened there is no take.

**Non-goals:** computing any angle, the kinematic model, axes/signs/neutral pose, bone lengths for hand, foot, torso or neck, converting old takes, speeding up inference (MediaPipe always computes 33 landmarks).

**Known limits:** hip-centred world data cannot observe root translation; trunk flexion and pelvic tilt are not separable from landmarks; the references have no neck ROM.

## Global Constraints

- Follow `.claude/rules/`. Fixed values in `constants.py`. `MP_JOINT_NAMES` and `MN_JOINT_NAMES` are not reordered or shortened.
- Existing files in `recordings/` are never changed. Old long takes must still play with their own frame times.
- Arm table and plots unchanged; they use the raw result.
- Tests are scratch scripts in `$S` (session scratchpad), run from there with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/cabsman/Documents/projects/poseSandbox <project>/.venv/bin/python <script>`, writing only to temp folders.
- No commits unless the user asks. Any step not pinned here: ask the user first.

## Review Focus

1. MoveNet switched on: hand/foot cells blank, no crash or NaN cast warning when drawing (Tasks 1, 2).
2. No person in view: blank row in the pose CSV, nothing in the raw CSV (Task 2).
3. Raw CSV cannot be opened: no take, no leftover files, frame loop continues (Task 3).
4. Takes list and Load: `_raw.csv` is not a separate take; frame times come from the pose CSV (Task 3).
5. Old long take loaded: frame times unchanged (Task 3).

---

### Task 1: Points and reducer

**Files:** Modify `constants.py` (Skeleton region), `lib/models.py`, `lib/utils.py` (`draw_skeleton`). Test `$S/test_reduce.py`.

**Interfaces (produces):**

```python
# constants.py
POINT_NAMES: list[str]                        # the 18, in order
POINT_EDGES: list[tuple[int, int]]            # indices into POINT_NAMES
MP_POINT_SOURCES: dict[str, tuple[int, ...]]  # point -> indices in MP_JOINT_NAMES
MN_POINT_SOURCES: dict[str, tuple[int, ...]]  # () = the model has no such point
# lib/models.py
def reduce_pose(res: PoseResult, sources: dict[str, tuple[int, ...]]) -> PoseResult
```

`reduce_pose` keeps `infer_ms`; a result that is not `found` gives an empty `PoseResult`. `z`/`world` stay None when the model has none. Indices are looked up by name, as `ARM_JOINT_IDX` does. `draw_skeleton` must tolerate NaN in points it does not draw.

- [ ] **Step 1: Write the failing test** (raw = 33 random landmarks):

```python
assert len(C.POINT_NAMES) == 18 and len(C.POINT_EDGES) == 18
r = reduce_pose(raw, C.MP_POINT_SOURCES); P = C.POINT_NAMES.index
assert r.xy_norm.shape == (18, 2) and r.world.shape == (18, 3)
assert np.allclose(r.world[P("head_neck")], raw.world[[7, 8]].mean(0))
assert np.allclose(r.world[P("neck_base")], raw.world[[11, 12]].mean(0))
assert np.allclose(r.xy_norm[P("left_hand")], raw.xy_norm[[17, 19]].mean(0))
assert np.allclose(r.world[P("right_foot")], raw.world[32])
assert np.allclose(r.world[P("right_elbow")], raw.world[14])
assert r.score[P("right_hand")] == raw.score[[18, 20]].min()
assert r.infer_ms == raw.infer_ms and not reduce_pose(PoseResult(), C.MP_POINT_SOURCES).found
m = reduce_pose(mn_raw, C.MN_POINT_SOURCES)      # 17 joints, no z/world
assert m.world is None and m.z is None
assert np.isnan(m.xy_norm[P("left_hand")]).all() and m.score[P("left_hand")] == 0
with warnings.catch_warnings():
    warnings.simplefilter("error")
    draw_skeleton(np.zeros((480, 640, 3), np.uint8), m, C.POINT_NAMES, C.POINT_EDGES)
```

The 18 edges: head 1, neck_base-shoulders 2, per side shoulder-elbow, elbow-wrist, wrist-hand, shoulder-hip, hip-knee, knee-ankle, ankle-foot (14), hip-hip 1.

- [ ] **Step 2: Run it.** Expected: `ImportError` for `reduce_pose`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it.** Expected: exits 0.

### Task 2: CSV layouts

**Files:** Modify `constants.py` (CSV region), `lib/utils.py`. Test `$S/test_csv.py`.

**Interfaces:** Consumes Task 1. Produces:

```python
# constants.py
RAW_CSV_HEADER      # today's CSV_HEADER, renamed, same columns
RAW_CSV_SUFFIX = "_raw.csv"
POINT_FIELDS = ("x_norm", "y_norm", "x_px", "y_px", "z_rel", "score",
                "world_x_m", "world_y_m", "world_z_m")
STATE_COLUMNS: list[str]      # the 39
POSE_CSV_HEADER: list[str]    # 204; point columns are f"{point}_{field}"
# lib/utils.py
def write_pose_row(writer, frame_idx, t_s, model_name, res, w, h)   # res is reduced
```

Number formats as in `write_rows`. NaN, or a field the model lacks, is an empty cell; a point without a source has an empty score too.

- [ ] **Step 1: Write the failing test** (through `csv.DictReader`):

```python
assert len(C.STATE_COLUMNS) == 39 and len(C.POSE_CSV_HEADER) == 204
assert len(set(C.POSE_CSV_HEADER)) == 204
assert C.POSE_CSV_HEADER[:4] == ["frame", "t_s", "model", "head_neck_x_norm"]
assert C.STATE_COLUMNS[3] == "q_root_qw" and C.STATE_COLUMNS[-1] == "q_right_ankle_inversion_deg"
assert len(C.RAW_CSV_HEADER) == 14
# found: row["left_hand_world_x_m"] == f"{world:.5f}", x_px == f"{x_norm * 640:.1f}"
# every state cell is ""
# not found: one row, frame/t_s/model filled, the other 201 cells ""
# MoveNet: left_hand_* all "", left_wrist_score filled, left_wrist_world_x_m ""
# write_rows for a not-found result writes nothing
```

- [ ] **Step 2: Run it.** Expected: `AttributeError` for `STATE_COLUMNS`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it.** Expected: exits 0.

### Task 3: Recording, drawing and takes list

**Files:** Modify `interface/user_interface.py` (`__init__`, `start_capture`, `stop_capture`, `_tick`, `_compose`, `FileClock` docstring, module docstring), `lib/subjects.py` (`takes`), `.claude/rules/recording-csv.md`, `.claude/rules/code-reuse.md`. Test `$S/test_take.py`.

**Interfaces:** Consumes Tasks 1 and 2. Produces on `PoseApp`: `raw_file`, `raw_writer`.

- `_tick` reduces each result once. `_compose` draws the reduced results with `POINT_NAMES`/`POINT_EDGES`. `ArmTracker` and `write_rows` get the raw ones.
- `start_capture` opens both CSVs before the video. On `OSError` it closes and removes whatever this call created, then reports as it does today. `stop_capture` closes both.
- `subjects.takes` skips names ending in `RAW_CSV_SUFFIX`.

- [ ] **Step 1: Write the failing test**: `open_camera` (noise frames), `MediaPipePose` (stub returning 33 random landmarks, and `PoseResult()` on every fifth frame) and `CapturePrompt` replaced by stubs; temp recordings folder with P001; `COUNTDOWN_S=0`, `CAPTURE_DURATION_S=0.5`; pump with `root.update()`. Cases:
  - a take leaves exactly `.csv`, `_raw.csv` and `.mp4`; pose rows == mp4 frame count; raw rows == 33 x frames with a person.
  - `subjects.takes` gives one name.
  - `FileClock` on the new mp4 has one time per pose row, equal to its `t_s`.
  - raw open fails (patch `open` in `interface.user_interface` to raise `OSError` for `_raw.csv`): no files left, status message, frame count still rising, Individuals tab enabled.
  - `FileClock` on a copy of `recordings/P001/pose_20261129_115727.*`: 300 times, equal to the CSV's `t_s`.
  - `draw_skeleton` is called with `C.POINT_NAMES`.
- [ ] **Step 2: Run it.** Expected: fails on the missing `_raw.csv`.
- [ ] **Step 3: Implement**, and update the docstrings. Remove `MP_EDGES` and `MN_EDGES` from `constants.py` once `grep` shows no use.
- [ ] **Step 4: Update the two rules**: recording-csv (both files, their headers and writers, blank rows, blank state columns, old takes are long-format); code-reuse (`reduce_pose`; a new model also needs its point sources).
- [ ] **Step 5: Run all three scripts.** Expected: each exits 0.
- [ ] **Step 6: Check with the user on the real camera**: 18 points drawn, a take gives about 300 rows and both CSVs, Load plays it. Report as unverified until they have.
