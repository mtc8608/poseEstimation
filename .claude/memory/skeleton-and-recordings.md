---
name: skeleton-and-recordings
description: "How the 18-point skeleton and the two CSVs of a take work: model output to points, wide and raw layouts, reserved kinematic-state columns, limits"
metadata:
  type: reference
---

# Skeleton and recordings

How a camera frame becomes 18 points and how a take is stored. Every value is in `constants.py` (`C`).

```
frame -> model wrapper -> model's own joints -> to_common -> 18 points -> screen, arm table, plots, <stem>.csv
                                  |
                                  +-> kept in PoseResult.raw -> <stem>_raw.csv
```

## The 18 points

Head+neck, each hand and each foot are single rigid blocks: no face detail, fingers or toes. The points are `C.POINT_NAMES`, in this order: `head`, `neck`, then for left, then right: shoulder, elbow, wrist, hand, hip, knee, ankle, foot. Left and right are the person's own. `C.POINT_EDGES` are the bones drawn.

| Point | Mean of (`C.POINT_SOURCES`) |
|---|---|
| head | both ears |
| neck | both shoulders |
| hand | pinky and index knuckles |
| foot | `foot_index` |
| the others | the joint of the same name |

`lib.models.to_common` builds the points from any model. A point's score is the lowest of its sources'. A point the model lacks is NaN with score 0.

| Model | Own joints | Points | World coordinates |
|---|---|---|---|
| MediaPipe | 33 | 18 | yes, metres, hips at the origin, y down |
| MoveNet, YOLO | 17 (COCO) | 14, no hands or feet | no, 2D |

One model runs at a time, so a take holds one. MediaPipe always computes all 33 joints; using 18 points does not make it faster.

## A take

Three files in `recordings/P###/` share the stem `pose_<date>_<time>` (people: `lib/subjects.py`). Frame N is the same in all three. `recordings/` is ignored by git.

| File | One row per | Columns | Writer | Rows for 300 frames |
|---|---|---|---|---|
| `<stem>.csv` | frame | 204 (`C.POSE_CSV_HEADER`) | `write_pose_row` | 300 |
| `<stem>_raw.csv` | joint of the model, per frame | 14 (`C.RAW_CSV_HEADER`) | `write_rows` | 9,900 MediaPipe, 5,100 others |
| `<stem>.mp4` | | the raw camera frame | | |

Both writers are in `lib/utils.py`. Row counts exclude the header. They follow the frame rate the app reaches: 10 s is 300 frames only at 30 fps. Raw counts assume a person in every frame.

**`<stem>.csv`** columns:
- `frame`, `t_s`, `model`.
- 18 points x 9 fields (`C.POINT_FIELDS`), named `<point>_<field>`: `x_norm`, `y_norm`, `x_px`, `y_px`, `z_rel`, `score`, `world_x_m`, `world_y_m`, `world_z_m`.
- 39 state columns (below), blank.

**No person in the frame:** a row with blank point cells in `<stem>.csv`, no rows in the raw file. **2D models:** `z_rel`, `world_*`, hands and feet are blank.

**Why the raw file:** the planned inverse kinematics needs knuckles and heels to solve forearm and foot twist, and the 18 points do not have them separately.

**Playback:** `FileClock` takes each frame's time from `t_s` in `<stem>.csv`. It also reads the older long layout.

The first takes of P001 and P002 were recorded before this layout. Their original long CSV is now `<stem>_raw.csv`, unchanged, and `<stem>.csv` was built from it.

## Kinematic-state columns

`C.STATE_COLUMNS` reserves a place for the state of the model in [[kinematic-model-proposal]]. Nothing computes them yet. All start with `q_`; metres, unit quaternion, or degrees.

| Part | Columns |
|---|---|
| root (7) | `root_x_m`, `root_y_m`, `root_z_m`, `root_qw`, `root_qx`, `root_qy`, `root_qz` |
| trunk, neck (3 each) | `swing_x`, `swing_y`, `twist` |
| left, right (13 each) | shoulder `swing_x`, `swing_y`, `twist`; `elbow_flexion`; `forearm_twist`; `wrist_flexion`, `wrist_deviation`; hip `swing_x`, `swing_y`, `twist`; `knee_flexion`; `ankle_flexion`, `ankle_inversion` |

Angle names end in `_deg`, for example `q_left_shoulder_swing_x_deg`. 39 columns are 38 degrees of freedom: the quaternion has one redundant value. Root orientation is a quaternion because a rotation vector wraps when the person turns around. Ball joints use swing and twist, not Euler angles, as the proposal asks. The cells are for the result of its fit, not for angles computed directly from points. Positions of the fitted body need no columns: they follow from this state and the bone lengths.

## Limits

- Only MediaPipe takes have the 3D data the proposed fit uses.
- World coordinates are hip-centred, so root position cannot be observed. Trunk flexion and pelvic tilt cannot be told apart from landmarks.
- The raw file has MediaPipe visibility (`score`) but not `presence`.
- Axes, signs and the neutral pose of the state are not defined yet.
- `subject.json` has no bone lengths for hand, foot, torso or neck, and [[rom-anthropometry-references]] has no neck range of motion.
- Recording from a physical webcam has not been checked since this layout.

## Changing it

The contract is in `.claude/rules/recording-csv.md`. A new point goes in `C.POINT_NAMES`, with its bones in `C.POINT_EDGES` and, if it is a mean or has another name, `C.POINT_SOURCES`; that changes the columns of `<stem>.csv`. A new model is covered in `.claude/rules/code-reuse.md`.
