---
name: skeleton-and-recordings
description: "Why the 18-point skeleton, raw CSV and kinematic-state columns are the way they are, and their limits"
metadata:
  type: reference
---

Values are in `constants.py`, the conversion in `lib.modeling.models.to_common`, the CSV contract in `.claude/rules/recording-csv.md`. Not stated there:

- Head+neck, each hand and each foot are single rigid blocks, so there are no face, finger or toe points. Using 18 points does not make MediaPipe faster: it always computes 33.
- The raw CSV exists because the planned inverse kinematics needed knuckles and heels separately, for forearm and foot twist. Since 2026-11-30 the model uses the heels, but only the centre of the hand ([[calibration-plan]]).
- State columns hold the fit of [[kinematic-model-proposal]], not angles computed directly from points. The root is a quaternion because a rotation vector wraps when the person turns around; ball joints are swing-twist. Fitted positions need no columns: they follow from state and bone lengths.
- P001 and P002's first takes predate the two-file layout: `_raw.csv` is the original, `<stem>.csv` was built from it.

Limits:
- Trunk flexion and pelvic tilt cannot be told apart from landmarks.
- `subject.json` has no hand, foot, torso or neck length; [[rom-anthropometry-references]] has no neck ROM.
- Recording from a physical webcam has not been checked since this layout (2026-11-29); nor has the earlier Individuals check (capture as a person, Load, switch tabs) been recorded as done.
