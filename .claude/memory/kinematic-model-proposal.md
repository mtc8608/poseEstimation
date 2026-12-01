---
name: kinematic-model-proposal
description: "Unimplemented design for a body model with constant bone lengths and ROM-limited joints; what is decided and the gaps in the doc"
metadata:
  type: project
---

Design: `artifacts/posesandbox-kinematic-model.md`. It is the user's stated direction; as of 2026-11-29 nothing of it is implemented (no tree, ROM limits, FK or IK). Only its state columns (`C.STATE_COLUMNS`) and limb-length and width fields in `subject.json` exist.

- Focus is Layers 1-2; Layer 3 (muscle ODE) is deferred.
- Suggested order: Route A (NumPy/SciPy, one arm), then full body on MuJoCo + mink. The arm chain was only offered, not approved.

Gaps in the doc:
- Its twist section needs pronation and tibial rotation, which Layer 2 has no DOF for. The columns reserve `forearm_twist`, held at zero since 2026-11-30 ([[calibration-plan]]), but nothing for tibial rotation.
- The mu term is missing from the delta-q formula.
- Pelvis and spine are not MediaPipe landmarks.
- It weights by presence, which `lib/modeling/models.py` discards.
- Hip-centred world data cannot observe root translation.
- It implies MoveNet gives 3D.

**How to apply:** start kinematics work from the doc, raise the gaps first, build nothing unless asked. ROM values: [[rom-anthropometry-references]]. Evaluation data: [[open-datasets-shortlist]].
