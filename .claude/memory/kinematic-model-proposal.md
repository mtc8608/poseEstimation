---
name: kinematic-model-proposal
description: "Design proposal (not implemented) for a headless body model with constant bone lengths and ROM-limited joints driven by MediaPipe world landmarks; status, design choices, known gaps"
metadata:
  type: project
---

Doc: `artifacts/posesandbox-kinematic-model.md` (claude.ai chat handoff, Nov 2026). Status: proposal. As of 2026-11-29 the code has no kinematic tree, bone lengths, ROM limits, FK or IK; it has landmark extraction, elbow angle, wrist speed and CSV/mp4 recording.

- Focus is Layers 1-2. L1: pelvis-root tree (6 DOF), FK in SE(3). L2: hinge elbow/knee, universal wrist/ankle, ball shoulder/hip with swing-twist limits, no Euler boxes. L3 (Hill muscle ODE) deferred; linked to ICUTwin.
- Pipeline: world landmarks -> median bone lengths once -> weighted damped least-squares IK with temporal term mu -> limit projection -> FK -> render/record.
- Order suggested: Route A (NumPy/SciPy, one arm, inside poseSandbox), then full body on Route B (MuJoCo + mink). Not recommended: SMPL-X. Route A arm chain was only offered, not approved.
- Two landmarks per bone leave axial twist unobservable; doc proposes a third landmark (hand 17-22, heel/foot 29-32).

Gaps found in analysis: pronation and tibial rotation needed by the twist section but have no DOF in L2; mu term missing from the delta-q formula; pelvis/spine are not MediaPipe landmarks; presence is discarded in lib/models.py; hip-centred world data cannot observe root translation; the doc's wording implies MoveNet 3D but it is 2D only.

**Why:** this is the user's stated design direction for the model.
**How to apply:** start from this doc for kinematics work, raise the gaps before building, and build nothing unless asked. ROM values come from [[rom-anthropometry-references]]; evaluation data from [[open-datasets-shortlist]].
