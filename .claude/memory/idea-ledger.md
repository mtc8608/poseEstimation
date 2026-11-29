---
name: idea-ledger
description: "Verdicts of brainstorms: adopted, parked and rejected ideas"
metadata:
  type: project
---

## Adopted

- **P001 as prototype calibration take (2026-11-29)**
  Context: calibration recordings are to set each individual's fixed body lengths.
  Verdict: prototype on P001's `calib_20261129_115727`, full-body lengths and neutral pose first, then IK. The take is front view only, with no elbow or knee flexion test and no axial rotation, so it cannot give ROM, joint axes or twist zeros.
  Next: plan, not started; needs the person's height and sex typed in first.
- **Segment lengths by joint fit (2026-11-29)**
  Context: MediaPipe's raw medians on that take are biased (thighs differ by 3.3 cm left to right; 2.2 to 3.1 px/cm across segments).
  Verdict: fit bone lengths, camera pitch and per-frame pose together, scaled by typed height, with anthropometric priors; check against 2-3 tape measurements left out of the fit.
  Next: same plan.
- **Kinematic model stored in subject.json (2026-11-29)**
  Context: the model needs lengths, limits and provenance the file lacks.
  Verdict: user chose `subject.json` over a separate file. Nested `kinematic_model` block; the existing `*_cm` fields get fitted lengths only where blank, never over typed values. `lib.subjects.save` keeps unknown keys.
  Next: same plan.
- **Six calibration takes (2026-11-29)**
  Context: P001's take lacks views and motions.
  Verdict: after the prototype, record front T/A-pose, side view, slow turn, elbow flexion with forearm rotation, squat with knee raises, shoulder/trunk/neck motion. Fitted clothes, no headphones, fixed level camera.
  Next: same plan.

## Parked

None.

## Rejected

None.
