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
  Next: [[calibration-plan]]; needs the person's height and sex typed in first.
- **Segment lengths by joint fit (2026-11-29)**
  Context: MediaPipe's raw medians on that take are biased (thighs differ by 3.3 cm left to right; 2.2 to 3.1 px/cm across segments).
  Verdict: fit bone lengths, camera pitch and per-frame pose together, scaled by typed height, with anthropometric priors; check against 2-3 tape measurements left out of the fit.
  Next: [[calibration-plan]].
- **Kinematic model stored in subject.json (2026-11-29)**
  Context: the model needs lengths, limits and provenance the file lacks.
  Verdict: user chose `subject.json` over a separate file. Nested `kinematic_model` block. `lib.recordings.subjects.save` keeps unknown keys. The first version also copied fitted lengths into blank `*_cm` fields; the user reversed that the same day, because the form then repeated the fit table.
  Next: [[calibration-plan]].
- **Six calibration takes (2026-11-29)**
  Context: P001's take lacks views and motions.
  Verdict: after the prototype, record front T/A-pose, side view, slow turn, elbow flexion with forearm rotation, squat with knee raises, shoulder/trunk/neck motion. Fitted clothes, no headphones, fixed level camera.
  Next: [[calibration-plan]].

- **Calibration or pose chosen at Capture (2026-11-29)**
  Context: a calibration take sets the person's fixed body lengths; pose takes always use those lengths.
  Verdict: chosen in the Capture prompt and marked by filename prefix, `calib_` or `pose_` (the user preferred renaming over a list in `subject.json`; P001's take was renamed on their instruction, a one-off exception to the recordings rule). A pose take of an uncalibrated person is allowed with a notice and blank `q_*`.
  Next: [[calibration-plan]].
- **Fit on request from chosen calibration files (2026-11-29)**
  Context: refitting after every take could change the lengths silently.
  Verdict: a button prompts for one or more calibration files and fits them together. MediaPipe takes only; height is required.
  Next: [[calibration-plan]].
- **Live IK into the pose CSV (2026-11-29)**
  Context: recordings are not edited afterwards, so `q_*` cannot be filled in later.
  Verdict: user chose live IK over a derived file. One added column names the model version used; older CSVs must still play. Accepted cost: a refit does not update old takes. The IK frame budget (about 30 ms with MediaPipe) is untested.
  Next: [[calibration-plan]]; test the frame budget first.

- **One lengths table and take management on the Individuals tab (2026-11-29)**
  Context: the form's ten length boxes and the fit table showed the same numbers; takes could not be deleted.
  Verdict: one table with an editable tape column, always in cm; ratios stay the start view. Takes can be played (button only) and deleted permanently (user choice over trash). Deleting a source of the model warns but is allowed. Deleting individuals was not chosen.

- **Corrected skeleton on the Live tab, display only (2026-11-29)**
  Context: the plan limited live IK to pose takes and wrote it to the CSV; the user asked for it on the Live tab.
  Verdict: mink IK for webcam and played files, own checkbox, only for converged models (else red and disabled). Pose prior, temporal smoothing and CSV output were offered and not chosen.
  Next: [[calibration-plan]].

## Parked

None.

## Rejected

None.
