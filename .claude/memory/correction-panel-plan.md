---
name: correction-panel-plan
description: "Approved design (2026-11-29): Correction panel on Replay with Reanalyze, parameters of the pose correction, numbers per signal, rest rule and smoothing"
metadata:
  type: project
---

Superseded in part (2026-12-01): what is plotted, and where the picker and the numbers table are, is in [[custom-plots-plan]].

Status (2026-11-29): coded and tested without a webcam; the user's check is pending. Related: [[replay-inertia-plan]], [[threaded-pipeline-plan]].

## Intent
The point of the correction is plots that are smoother and more realistic than MediaPipe's. With inertia values "B" it lowers frame-to-frame noise but not the slow wobble: on P004 the right hand's speed at rest is 0.15 m/s raw, 0.15 Live, 0.13 whole take. Depth noise is the larger share at rest. The earlier target (second differences) could not see this.

## Decided by the user
- Panel as a tab beside the signal picker on Replay: inertia on/off and strengths, method (frame by frame or whole take), trust in depth and image points, smoothing, rest rule; Reanalyze, Reset, Save as default, a smoother preset.
- Reanalyze only redoes the correction. Values are temporary until Save as default, which also applies to Live.
- Raw against corrected: the two curves, plus numbers per ticked signal (jitter, at rest, range).
- Starting values stay; the smoother preset is a suggestion. No timing runs.

## Design
- `kinematics.Correction` (frozen) holds the parameters; `PoseSolver`, `correct_take` and the pipeline's `Config` carry it. The length fit keeps `FIT_SD_*`.
- The parameters are Settings fields of the tab "Correction", so checking, storing and child processes go through `settings.py`; the panel is built from those fields.
- Reanalyze is a worker job (`lib.recordings.replay:correct`).
- Smoothing: Gaussian over time on the configuration, so bone lengths hold; Replay only, because it uses later frames.
- Rest rule: a body part (torso, each arm, each leg) whose image points move less than a share of the torso's length within a short time is held; arms and legs are measured against their shoulder or hip, the torso absolutely. Works on Live.
- `signals.summary`: the numbers of a curve.

## As built
- 3D view (user request during the build): original and corrected each shown or not, own colours, by-side colouring, Front/Side/Back/Top, bone and joint thickness, trails of the ticked signals' points. The original uses its own torso axes and the same body length; without a body model the length is MediaPipe's median.
- Rest is judged from the averages of the window's two halves and the spread, not from the range: the range was mostly noise.
- Findings (P003, P004; corrected over raw): the Smoother preset (rest 3%, smoothing 0.05 s) brings jitter of hand and foot speed to 0.2 to 0.4 and the speed at rest to 0.05 to 0.35. A 1, 2 and 3 Hz elbow swing keep 95, 82 and 62% of their size; at 0.1 s it is 82, 45 and 16%. Pixel error 2.2 and 2.6 px (default 1.7 and 2.0).
- Not fixed by any of it: the head's height has 1.2 to 1.9 times the raw range, and the hand's depth about the raw range. Larger depth SD (0.3 m) did not help. The trunk's joint angle stays unreliable.
