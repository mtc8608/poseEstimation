---
name: open-datasets-shortlist
description: "Datasets considered for scoring MediaPipe/MoveNet against ground truth; recommendation conflicts with the doc's own criterion, nothing decided"
metadata:
  type: reference
---

`artifacts/posesandbox-open-datasets.md` (2026-11-29, chat summary). Criterion: video paired with mocap ground truth. Web-checked: Human3.6M, AIST++, HumanEva-I, UI-PRMD, KIMORE, IntelliRehabDS, PoseTrack. From model memory only (links/licences unchecked): AMASS, CMU Mocap, 3DPW, MPI-INF-3DHP, CMU Panoptic.

- Doc recommends starting with AIST++ and UI-PRMD, but UI-PRMD has no RGB (models cannot run on it; ROM reference only). Its caveat allows accuracy claims only from UI-PRMD Vicon or Human3.6M/HumanEva markers, so AIST++ is excluded. Kinect is not ground truth.
- Unverified suspicion: the KIMORE row's arXiv 2407.00521 may be a different dataset's paper; check before citing.
- Undecided: which dataset first, joint-mapping layer (33 / 17 -> dataset skeleton), metrics (MPJPE, joint-angle RMSE, jitter). MoveNet is 2D only, so 3D MPJPE applies to MediaPipe alone. The code has no batch video-to-CSV path.

**How to apply:** point out the recommendation conflict when dataset work starts; download nothing unless asked. Related: [[kinematic-model-proposal]], [[candidate-pose-models]].
