---
name: open-datasets-shortlist
description: "Ground-truth dataset shortlist for scoring the pose models: its recommendation conflicts with its own criterion, nothing decided"
metadata:
  type: reference
---

Shortlist: `artifacts/posesandbox-open-datasets.md` (2026-11-29). Nothing is decided. Problems in it:

- It recommends AIST++ and UI-PRMD, but UI-PRMD has no RGB to run models on, and its own caveat allows accuracy claims only from UI-PRMD Vicon, Human3.6M or HumanEva, which excludes AIST++.
- Unverified suspicion: KIMORE's arXiv 2407.00521 may be another dataset's paper.
- It predates YOLO and the 18-point skeleton: its mapping layer assumes 33 and 17 joints. 3D MPJPE applies to MediaPipe only.
- The code has no batch video-to-CSV path.

**How to apply:** raise the conflict when dataset work starts; download nothing unless asked.
