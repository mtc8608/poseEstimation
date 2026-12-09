---
name: open-datasets-shortlist
description: "Ground-truth dataset shortlist for scoring the pose models: its recommendation conflicts with its own criterion, nothing decided"
metadata:
  type: reference
---

Shortlist: `artifacts/posesandbox-open-datasets.md` (2026-11-29). Nothing is decided. Problems in it:

- It recommends AIST++ and UI-PRMD, but UI-PRMD has no RGB to run models on, and its own caveat allows accuracy claims only from UI-PRMD Vicon, Human3.6M or HumanEva, which excludes AIST++.
- KIMORE's paper is Capecci et al., IEEE TNSRE 27(7), 2019, DOI 10.1109/TNSRE.2019.2923060; the PDF in `artifacts/papers/datasets-and-form-assessment/` is that paper (checked 2026-12-05). The arXiv id 2407.00521 the shortlist gives for it was not checked and may be another paper's.
- It predates YOLO and the 18-point skeleton: its mapping layer assumes 33 and 17 joints. 3D MPJPE applies to MediaPipe only.
- The code has no batch video-to-CSV path.

**How to apply:** raise the conflict when dataset work starts; download nothing unless asked.
