---
name: idea-ledger
description: "Verdicts of brainstorms: adopted, parked and rejected ideas, so they are not re-litigated"
metadata:
  type: project
---

# Adopted

- **Movement datasets of 1 s windows from virtual subjects (2026-12-05)**
  Context: takes now carry annotated segments (Annotate tab); the Dataset tab labelled whole takes by their note. Literature read in `artifacts/papers/` (now by theme: `action-segmentation/`, `action-recognition/`, `rep-counting/`, `datasets-and-form-assessment/`).
  Verdict:
  - Samples are 1 s windows; each next window starts a random 0.5-1 s later (overlap at most 0.5 s).
  - Virtual subjects only: a new body (`draw_subject`) with movement noise for every sample, never the person's own model.
  - Labels per frame, multi-hot over the nodes of `labels.json` (a frame in Squat>ArmsBar>Eccentric has all three nodes set); overlapping segments give several labels; frames in no segment count as Nothing.
  - Labels follow the tempo warp of `vary_movement`; per-joint delay is noise, not followed.
  - A phase progress value per frame: 0 at a phase segment's first frame, 1 at its last.
  - Windows with a frame without a pose are dropped.
  - Splits by take, as now.
  - Generation: whole takes on new bodies with noise, plus splicing (annotated pieces from different takes of the same split, joined in random order and blended in joint space on one body). No arm/leg composing, no rep tiling.
  - The user sets every choice up: the code exposes them as tab fields with defaults; Claude builds code and UI only.
  Next: [[movement-model-plan]] (approved 2026-12-05).

- **Causal TCN first, GCN as ablation (2026-12-05)**
  Context: the user asked whether a graph NN fits movement detection on the kinematics.
  Verdict: at this data scale a GCN gives modest, inconsistent gains (MS-GCN: +1-5 F1, significant on 2 of 5 sets; Rehab-Pile ranks ST-GCN last; DeST: the temporal model matters more than the graph). First model: per-frame vector (joint angles as sin/cos, mid-hip-relative positions, velocities) into a causal dilated TCN (+ optional GRU), multi-label heads over the label tree, a progress head, CE + T-MSE smoothing loss, then a confidence hold and a phase-order mask (Setup>Eccentric>[Isometric]>Concentric, resets per rep). Ablation: causal ST-GCN on the MuJoCo body tree with per-joint temporal weights. Metrics: frame accuracy, Edit, F1@{10,25,50}, rep-count MAE/OBO, boundary delay in frames. Going causal costs segment F1 far more than accuracy (MS-GCN PKU 51.6 to 24.8); post-processing recovers most (OnlineTAS).
  Next: same plan, [[movement-model-plan]].

# Parked

# Rejected
