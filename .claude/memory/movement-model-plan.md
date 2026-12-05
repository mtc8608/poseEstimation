---
name: movement-model-plan
description: "Approved plan (2026-12-05): 1 s annotated windows of virtual subjects, a causal TCN/GRU or GCN in PyTorch, a Train tab and predictions on Replay"
metadata:
  type: project
---

Approved 2026-12-05; ledger entries in [[idea-ledger]]. Claude builds code and UI only; the user installs torch, sets every field, generates and trains. Later, not in this plan: rep counting from the predicted time series, sequence metrics (Edit, F1@k, boundary delay), Live use.

# Decisions made
- Samples are 1 s windows; each next one starts a random 0.5-1 s later. The take's own frames, not resampled: frame counts vary, padded. All windows of one generated movement are cut, then the next body is drawn, until the split's count is reached. Windows with a frame without a pose are dropped.
- Virtual subjects only: every movement on a body of `kinematics.draw_subject`, with the Generate card's noise; never the person's own model.
- Labels per frame, multi-hot over the nodes of the label tree (every prefix of a segment's label); overlaps give several labels; frames in no segment are `Nothing`. Labels follow the tempo warp (`_warped`), not the per-joint delay. Phase progress per frame, 0 to 1 over a segment, on its full-label node.
- Splits by take. Splicing: pieces are stretches of one movement type (`annotations.runs`, each label on its own, overlaps ignored) from takes of the same split, joined on one body, blended over a set time; blend frames carry both pieces' labels. Fields: Spliced % (50), pieces (4), blend s (0.2).
- Balanced classes (user, 2026-12-05), always on: a class is the movement type (level 1, `C.DATASET_CLASS_LEVEL`; Nothing is one). A window counts for every type on any of its frames, even partly. Each draw (and each splice piece) is for the type with the fewest windows in the split (ties random); a plain draw retargets one stretch of it plus window_s each side and keeps only windows holding it, stopping once it is ahead. Counts come out about even, not exact: on 6 takes, 300 windows gave 64-86 per type, Nothing highest. `index.csv` column `classes`, manifest `class_counts`. A split is balanced over its own types.
- Storage: one packed `<split>.npz` per split (padded, with `length`), `index.csv` a row per window, `manifest.json` with the node list.
- Model: PyTorch CUDA build (RTX 3050 6 GB here), installed by the user: `uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128`. Causal dilated TCN, optional GRU; option causal ST-GCN over the 18 points (`C.POINT_EDGES`). Sigmoid head per node + progress head. Loss BCE + lambda T-MSE + mu progress MSE.
- Train tab metrics: per-node P/R/F1 + macro, frame accuracy per level, confusion per level, loss curves during training.
- Replay: Predict with a trained model, chunks in 3 timeline lanes (exercise, variant, phase).

# Design
1. `kinematics`: `vary_movement` also returns `shown` (source time per frame); `retarget(with_times=True)` passes it on; `splice(model, pieces, blend_s)` joins corrected configurations, blending joint angles and the root.
2. `annotations`: `tree_nodes`, `frame_labels`, `runs`.
3. `dataset.py`: `TakeSource` with segments, `DatasetSpec` with window/step/splice fields, `build` as above; Dataset tab fields.
4. `lib/learning/` (only place importing torch): `features`, `networks`, `metrics`, `train` (worker job, writes `C.TRAINED_DIR/<name>/`), `predict` (worker job).
5. `interface/tabs/train_tab.py` ("Train", after Dataset).
6. Replay: Predict card, 3 lanes.
7. Rules `recording-csv.md` and `code-reuse.md`, docstrings.

# Status
Coded 2026-12-05, every step of the implementation order. Checked without torch: the dataset build (shapes, labels, tempo warp, splicing), the loading and scaling of a dataset's features for TCN and GCN, metrics, the hold, and the Train tab's widgets. Not yet run: everything that needs torch (networks, `train`, `predict`), the Replay Predict card, and the app as a whole. Next, once the user has installed torch (`uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128`): a 2-epoch train on a small dataset on cuda and on cpu, a predict on one take, then open the Dataset, Train and Replay tabs in the app. `trained/` is not in `.gitignore` (`/datasets/` is).
