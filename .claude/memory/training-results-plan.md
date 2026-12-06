---
name: training-results-plan
description: "Coded, user check pending (2026-12-06): richer per-epoch training feedback, saved predictions, tuned per-label thresholds, a Results popup per model in its own process, Replay using the tuned thresholds"
metadata:
  type: project
---

Approved 2026-12-06, after [[network-config-plan]] and [[movement-model-plan]]. It is modelled on ECG_Classifier_V2
(`/home/cabsman/Documents/projects/ECG_Classifier_V2`: models_vis.py, the Keras training.log, per_class_auprc.csv,
hdf5/HDF5API.save_run).

## Context
Today a training shows only total train and validation loss per epoch, and a trained model's results are a text dump
of P/R/F1 at a fixed 0.5 threshold. The ECG project logs much more each epoch, saves the raw predictions, tunes
thresholds per class, and draws ROC/PR, calibration, bootstrap intervals, confusions and a sorted heatmap. This plan
brings that here, fitted to our per-frame, 62-label, 3-level outputs (7 exercises, 17 variants, 38 phases in
dataset_003), and lets Replay's Predict card use the tuned thresholds.

## Starting point
The user's network-config work ([[network-config-plan]]) is in place: five kinds (TCN, TCN + GRU, ST-GCN, Bone GCN,
Two-stream GCN), one Network-card tab each (`net_config`, `C.MODEL_NET_DEFAULTS`), `TrainSpec.net`, `config.json`
`"net"`, the tabs stored in settings.json. `predict._path` decodes top-down through the tree. This plan changes none
of the network tabs, `net_config`, `networks.py` or settings.py; every kind outputs logits and progress per frame and
label, so the results work for all five.

## Decisions (all made with the user, 2026-12-06)
- Both parts: richer feedback during training, and a Results popup per trained model.
- Per epoch: the loss parts (label, smoothing, progress) for train and validation; validation macro F1, AUROC and
  AUPRC (overall and per level); every label's validation AUPRC; the learning rate; the epoch's seconds.
- The kept epoch stays the one with the least validation loss.
- Thresholds are tuned per label on Validation and applied frozen to Test. The rule is chosen on the Training card:
  max F1 (default), balanced (P = R), Youden, recall at a minimum precision (0.6), fixed (0.5). The Results popup can
  recompute with another rule from the saved predictions.
- Results: ROC/PR grid with a micro/macro panel; calibration with ECE; bootstrap intervals resampling **windows**
  (1000, 95 %) with a performance-vs-prevalence plot; per-label 2x2 confusions and per-level confusion heatmaps; a
  plotHeatMap-style timeline of all windows' frames sorted by true labels; progress MAE with a scatter.
- scikit-learn is added (the user installs it), imported lazily so the app starts without it.
- 62 labels: a Level picker (exercise / variant / phase) and a parent filter choose the labels of every page. The
  training window's per-label panel shows level 1, with each level's macro AUPRC as a bold line.
- The bootstrap runs in the Results popup, on demand per view, with a progress bar, cached in the model's folder.
- Train tab: the metrics text area goes; each trained-model row gets a Results button opening the popup (the
  information comes as a popup). There is one popup per model (a second click raises it); the finished training
  window gets a Results button.
- Popup: page buttons (Summary, History, ROC/PR, Calibration, Confusion, Prevalence, Timeline, Progress),
  Level/parent picker, Validation/Test switch, threshold rule. Pages are redrawn to the window size.
- Each popup has **its own drawing process** like PlotWindow / plot_process.serve, not the shared worker (it runs one
  job at a time behind a modal window, so non-modal popups would collide).
- Files: predictions.npz, history.csv, metrics.json, a results/ cache. `/trained/` goes into .gitignore. Older
  models (model_005) are not handled; the user deletes it.
- Replay's Predict card uses the model's tuned per-label thresholds by default, the Threshold box a fixed override.
- Per-level accuracy and confusion use **the same top-down decoding as Replay**, with the tuned per-node thresholds
  and a "none" column. The per-label metrics stay per label.

## Design

### constants.py, region "Movement learning"
- `TRAIN_THRESHOLD_RULES` (f1, balanced, youden, recall, fixed -> names), `TRAIN_THRESHOLD_RULE = "f1"`,
  `TRAIN_MIN_PRECISION = 0.6`; `TRAIN_THRESHOLD = 0.5` is the fixed rule's value.
- `TRAIN_PLOT_PX` grows to three panels; `TRAIN_PLOT_COLOURS` gains the loss parts and metrics.
- `RESULTS_DIR_NAME = "results"`, `RESULTS_BOOTSTRAP = 1000`, `RESULTS_CI = 0.95`, `RESULTS_SEED = 0`,
  `RESULTS_CALIBRATION_BINS = 10`, `RESULTS_PAGES`, `RESULTS_SIZE_PX`, `RESULTS_LEVEL_NAMES`.

### lib/learning/metrics.py (numpy; sklearn imported inside the functions)
- `decode(prob, nodes, thresholds) -> (n, depth) int`: per frame the node chosen at each level or -1; today's
  `predict._path` logic, vectorised and moved here; `predict` uses it and `_path` goes.
- `evaluate(true, prob, nodes, thresholds)`: per-label thresholds (a float still accepted); per label P/R/F1 plus
  `auroc`/`auprc`, macro per level; per level, accuracy and confusion from `decode` with a "none" column.
- `tune_thresholds(true, prob, rule, min_precision, fixed)`: ports calculateMetrics' modes; a label without
  positives or negatives gets `fixed`.
- `epoch_scores(true, prob, nodes, thresholds)`: macro F1/AUROC/AUPRC overall and per level, AUPRC per label.
- `curves(true, prob)` (sklearn ROC/PR), `ece(true, prob, bins)` (quantile bins, from computeECE).
- `bootstrap(true, prob, window, thresholds, n, ci, seed)`: generator with progress; per-label and macro/micro rows
  (point, lo, hi for AUROC, AUPRC, F1, P, R; support). Window resampling = integer frame weights; AUROC and AP
  weighted on a once-per-label sort with cumulative sums (sklearn per resample would take tens of minutes); checked
  against sklearn's `sample_weight`.
- `progress_error(true_p, pred_p, valid)`: MAE per label. `text()` is removed.

### lib/learning/train.py
- `TrainSpec` gains `threshold_rule`, `min_precision`, `fixed_threshold`; `check` validates them.
- `_split_loss` becomes `_validate`: one pass giving the loss parts, probabilities and progress; training sums the
  parts too.
- Epoch row: `train_label/smooth/progress`, `validation_*`, the `epoch_scores` values (thresholds tuned on that
  epoch's validation), `lr`, `seconds`; appended to `history.csv` in the partial folder each epoch, and yielded.
- End: kept weights; Validation and Test through `_run`; thresholds tuned on Validation; `evaluate` at the frozen
  thresholds. `predictions.npz` (compressed): per split `prob`, `progress` (float16), `labels`, `progress_true`,
  `valid`, `length`. `config.json` gains `thresholds: {rule, min_precision, fixed, values}`.

### lib/learning/results.py (new; no Tk, no matplotlib)
- `Run.load(model_dir)`, `Run.labels(level, parent)`, `Run.thresholds(rule, min_precision, fixed)`.
- `bootstrap(view, split, rule)`: generator with progress; cache `results/bootstrap_<split>_<level>_<parent>_<rule>.json`,
  the only thing written into a model folder after training.

### interface/processes/results_process.py (new; Agg Figures, no pyplot, no Tk)
- A figure function per page: summary (the network facts that `_show_metrics` gave: kind, receptive frames,
  inputs, `net_config.changes`, epochs, best epoch, device, dataset; then thresholds and the bootstrap table),
  history, rocpr, calibration, confusion, prevalence, timeline, progress.
- `serve(conn)` like plot_process.serve, with progress messages during a bootstrap.

### interface/components/results_window.py (new)
- `ResultsWindow(parent, model_dir)`: non-modal; toolbar as decided; spawns `results_process:serve`, polls and drops
  it as `PlotWindow._plots/_poll/_drop` do; redraws on `<Configure>`, debounced. `open_results(parent, model_dir)`
  keeps one per model.

### interface/tabs/train_tab.py
- The bottom Text, `_show_metrics`, `model_facts` and the `metrics` import go; rows get Results and Delete.
- Training card: threshold rule radios, Min. precision and Fixed fields (not stored in settings.json).
- `TrainWindow`: three panels (losses with parts dashed; validation macro F1/AUROC/AUPRC; level-1 per-label AUPRC with
  bold per-level macro lines and the kept epoch); status line with lr and seconds; Results button when done.

### lib/learning/predict.py and interface/tabs/replay_tab.py
- `predict(..., threshold=None)`: None = the model's tuned per-node thresholds, a float = fixed; paths from
  `metrics.decode`.
- Predict card: a "Tuned" tick, on by default, disables the Threshold box.

### Other files
- requirements.txt (scikit-learn), .gitignore (`/trained/`), rules recording-csv.md and code-reuse.md (keep the
  user's movement-models line, add `results`, the results process loop, the Results window, shared
  `metrics.decode`), a note in [[network-config-plan]] that the network description moved to the popup, docstrings.

## Implementation order
1. metrics.py with scratchpad checks (decode vs `_path`, weighted AUROC/AP vs sklearn, rules, bootstrap timing).
2. train.py and constants. 3. TrainWindow panels and Training card fields. 4. results.py, results_process.py.
5. results_window.py, the Results buttons, text area removed. 6. predict.py and the Replay Tuned tick.
7. requirements, .gitignore, rules, docstrings, memory status.

## Verification
Checks in the scratchpad as above; a 2-epoch cuda training per kind (all five) and one on cpu (history.csv,
predictions.npz, thresholds); every page rendered to PNG for level 1 and level 3 with a parent on both splits;
Predict on one take with Tuned on and off; the user checks the GUI.

# Status
Approved 2026-12-06; all seven steps coded 2026-12-06; the user's check of the app is pending.
- scikit-learn 1.9.1 is installed in .venv and pinned in requirements.txt. `/trained/` was already in .gitignore.
- Bootstrap deviation (chosen by the user): a binned window table (`metrics._WindowTable`, C.RESULTS_BOOTSTRAP_BINS
  quantile bins of the score, per-window counts), so 1000 resamples are one matrix product each. It runs in about
  8 s instead of 414 s for the exact weighted version, and differs from it by at most 0.0004.
- Results window toolbar: the model's own rule is marked "(model's)" in the rule box instead of a hint label,
  which made the row too wide on a scaled screen.
- Checked by script: decode equals the old `predict._path`; all five kinds trained 2 epochs; every page drawn;
  the window opens, redraws on level/parent/page/resize, computes and caches intervals, marks a bad box and
  ends its process on close; Predict on one take with Tuned and with a fixed threshold.
- Found: dataset_003's Test split holds only Squat and Nothing, so 5 exercises have no Test frames.
