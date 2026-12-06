"""
lib/learning/metrics.py

How well per-frame label probabilities match the labels of a dataset (lib/learning/train.py,
lib/learning/results.py), over the frames that count (not padding):

    decode           per frame, the label path down the tree that Replay shows: at each level
                     the most likely child of the label above, while it reaches its threshold
                     (lib/learning/predict.py uses it too)
    evaluate         per label precision, recall and F1 at its threshold, AUROC and AUPRC, and
                     their means (macro), overall and per level; per level of the tree
                     (exercise, variant, phase), the share of frames whose decoded label is one
                     of theirs, and the confusion of them
    epoch_scores     evaluate as one flat row, for the history of a training
    tune_thresholds  a threshold per label, chosen on a split by a rule (C.TRAIN_THRESHOLD_RULES)
    curves           ROC and precision-recall curve of each label
    calibration      reliability curve of a label; ece its expected calibration error
    bootstrap        intervals of the per-label, macro and micro values, resampling whole windows
    progress_error   mean absolute error of the predicted phase progress, per label

A level counts only the frames that have a label at that level. scikit-learn is imported inside
the functions that use it, so that importing this module does not need it; the bootstrap is
numpy only (scikit-learn per resample would take tens of minutes).
"""

import warnings

import numpy as np

import constants as C


# ----------------------------------------------------------------------------
# The tree of labels
# ----------------------------------------------------------------------------
def names_of(nodes) -> list[str]:
    return [" > ".join(n) for n in nodes]


def level_columns(nodes) -> dict[int, list[int]]:
    """depth (1..) -> the columns of the labels of that level, in their order."""
    out = {}
    for k, n in enumerate(nodes):
        out.setdefault(len(n), []).append(k)
    return dict(sorted(out.items()))


def parent_columns(nodes) -> np.ndarray:
    """The column of each label's parent, -1 for level 1 (or a parent that is no label)."""
    index = {tuple(n): k for k, n in enumerate(nodes)}
    return np.array([index.get(tuple(n[:-1]), -1) if len(n) > 1 else -1 for n in nodes])


def _per_label(thresholds, labels: int) -> np.ndarray:
    if np.ndim(thresholds) == 0:
        return np.full(labels, float(thresholds))
    return np.asarray(thresholds, float)


def decode(prob, nodes, thresholds) -> np.ndarray:
    """
    (n, depth) of the column chosen at each level for n frames (prob (n, L)), -1 where the path
    has stopped: at level 1 the most likely label, then the most likely child of the label
    above, as long as its probability reaches its own threshold (a float: one for all). Ties go
    to the first column.
    """
    prob = np.asarray(prob, float)
    n, labels = prob.shape
    thr = _per_label(thresholds, labels)
    parents = parent_columns(nodes)
    levels = level_columns(nodes)
    depth = max(levels) if levels else 0
    out = np.full((n, depth), -1, int)
    current = np.full(n, -1, int)          # the column chosen at the level above
    alive = np.ones(n, bool)
    rows = np.arange(n)
    for d in range(1, depth + 1):
        cols = np.asarray(levels.get(d, []), int)
        if not len(cols):
            break
        under = parents[cols][None, :] == current[:, None]
        q = np.where(under, prob[:, cols], -np.inf)
        best = cols[q.argmax(axis=1)]
        ok = alive & under.any(axis=1) & (prob[rows, best] >= thr[best])
        out[ok, d - 1] = best[ok]
        current = np.where(ok, best, -1)
        alive = ok
    return out


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
def _both(t) -> bool:
    return 0 < int(np.sum(t)) < len(t)


def _ranks(t, p):
    """(AUROC, AUPRC) of one label, None where it has no positives or no negatives."""
    if not _both(t):
        return None, None
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(roc_auc_score(t, p)), float(average_precision_score(t, p))


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def evaluate(true, prob, nodes, thresholds=C.TRAIN_THRESHOLD) -> dict:
    """
    true (n, L) 0/1 and prob (n, L) of n frames; nodes: the L labels, as lists of levels;
    thresholds: one per label, or one for all.
    """
    true = np.asarray(true, bool)
    prob = np.asarray(prob)
    thr = _per_label(thresholds, true.shape[1])
    pred = prob >= thr
    names = names_of(nodes)
    per = {}
    for k, name in enumerate(names):
        tp = int(np.sum(pred[:, k] & true[:, k]))
        fp = int(np.sum(pred[:, k] & ~true[:, k]))
        fn = int(np.sum(~pred[:, k] & true[:, k]))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        auroc, auprc = _ranks(true[:, k], prob[:, k])
        per[name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "auroc": auroc, "auprc": auprc, "threshold": float(thr[k]),
                     "frames": int(true[:, k].sum())}

    def macro(cols):
        present = [per[names[k]] for k in cols if per[names[k]]["frames"]]
        return {"macro_f1": float(np.mean([v["f1"] for v in present])) if present else 0.0,
                "macro_auroc": _mean(v["auroc"] for v in present),
                "macro_auprc": _mean(v["auprc"] for v in present)}

    decoded = decode(prob, nodes, thr)
    levels = {}
    for depth, cols in level_columns(nodes).items():
        rows = true[:, cols].any(axis=1)
        entry = {"labels": [names[k] for k in cols], **macro(cols), "frames": int(rows.sum())}
        if rows.any():
            t = true[rows][:, cols]
            position = {c: i for i, c in enumerate(cols)}
            chosen = np.array([position.get(c, -1) for c in decoded[rows, depth - 1]])
            none = len(cols)
            hit = (chosen >= 0) & t[np.arange(len(t)), np.maximum(chosen, 0)]
            truth = np.where(hit, chosen, t.argmax(axis=1))
            confusion = np.zeros((len(cols), len(cols) + 1), int)
            np.add.at(confusion, (truth, np.where(chosen >= 0, chosen, none)), 1)
            entry.update(accuracy=float(hit.mean()), confusion=confusion.tolist())
        levels[str(depth)] = entry
    return {"thresholds": thr.tolist(), "frames": int(len(true)), **macro(range(len(names))),
            "labels": per, "levels": levels}


def epoch_scores(true, prob, nodes, thresholds) -> dict:
    """evaluate as one flat row: macro_f1, macro_auroc, macro_auprc; the same per level as
    level<d>_...; and auprc:<label name> per label (None where it cannot be had)."""
    result = evaluate(true, prob, nodes, thresholds)
    row = {key: result[key] for key in ("macro_f1", "macro_auroc", "macro_auprc")}
    for depth, level in result["levels"].items():
        for key in ("macro_f1", "macro_auroc", "macro_auprc"):
            row[f"level{depth}_{key}"] = level[key]
        if "accuracy" in level:
            row[f"level{depth}_accuracy"] = level["accuracy"]
    for name, v in result["labels"].items():
        row[f"auprc:{name}"] = v["auprc"]
    return row


# ----------------------------------------------------------------------------
# Thresholds
# ----------------------------------------------------------------------------
def _threshold(t, p, rule: str, min_precision: float, fixed: float) -> float:
    from sklearn.metrics import precision_recall_curve, roc_curve
    if rule == "youden":
        fpr, tpr, cut = roc_curve(t, p)
        finite = np.isfinite(cut)
        return float(cut[finite][np.argmax((tpr - fpr)[finite])])
    precision, recall, cut = precision_recall_curve(t, p)
    precision, recall = precision[:-1], recall[:-1]          # aligned with cut
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    if rule == "balanced":
        return float(cut[np.argmin(np.abs(precision - recall))])
    if rule == "recall":
        enough = precision >= min_precision
        if enough.any():
            return float(cut[np.flatnonzero(enough)[np.argmax(recall[enough])]])
    return float(cut[np.argmax(f1)])        # f1, and recall when no threshold is precise enough


def tune_thresholds(true, prob, rule: str = C.TRAIN_THRESHOLD_RULE,
                    min_precision: float = C.TRAIN_MIN_PRECISION,
                    fixed: float = C.TRAIN_THRESHOLD) -> np.ndarray:
    """
    A threshold per label of true and prob (n, L), by rule (C.TRAIN_THRESHOLD_RULES): f1 the
    one of the highest F1; balanced where precision and recall are closest; youden the highest
    true minus false positive rate; recall the highest recall with precision at least
    min_precision (else as f1); fixed: fixed. A label without positives or negatives: fixed.
    """
    true = np.asarray(true, bool)
    prob = np.asarray(prob, float)
    out = np.full(true.shape[1], float(fixed))
    if rule == "fixed":
        return out
    for k in range(true.shape[1]):
        if _both(true[:, k]):
            out[k] = _threshold(true[:, k], prob[:, k], rule, min_precision, fixed)
    return out


# ----------------------------------------------------------------------------
# Curves
# ----------------------------------------------------------------------------
def curves(true, prob) -> list[dict | None]:
    """Per label {fpr, tpr, precision, recall, auroc, auprc}, None for a label without
    positives or negatives."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    true = np.asarray(true, bool)
    out = []
    for k in range(true.shape[1]):
        t, p = true[:, k], np.asarray(prob)[:, k]
        if not _both(t):
            out.append(None)
            continue
        fpr, tpr, _ = roc_curve(t, p)
        precision, recall, _ = precision_recall_curve(t, p)
        auroc, auprc = _ranks(t, p)
        out.append({"fpr": fpr, "tpr": tpr, "precision": precision, "recall": recall,
                    "auroc": auroc, "auprc": auprc})
    return out


def calibration(t, p, bins: int = C.RESULTS_CALIBRATION_BINS):
    """(mean predicted, share positive) per uniform bin that has frames, of one label."""
    from sklearn.calibration import calibration_curve
    share, mean = calibration_curve(np.asarray(t, bool), np.asarray(p, float), n_bins=bins,
                                    strategy="uniform")
    return mean, share


def ece(t, p, bins: int = C.RESULTS_CALIBRATION_BINS) -> float:
    """Expected calibration error of one label, over quantile bins (none empty, as classes
    are rare)."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    edges = np.unique(np.percentile(p, np.linspace(0, 100, bins + 1)))
    if len(edges) < 2:
        return float(abs(t.mean() - p.mean()))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    total = 0.0
    for b in range(len(edges) - 1):
        inside = which == b
        if inside.any():
            total += inside.mean() * abs(t[inside].mean() - p[inside].mean())
    return float(total)


def progress_error(true_p, pred_p) -> tuple[np.ndarray, np.ndarray]:
    """(mean absolute error, frames) per label over the frames that have a true progress
    (true_p NaN elsewhere); NaN for a label without any."""
    true_p, pred_p = np.asarray(true_p, float), np.asarray(pred_p, float)
    has = np.isfinite(true_p)
    frames = has.sum(axis=0)
    err = np.where(has, np.abs(pred_p - np.nan_to_num(true_p)), 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(frames > 0, err / np.maximum(frames, 1), np.nan), frames


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------
def _auc_ap(tp, fp):
    """(AUROC, AP) per row of cumulative true and false positive counts (B, steps), from the
    highest score down, NaN for a row without positives or without negatives. With one step
    per distinct score they equal scikit-learn's (with sample_weight)."""
    pos, neg = tp[:, -1:], fp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr, fpr = tp / pos, fp / neg
        x = np.concatenate([np.zeros_like(fpr[:, :1]), fpr], axis=1)
        y = np.concatenate([np.zeros_like(tpr[:, :1]), tpr], axis=1)
        auroc = np.sum(np.diff(x, axis=1) * (y[:, 1:] + y[:, :-1]) / 2, axis=1)
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-300), 0.0)
        ap = np.sum(np.diff(y, axis=1) * precision, axis=1)
    bad = (pos[:, 0] <= 0) | (neg[:, 0] <= 0)
    return np.where(bad, np.nan, auroc), np.where(bad, np.nan, ap)


class _WindowTable:
    """
    The positive and negative frames of each window per score bin (quantile bins of the
    scores, highest first). All frames of a window weigh the same in a resample, so the counts
    of many resamples at once are one matrix product, (B, windows) @ (windows, bins), and their
    AUROC and AP then need cumulative sums over the bins only. Scores in one bin count as tied,
    which moves AUROC and AP by about 1 / bins at most.
    """

    def __init__(self, t, p, window, windows: int, bins: int = C.RESULTS_BOOTSTRAP_BINS):
        p = np.asarray(p, float)
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
        rank = len(edges) - np.searchsorted(edges, p, side="right")    # 0: the highest scores
        steps = len(edges) + 1
        cell = window * steps + rank
        size = windows * steps
        t = np.asarray(t, bool)
        self.pos = np.bincount(cell, weights=t, minlength=size).reshape(windows, steps)
        self.neg = np.bincount(cell, weights=~t, minlength=size).reshape(windows, steps)

    def scores(self, counts):
        """(AUROC, AP) per resample, counts (B, windows) the times each window was drawn."""
        return _auc_ap(np.cumsum(counts @ self.pos, axis=1),
                       np.cumsum(counts @ self.neg, axis=1))


def _counts(tp, fp, fn):
    """precision, recall, F1 with 0 where undefined (as zero_division=0)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f


def _point(true, prob, thr, k=None) -> dict:
    """The values of one label (k), or the micro values (k None), on all frames."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    t = true if k is None else true[:, k]
    p = prob if k is None else prob[:, k]
    pred = p >= (thr if k is None else thr[k])
    tp, fp, fn = (np.sum(pred & t), np.sum(pred & ~t), np.sum(~pred & t))
    precision, recall, f1 = _counts(np.float64(tp), np.float64(fp), np.float64(fn))
    if k is None:
        ok = 0 < t.sum() < t.size
        auroc = float(roc_auc_score(t, p, average="micro")) if ok else None
        auprc = float(average_precision_score(t, p, average="micro")) if ok else None
    else:
        auroc, auprc = _ranks(t, p)
    return {"auroc": auroc, "auprc": auprc, "f1": float(f1), "precision": float(precision),
            "recall": float(recall), "support": int(t.sum())}


METRICS = ("auroc", "auprc", "f1", "precision", "recall")


def bootstrap(true, prob, window, thresholds, names, n: int = C.RESULTS_BOOTSTRAP,
              ci: float = C.RESULTS_CI, seed: int = C.RESULTS_SEED):
    """
    Generator of (fraction done, text) that returns {"labels": [row per label], "macro": row,
    "micro": row}. true and prob (frames, L) of the labels in question, window (frames,) the
    window of each frame: resamples draw whole windows with replacement, so a frame counts as
    often as its window was drawn. A row has each of METRICS as its value on all frames and
    <metric>_lo, <metric>_hi, the central ci share of the resampled values (None where there
    are none), and support (positive frames); a label row also its name. The resampled AUROC
    and AUPRC treat scores in one of C.RESULTS_BOOTSTRAP_BINS quantile bins as tied
    (_WindowTable); the values on all frames are exact.
    """
    true = np.asarray(true, bool)
    prob = np.asarray(prob, float)
    thr = _per_label(thresholds, true.shape[1])
    _, window = np.unique(np.asarray(window), return_inverse=True)
    windows, labels = int(window.max()) + 1, true.shape[1]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(windows, np.full(windows, 1 / windows), size=n).astype(float)
    per = {m: np.full((n, labels), np.nan) for m in METRICS}
    micro = {}
    for k in range(labels):
        table = _WindowTable(true[:, k], prob[:, k], window, windows)
        per["auroc"][:, k], per["auprc"][:, k] = table.scores(counts)
        yield (k + 1) / (labels + 1), f"Label {k + 1} / {labels}"
    table = _WindowTable(true.ravel(), prob.ravel(), np.repeat(window, labels), windows)
    micro["auroc"], micro["auprc"] = table.scores(counts)

    pred = prob >= thr                  # the hits of each window, then of each resample
    tp, fp, fn = (counts @ np.stack([np.bincount(window, weights=h[:, k], minlength=windows)
                                     for k in range(labels)], axis=1)
                  for h in (true & pred, ~true & pred, true & ~pred))     # (n, labels)
    per["precision"], per["recall"], per["f1"] = _counts(tp, fp, fn)
    micro["precision"], micro["recall"], micro["f1"] = _counts(tp.sum(1), fp.sum(1),
                                                               fn.sum(1))
    yield 1.0, "Intervals"

    low, high = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2

    def interval(values):
        values = values[np.isfinite(values)]
        if not len(values):
            return None, None
        return float(np.percentile(values, low)), float(np.percentile(values, high))

    def row(point, samples):
        out = dict(point)
        for m in METRICS:
            out[f"{m}_lo"], out[f"{m}_hi"] = interval(samples[m])
        return out

    label_rows = []
    for k, name in enumerate(names):
        label_rows.append({"name": name, **row(_point(true, prob, thr, k),
                                               {m: per[m][:, k] for m in METRICS})})
    present = true.any(axis=0)          # the macro values are means over the labels that occur
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # a resample with none valid
        macro_samples = {m: np.nanmean(per[m][:, present], axis=1) for m in METRICS}
    macro_point = {m: _mean(r[m] for r, ok in zip(label_rows, present) if ok) for m in METRICS}
    macro_point["support"] = int(true.sum())
    return {"labels": label_rows, "macro": row(macro_point, macro_samples),
            "micro": row(_point(true, prob, thr), micro)}
