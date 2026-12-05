"""
lib/learning/metrics.py

How well per-frame label probabilities match the labels of a dataset (lib/learning/train.py),
over the frames that count (not padding):

    evaluate  per label precision, recall and F1 at a threshold, and their mean (macro);
              per level of the tree (exercise, variant, phase), the share of frames whose most
              likely label of that level is one of their labels there, and the confusion of them
    text      the same, as lines for the Train tab

A level counts only the frames that have a label at that level. Only numpy here.
"""

import numpy as np

import constants as C


def evaluate(true, prob, nodes, threshold: float = C.TRAIN_THRESHOLD) -> dict:
    """true (n, L) 0/1 and prob (n, L) of n frames; nodes: the L labels, as lists of levels."""
    true = np.asarray(true, bool)
    pred = np.asarray(prob) >= threshold
    names = [" > ".join(n) for n in nodes]
    per = {}
    for k, name in enumerate(names):
        tp = int(np.sum(pred[:, k] & true[:, k]))
        fp = int(np.sum(pred[:, k] & ~true[:, k]))
        fn = int(np.sum(~pred[:, k] & true[:, k]))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "frames": int(true[:, k].sum())}
    present = [v["f1"] for v in per.values() if v["frames"]]
    levels = {}
    for depth in range(1, max(len(n) for n in nodes) + 1):
        cols = [k for k, n in enumerate(nodes) if len(n) == depth]
        rows = true[:, cols].any(axis=1)
        if not cols or not rows.any():
            continue
        t, q = true[rows][:, cols], np.asarray(prob)[rows][:, cols]
        top = q.argmax(axis=1)
        hit = t[np.arange(len(t)), top]
        truth = np.where(hit, top, t.argmax(axis=1))
        confusion = np.zeros((len(cols), len(cols)), int)
        np.add.at(confusion, (truth, top), 1)
        levels[str(depth)] = {"accuracy": float(hit.mean()), "frames": int(rows.sum()),
                              "labels": [names[k] for k in cols],
                              "confusion": confusion.tolist()}
    return {"threshold": threshold, "frames": int(len(true)),
            "macro_f1": float(np.mean(present)) if present else 0.0,
            "labels": per, "levels": levels}


def text(result: dict) -> list[str]:
    """Lines of an evaluate result: the levels, then each label, then the confusions."""
    lines = [f"frames {result['frames']}   macro F1 {result['macro_f1']:.3f}   "
             f"threshold {result['threshold']:g}", ""]
    for depth, level in result["levels"].items():
        lines.append(f"level {depth}: accuracy {level['accuracy']:.3f} "
                     f"over {level['frames']} frames")
    lines += ["", f"{'label':<40} {'P':>6} {'R':>6} {'F1':>6} {'frames':>8}"]
    for name, v in result["labels"].items():
        if v["frames"] or v["precision"]:
            lines.append(f"{name:<40} {v['precision']:6.3f} {v['recall']:6.3f} "
                         f"{v['f1']:6.3f} {v['frames']:8d}")
    for depth, level in result["levels"].items():
        short = [n.split(" > ")[-1][:10] for n in level["labels"]]
        lines += ["", f"level {depth} confusion (rows: true, columns: predicted)",
                  " " * 12 + "".join(f"{s:>11}" for s in short)]
        for s, row in zip(short, level["confusion"]):
            lines.append(f"{s:>12}" + "".join(f"{c:11d}" for c in row))
    return lines
