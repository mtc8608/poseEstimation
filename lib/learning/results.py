"""
lib/learning/results.py

What the Results window (interface/components/results_window.py) shows of a trained model,
read from its folder (lib/learning/train.py writes it), without torch, Tk or matplotlib:

    Run        a trained model's config, history and saved predictions, with the label tree
    View       which labels and split a page is about, and the threshold rule
    bootstrap  the intervals of a view (metrics.bootstrap), kept in the model's results/ folder

A view is a level of the tree (1 exercise, 2 variant, 3 phase) and, below level 1, optionally
one label of the level above (a parent): its labels are those of that level under it. The
thresholds are the model's own when the view asks for its rule, else tuned on the Validation
predictions by the view's rule. The results/ folder is the only thing written into a model's
folder after training, and only here.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import read_json, write_json
from lib.learning import metrics
from lib.learning.train import CONFIG, HISTORY, PREDICTIONS


@dataclass(frozen=True)
class View:
    level: int = 1
    parent: str = ""               # name of a label of the level above, "" for all
    split: str = "test"
    rule: str = C.TRAIN_THRESHOLD_RULE
    min_precision: float = C.TRAIN_MIN_PRECISION
    fixed: float = C.TRAIN_THRESHOLD


def _number(text: str):
    if text in ("", "None"):
        return None
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parents_of(nodes, level: int) -> list[str]:
    """The labels of the level above that have labels at level (none for level 1)."""
    if level <= 1:
        return []
    return sorted({" > ".join(n[:-1]) for n in nodes if len(n) == level})


@dataclass(frozen=True)
class Outline:
    """What the Results window's choices need, read without the predictions themselves."""
    name: str
    depth: int                      # levels of the tree
    parents: dict                   # level -> parents_of
    splits: list                    # of "validation", "test" that have predictions
    thresholds: dict                # the model's own: rule, min_precision, fixed, values


def outline(folder: Path) -> Outline:
    """The Outline of a trained model. OSError or ValueError if its files cannot be read."""
    folder = Path(folder)
    config = read_json(folder / CONFIG)
    nodes = [tuple(n) for n in config["nodes"]]
    depth = max(len(n) for n in nodes)
    with np.load(folder / PREDICTIONS) as a:          # reads its list of arrays only
        splits = [s for s in ("validation", "test") if f"{s}_valid" in a.files]
    return Outline(folder.name, depth, {d: parents_of(nodes, d) for d in range(1, depth + 1)},
                   splits, config.get("thresholds", {}))


class Run:
    """A trained model as the Results window needs it. splits: split -> dict of labels (F, L)
    bool, prob, progress, progress_true (F, L) float, window (F,) int, over the frames that
    count."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.config = read_json(self.folder / CONFIG)
        self.nodes = [tuple(n) for n in self.config["nodes"]]
        self.names = metrics.names_of(self.nodes)
        self.levels = metrics.level_columns(self.nodes)
        try:
            with open(self.folder / HISTORY, newline="") as f:
                self.history = [{k: _number(v) for k, v in row.items()}
                                for row in csv.DictReader(f)]
        except FileNotFoundError:
            self.history = []
        self.splits = {}
        with np.load(self.folder / PREDICTIONS) as a:
            for split in ("validation", "test"):
                if f"{split}_valid" not in a.files:
                    continue
                valid = a[f"{split}_valid"]
                part = {key: a[f"{split}_{key}"][valid].astype(
                            bool if key == "labels" else np.float32)
                        for key in ("labels", "prob", "progress", "progress_true")}
                part["window"] = np.nonzero(valid)[0]
                self.splits[split] = part
        self._thresholds = {}

    # -- the tree ---------------------------------------------------------
    def parents(self, level: int) -> list[str]:
        return parents_of(self.nodes, level)

    def columns(self, view: View) -> list[int]:
        """The columns of the labels of a view."""
        cols = self.levels.get(view.level, [])
        if view.parent:
            cols = [k for k in cols if " > ".join(self.nodes[k][:-1]) == view.parent]
        return cols

    # -- thresholds -------------------------------------------------------
    def thresholds(self, view: View) -> np.ndarray:
        """A threshold per label (all labels) by the view's rule."""
        saved = self.config.get("thresholds", {})
        key = (view.rule, view.min_precision, view.fixed)
        if key == (saved.get("rule"), saved.get("min_precision"), saved.get("fixed")):
            return np.asarray(saved["values"], float)
        if key not in self._thresholds:
            v = self.splits.get("validation")
            self._thresholds[key] = (
                metrics.tune_thresholds(v["labels"], v["prob"], *key) if v is not None
                else np.full(len(self.nodes), view.fixed))
        return self._thresholds[key]

    def is_saved_rule(self, view: View) -> bool:
        saved = self.config.get("thresholds", {})
        return (view.rule, view.min_precision, view.fixed) == (
            saved.get("rule"), saved.get("min_precision"), saved.get("fixed"))


def _cache_path(run: Run, view: View) -> Path:
    parent = re.sub(r"[^A-Za-z0-9]+", "-", view.parent).strip("-") or "all"
    rule = {"recall": f"recall{view.min_precision:g}", "fixed": f"fixed{view.fixed:g}"}.get(
        view.rule, view.rule)
    return (run.folder / C.RESULTS_DIR_NAME
            / f"bootstrap_{view.split}_{view.level}_{parent}_{rule}.json")


def cached_bootstrap(run: Run, view: View) -> dict | None:
    """The intervals of a view if they were computed before, else None."""
    try:
        return read_json(_cache_path(run, view))
    except (OSError, ValueError):
        return None


def bootstrap(run: Run, view: View):
    """Generator of (fraction done, text) that returns the intervals of a view
    (metrics.bootstrap), from results/ if there, else computed and written there."""
    found = cached_bootstrap(run, view)
    if found is not None:
        return found
    part, cols = run.splits[view.split], run.columns(view)
    result = yield from metrics.bootstrap(
        part["labels"][:, cols], part["prob"][:, cols], part["window"],
        run.thresholds(view)[cols], [run.names[k] for k in cols])
    path = _cache_path(run, view)
    path.parent.mkdir(exist_ok=True)
    write_json(path, result)
    return result
