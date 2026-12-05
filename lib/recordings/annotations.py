"""
lib/recordings/annotations.py

Labelled segments of a video, made on the Annotate tab (interface/tabs/annotate_tab.py). They
are kept in a JSON file beside the video, of the same stem (<stem>.json), the only writer of
which is save here:

    {"frames": 900,
     "segments": [{"first": 120, "last": 310, "t_first": 4.0, "t_last": 10.3,
                   "labels": ["Squat", "pistolSquat", "complete"]}]}

first and last are frame numbers, both in the segment; for a take, frame N is row N of its
CSV. t_first and t_last are their times in seconds: the take's t_s if it has a CSV, else
the video file's own. A label has 1 to C.ANNOTATE_LEVELS levels, the first one broadest.
Segments may overlap. frames is the video's number of frames when it was saved, so that a
file that no longer fits its video can be told.

    path_of       the file of a video's segments
    check_labels  the levels of a label, checked
    load, save    read and write that file; a video without segments has none
    known_labels  the labels used beside the videos of a folder, as a tree
    add_label     one more label in such a tree
    in_tree       whether a label is in a tree
    load_tree     the tree of labels that segments are given (C.LABELS_FILE)
    save_tree     writes it; it is made in the Labels window
    add_node, rename_node, delete_node   change such a tree
    lanes         rows in which overlapping segments are drawn
    tree_nodes    every label of a tree and its prefixes, the columns of per-frame labels
    frame_labels  per frame, which of those labels hold, and how far into its segment
    class_columns the classes datasets are balanced over (labels of the first level)
    runs          per class, the stretches of frames where it holds

A tree of labels is a dict: level -> the tree of the levels below it, in the order they
are offered. The tree of C.LABELS_FILE is the one offered; while there is none, the
labels used beside the recordings are. Changing it changes no segments: those whose label
is not in it are told.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import read_json, write_json


@dataclass(frozen=True)
class Segment:
    first: int                  # frames, both in the segment
    last: int
    t_first: float              # their times, s
    t_last: float
    labels: tuple[str, ...]     # broadest first

    def to_json(self) -> dict:
        return {"first": self.first, "last": self.last, "t_first": round(self.t_first, 4),
                "t_last": round(self.t_last, 4), "labels": list(self.labels)}


def path_of(video: Path) -> Path:
    """The file of a video's segments; ValueError if that name is another file's."""
    path = Path(video).with_suffix(C.ANNOTATION_SUFFIX)
    if path.name == C.SUBJECT_FILE or path.name.endswith(C.INFO_SUFFIX):
        raise ValueError(f"its segments would be in {path.name}, which is another file")
    return path


def check_labels(levels) -> tuple[str, ...]:
    """The levels of a label without the blank ones at the end; ValueError if one is missing."""
    levels = [str(level).strip() for level in levels]
    while levels and not levels[-1]:
        levels.pop()
    if not levels:
        raise ValueError("the label is blank")
    if len(levels) > C.ANNOTATE_LEVELS:
        raise ValueError(f"a label has at most {C.ANNOTATE_LEVELS} levels")
    if not all(levels):
        raise ValueError(f"level {levels.index('') + 1} of the label is blank")
    return tuple(levels)


def _segment(data) -> Segment:
    if not isinstance(data, dict):
        raise ValueError("a segment is not an object")
    first, last = data.get("first"), data.get("last")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (first, last)) \
            or not 0 <= first < last:
        raise ValueError("a segment's first and last frame are not valid")
    times = data.get("t_first"), data.get("t_last")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in times):
        raise ValueError("a segment's times are not numbers")
    labels = data.get("labels")
    if not isinstance(labels, list) or not all(isinstance(v, str) for v in labels):
        raise ValueError("a segment's labels are not a list of texts")
    return Segment(first, last, float(times[0]), float(times[1]), check_labels(labels))


def load(video: Path) -> tuple[int | None, list[Segment]]:
    """
    (frames when saved, segments) of a video; (None, []) if it has no file. OSError, or
    ValueError if the file cannot be used.
    """
    path = path_of(video)
    try:
        data = read_json(path)
    except FileNotFoundError:
        return None, []
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None
    try:
        frames = data.get("frames")
        if frames is not None and (not isinstance(frames, int) or isinstance(frames, bool)):
            raise ValueError("frames is not a whole number")
        segments = data.get("segments")
        if not isinstance(segments, list):
            raise ValueError("segments is not a list")
        return frames, [_segment(s) for s in segments]
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None


def save(video: Path, frames: int, segments: list[Segment]):
    """
    Store a video's segments, in the order of their frames; without any, its file is
    deleted. OSError, with the old file untouched, if it cannot be written.
    """
    path = path_of(video)
    if not segments:
        path.unlink(missing_ok=True)
        return
    ordered = sorted(segments, key=lambda s: (s.first, s.last, s.labels))
    write_json(path, {"frames": frames, "segments": [s.to_json() for s in ordered]})


def add_label(tree: dict, labels):
    """Put a label in a tree of labels: level -> the tree of the levels below it."""
    for level in labels:
        tree = tree.setdefault(level, {})


def _sorted(tree: dict) -> dict:
    return {k: _sorted(tree[k]) for k in sorted(tree, key=str.lower)}


def known_labels(folder: Path = C.RECORDINGS_DIR) -> dict:
    """
    The labels of the segments beside the videos in a folder and the folders in it, as a
    tree (see add_label), sorted. Files that cannot be read are left out.
    """
    tree = {}
    for path in Path(folder).rglob(f"*{C.ANNOTATION_SUFFIX}"):
        videos = [path.with_suffix(ext) for ext in C.IMPORT_TYPES]
        if not any(v.is_file() for v in videos):       # not a video's segments
            continue
        try:
            _frames, segments = load(next(v for v in videos if v.is_file()))
        except (OSError, ValueError):
            continue
        for segment in segments:
            add_label(tree, segment.labels)
    return _sorted(tree)


def suggestions(tree: dict, above) -> list[str]:
    """The labels at the level below these levels, in the tree's order; [] if those are not in it."""
    for level in above:
        tree = tree.get(level, {})
    return list(tree)


def in_tree(tree: dict, labels) -> bool:
    for level in labels:
        if level not in tree:
            return False
        tree = tree[level]
    return True


def _check_tree(tree, depth=1):
    if not isinstance(tree, dict):
        raise ValueError("a level is not an object")
    for name, below in tree.items():
        if not name.strip() or name != name.strip():
            raise ValueError(f"{name!r} is not a label")
        if depth == C.ANNOTATE_LEVELS and below:
            raise ValueError(f"{name}: a label has at most {C.ANNOTATE_LEVELS} levels")
        _check_tree(below, depth + 1)


def load_tree(path: Path = C.LABELS_FILE) -> dict | None:
    """The tree of labels in a file, None if there is none. OSError, or ValueError if it cannot be used."""
    try:
        data = read_json(path)
    except FileNotFoundError:
        return None
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None
    try:
        tree = data.get("labels")
        _check_tree(tree)
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None
    return tree


def save_tree(tree: dict, path: Path = C.LABELS_FILE):
    """Store the tree of labels. OSError, with the old file untouched, if it cannot be written."""
    write_json(path, {"labels": tree})


def _node(tree: dict, path) -> dict:
    for level in path:
        tree = tree[level]
    return tree


def add_node(tree: dict, above, name: str) -> tuple[str, ...]:
    """
    Add a label below the levels above (none: a first level), last among its own; returns
    its path. ValueError if the name is blank, there already, or one level too many.
    """
    path = check_labels([*above, name])
    if len(path) != len(above) + 1:
        raise ValueError("the label is blank")
    siblings = _node(tree, above)
    if path[-1] in siblings:
        raise ValueError(f"{path[-1]} is there already")
    siblings[path[-1]] = {}
    return path


def rename_node(tree: dict, path, name: str) -> tuple[str, ...]:
    """Give a label another name, in its place and with what is below it; returns its path."""
    *above, old = path
    new = check_labels([*above, name])
    if len(new) != len(path):
        raise ValueError("the label is blank")
    siblings = _node(tree, above)
    if new[-1] != old and new[-1] in siblings:
        raise ValueError(f"{new[-1]} is there already")
    items = [(new[-1] if k == old else k, v) for k, v in siblings.items()]
    siblings.clear()
    siblings.update(items)
    return new


def delete_node(tree: dict, path):
    """Take a label, and all below it, out of a tree."""
    *above, name = path
    del _node(tree, above)[name]


def lanes(spans) -> list[int]:
    """
    The lane of each (first, last), the lowest one free: segments of a lane do not overlap.
    Past C.ANNOTATE_LANES they share the last one.
    """
    ends = [-1] * C.ANNOTATE_LANES       # last frame taken in each lane
    found = [0] * len(spans)
    for k in sorted(range(len(spans)), key=lambda k: tuple(spans[k])):
        first, last = spans[k]
        lane = next((n for n, end in enumerate(ends) if end < first), C.ANNOTATE_LANES - 1)
        ends[lane] = max(ends[lane], last)
        found[k] = lane
    return found


# ----------------------------------------------------------------------------
# Labels per frame
# ----------------------------------------------------------------------------
def tree_nodes(tree: dict) -> list[tuple[str, ...]]:
    """
    Every label of a tree and each of its prefixes, depth first in the tree's order: the
    columns of frame_labels. C.NOTHING_LABEL is added at the end if the tree lacks it.
    """
    nodes = []

    def walk(sub, path):
        for name, below in sub.items():
            nodes.append((*path, name))
            walk(below, (*path, name))
    walk(tree, ())
    if (C.NOTHING_LABEL,) not in nodes:
        nodes.append((C.NOTHING_LABEL,))
    return nodes


def frame_labels(segments, n: int, nodes) -> tuple[np.ndarray, np.ndarray]:
    """
    (labels (n, N) uint8, progress (n, N) float32) of a video of n frames with these
    segments, N = len(nodes). A segment sets its label and every prefix of it on its frames,
    so overlapping segments give a frame several labels; a frame that no segment covers is
    C.NOTHING_LABEL. progress: on the column of a segment's whole label, 0 at its first frame
    to 1 at its last; NaN elsewhere. A label that is not among nodes is left out.
    """
    column = {node: k for k, node in enumerate(nodes)}
    labels = np.zeros((n, len(nodes)), np.uint8)
    progress = np.full((n, len(nodes)), np.nan, np.float32)
    for s in segments:
        first, last = max(s.first, 0), min(s.last, n - 1)
        if last < first:
            continue
        for depth in range(1, len(s.labels) + 1):
            k = column.get(tuple(s.labels[:depth]))
            if k is not None:
                labels[first:last + 1, k] = 1
        k = column.get(tuple(s.labels))
        if k is not None:
            span = max(s.last - s.first, 1)
            progress[first:last + 1, k] = (np.arange(first, last + 1) - s.first) / span
    labels[labels.sum(axis=1) == 0, column[(C.NOTHING_LABEL,)]] = 1
    return labels, progress


def class_columns(nodes, level: int = C.DATASET_CLASS_LEVEL) -> dict[str, int]:
    """Class (a label of level levels, as "a > b") -> its column among nodes, in their order."""
    return {" > ".join(node): k for k, node in enumerate(nodes) if len(node) == level}


def runs(labels: np.ndarray, nodes, level: int = C.DATASET_CLASS_LEVEL) -> dict:
    """
    Class (class_columns) -> (first, last) of each stretch of frames where it holds, whatever
    other labels do: each label on its own, so overlapping ones each have their stretches.
    Classes that hold on no frame are left out.
    """
    out = {}
    for name, k in class_columns(nodes, level).items():
        on = np.r_[0, labels[:, k].astype(np.int8), 0] if len(labels) else np.zeros(2, np.int8)
        edges = np.flatnonzero(np.diff(on))
        if len(edges):
            out[name] = [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]
    return out
