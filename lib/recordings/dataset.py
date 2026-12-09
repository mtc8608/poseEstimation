"""
lib/recordings/dataset.py

Datasets of generated subjects, to train models that tell labelled movements apart (Dataset
tab, interface/tabs/dataset_tab.py):

    TakeSource   a take that samples are made from, with its annotated segments
    DatasetSpec  what a dataset is made of
    counts       the windows of each split
    next_name    a free name for a new dataset (or trained model)
    name_problem what is wrong with the name of a new one
    check        what is wrong with a DatasetSpec
    build        writes a dataset; a job of the worker (lib/common/worker.py)
    take_video   the video of a take a manifest names, if it is still there

A sample is a window, window_s long, of a generated movement: a subject drawn by
kinematics.draw_subject (never the person's own model) making a movement of its split's takes,
varied by kinematics.vary_movement within the limits of the Variation. Frames keep the take's
own times: windows have different numbers of frames. Each take is corrected once, with its
person's model and the saved correction (lib.recordings.replay.read_movement).

The classes are balanced. A class is a label of C.DATASET_CLASS_LEVEL levels (the movement
type, Nothing among them), each on its own: a window counts once for every class on any of
its frames, so a window across a squat's end counts for Squat and for Nothing. A split's
classes are those of its takes. Each draw is for the class with the fewest windows so far
(ties drawn at random): one of its stretches (annotations.runs) in the split's takes, with
window_s of the take on each side, or, for a spliced movement, pieces that are such
stretches, a class drawn the same way for each (kinematics.splice, joined in that order).
Its windows are cut, each starting a random step_min_s to step_max_s after the last; those
with a frame without a pose are left out. Of a plain draw, only windows with its class are
kept, and none once that class has more than the fewest; of a spliced one, all. Then the next
subject and movement are drawn, until the split has its windows. As windows hold several
classes, the counts come out about even, not exactly; index.csv and the manifest give them.

Labels are per frame (annotations.frame_labels): one column per label of the tree and each of
its prefixes (manifest "nodes"), 1 where it holds; overlapping segments give a frame several,
a frame in no segment is C.NOTHING_LABEL. They follow the movement when the tempo noise
retimes it; frames blended at a join have the labels of both pieces. Everything random
comes from the dataset's seed: the same seed, takes and settings give the same dataset.

On disk, in constants.DATASETS_DIR/<name>/:

    <split>.npz      the windows of a split, the arrays of SAMPLE_ARRAYS, padded to the longest
    index.csv        a row per window, INDEX_COLUMNS
    manifest.json    the settings, the takes, the label columns and what the arrays hold

It is written in ".<name>.partial" first and renamed when done; if it fails or is cancelled,
that folder is removed. No existing dataset is overwritten, and recordings/ is only read.
No user interface here. Fixed values are in constants.py.
"""

import csv
import math
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import write_json
from lib.common.worker import relayed, scaled
from lib.learning import features
from lib.modeling import dynamics, kinematics
from lib.recordings import annotations
from lib.recordings.replay import read_movement, saved_floor

SPLITS = tuple(C.DATASET_SPLITS)
READ_SHARE = 0.3      # of the progress bar: correcting the takes; the rest makes the windows
DRAWS_WITHOUT_WINDOW = 50   # movements in a row without a window before giving up

# What each array of a split's file holds; N windows, m the most frames of a window, L labels.
SAMPLE_ARRAYS = {
    "length": "(N,) frames of each window; those past it are padding (NaN, labels 0)",
    "t_s": "(N, m) seconds from the window's first frame (the take's own frame times)",
    "points_px": "(N, m, 18, 2) the points of point_names on the take's camera, pixels, x right, "
                 "y down",
    "world_m": "(N, m, 18, 3) the points in metres, relative to the mid-hip, MediaPipe's axes "
               "(y down)",
    "state_deg": "(N, m, 32) the body model's joint angles of state_names, degrees",
    "root_bl": "(N, m, 3) the body model's root (pelvis) in the camera's axes, body lengths",
    "labels": "(N, m, L) uint8, 1 where the label of that column of nodes holds",
    "progress": "(N, m, L) 0 at the first frame of a segment to 1 at its last, on the column of "
                "its whole label; NaN elsewhere",
    "image_size": "(N, 2) width and height of the take's video, pixels",
    "hfov_deg": "(N,) horizontal field of view of the camera, degrees",
}
INDEX_COLUMNS = ["window", "split", "row", "takes", "spliced", "classes", "start_s", "frames",
                 "sex", "height_cm", "body_cm", "subject_seed", "noise_seed"]


@dataclass
class TakeSource:
    """A take that samples are made from: its video, its person's model and its segments."""

    path: Path
    body_model: dict      # the kinematic_model block of its person
    hfov: float           # field of view of its camera, degrees
    segments: list = field(default_factory=list)    # annotations.Segment

    @property
    def id(self) -> str:
        return f"{self.path.parent.name}/{self.path.stem}"

    @property
    def label_paths(self) -> list[str]:
        """The labels of its segments, as "a > b > c", each once."""
        return list(dict.fromkeys(" > ".join(s.labels) for s in self.segments))


@dataclass
class DatasetSpec:
    """
    name: of its folder; seed: of everything random; total: windows of all splits; percents:
    split -> percent of them; sex: one of C.DATASET_SEX_CHOICES; variation: the fields of a
    kinematics.Variation; window_s, step_min_s, step_max_s: the windows; splice_percent: of
    the movements that are spliced, splice_pieces: pieces in each, blend_s: of each join;
    takes: split -> its TakeSources.
    """

    name: str
    seed: int
    total: int
    percents: dict
    sex: str
    variation: dict
    window_s: float = C.DATASET_WINDOW_S
    step_min_s: float = C.DATASET_STEP_MIN_S
    step_max_s: float = C.DATASET_STEP_MAX_S
    splice_percent: float = C.DATASET_SPLICE_PERCENT
    splice_pieces: int = C.DATASET_SPLICE_PIECES
    blend_s: float = C.DATASET_BLEND_S
    takes: dict = field(default_factory=dict)


def counts(total: int, percents: dict) -> dict:
    """
    split -> windows. All but the first split get their share rounded; the first gets the rest
    (fewer from the last ones first, if they took more than there are).
    """
    first, *rest = SPLITS
    out = {k: math.floor(total * percents.get(k, 0) / 100 + 0.5) for k in rest}
    over = sum(out.values()) - total
    for k in reversed(rest):
        less = min(max(over, 0), out[k])
        out[k] -= less
        over -= less
    return {first: total - sum(out.values()), **out}


def _taken(root: Path) -> set[str]:
    """Names of the datasets in root, also of those being written."""
    try:
        names = {p.name for p in root.iterdir() if p.is_dir()}
    except FileNotFoundError:
        return set()
    return {n[1:-len(C.DATASET_PARTIAL)] if n.startswith(".") and n.endswith(C.DATASET_PARTIAL)
            else n for n in names}


def next_name(root: Path = C.DATASETS_DIR, name: str = C.DATASET_NAME,
              digits: int = C.DATASET_NUMBER_DIGITS) -> str:
    """name and the number one above the highest in root, from 1 (also for trained models)."""
    found = (re.fullmatch(f"{re.escape(name)}_([0-9]+)", n) for n in _taken(root))
    number = max((int(m[1]) for m in found if m), default=0) + 1
    return f"{name}_{number:0{digits}d}"


def name_problem(name: str, root: Path = C.DATASETS_DIR) -> str:
    """What is wrong with name for a new folder in root (also of trained models), "" if nothing."""
    if not re.fullmatch(r"[^\W.][\w.-]*", name or ""):
        return "Name: letters, digits, '_', '-' and '.', not starting with '.' or '-'"
    if name in _taken(root):
        return f"Name: {name} exists already"
    return ""


def check(spec: DatasetSpec, root: Path = C.DATASETS_DIR) -> str:
    """What is wrong with spec, "" if nothing is."""
    problem = name_problem(spec.name, root)
    if problem:
        return problem
    if spec.sex not in C.DATASET_SEX_CHOICES:
        return f"Sex: one of {', '.join(C.DATASET_SEX_CHOICES)}"
    if spec.total < 1:
        return "No windows"
    if not 0 < spec.window_s:
        return "Window: more than 0 s"
    if not 0 < spec.step_min_s <= spec.step_max_s:
        return "Step: min more than 0 s, and at most max"
    if not 0 <= spec.splice_percent <= 100:
        return "Spliced: 0 to 100 %"
    if spec.splice_percent and spec.splice_pieces < 2:
        return "Pieces: at least 2 to splice"
    if spec.blend_s < 0:
        return "Blend: 0 s or more"
    seen = {}
    for split, n in counts(spec.total, spec.percents).items():
        takes = spec.takes.get(split, [])
        if n and not takes:
            return f"{C.DATASET_SPLITS[split][0]}: {n} windows, but no takes"
        for take in takes:
            if not take.segments:
                return f"{take.id} has no annotated segments"
            if take.id in seen:
                return f"{take.id} is in {seen[take.id]} and {split}"
            seen[take.id] = split
    return ""


def take_video(take_id: str, root: Path = C.RECORDINGS_DIR) -> Path | None:
    """The video of a take as a manifest names it ("P001/pose_Curl_001") in root, else None."""
    folder, stem = (Path(root) / take_id).parent, Path(take_id).name
    for suffix in C.IMPORT_TYPES:
        if (folder / f"{stem}{suffix}").is_file():
            return folder / f"{stem}{suffix}"
    return None


def split_videos(manifest: dict | None) -> dict:
    """{video: split} of the takes a manifest names (None: none); those not found are left out."""
    found = {}
    for split, takes in ((manifest or {}).get("takes") or {}).items():
        for t in takes:
            video = take_video(t.get("take", ""))
            if video is not None:
                found[video] = split
    return found


def label_tree(spec: DatasetSpec) -> dict:
    """The tree of labels of C.LABELS_FILE, with those of the takes' segments added."""
    try:
        tree = annotations.load_tree() or {}
    except (OSError, ValueError):
        tree = {}
    for takes in spec.takes.values():
        for take in takes:
            for segment in take.segments:
                annotations.add_label(tree, segment.labels)
    return tree


@dataclass
class _Movement:
    """A take's corrected movement and its labels per frame."""

    take: TakeSource
    times: np.ndarray
    qs: list              # configurations (PoseResult.q), None without a pose
    labels: np.ndarray    # (n, L)
    progress: np.ndarray  # (n, L)
    w: int
    h: int
    pieces: dict          # annotations.runs: class -> its stretches


def _at_shown(values: np.ndarray, times: np.ndarray, shown: np.ndarray, nearest: bool):
    """values (n, L) of frames at times, at the times shown (NaN: a row of NaN or 0)."""
    out = np.full((len(shown), values.shape[1]), 0 if nearest else np.nan, values.dtype)
    ok = ~np.isnan(shown)
    pos = np.interp(shown[ok], times, np.arange(len(times)))
    if nearest:
        out[ok] = values[np.rint(pos).astype(int)]
        return out
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(times) - 1)
    w = (pos - lo)[:, None]
    a, b = values[lo], values[hi]
    mixed = a + w * (b - a)
    mixed = np.where(np.isnan(a), b, np.where(np.isnan(b), a, mixed))
    out[ok] = mixed
    return out


def _behind(rng, count: dict, extra=()) -> str:
    """The class with the fewest windows (count, plus one for each in extra); ties at random."""
    tally = {c: n + list(extra).count(c) for c, n in count.items()}
    low = min(tally.values())
    tied = [c for c, n in tally.items() if n == low]
    return tied[int(rng.integers(len(tied)))]


def _run_of(rng, movements: list, name: str):
    """(movement, (first, last)) of a stretch of a class, drawn from those of movements."""
    found = [(m, run) for m in movements for run in m.pieces.get(name, [])]
    return found[int(rng.integers(len(found)))]


def _spliced(rng, movements: list, classes: list, spec: DatasetSpec):
    """
    (configurations, times, labels, progress, the pieces' movements) of a spliced movement
    of a stretch of each of classes, in that order; its body and camera are those of the
    first piece's take.
    """
    picked = [_run_of(rng, movements, c) for c in classes]
    qs, times, source = kinematics.splice(
        [(m.qs[a:b + 1], m.times[a:b + 1]) for m, (a, b) in picked], spec.blend_s)
    width = picked[0][0].labels.shape[1]
    labels = np.zeros((len(qs), width), np.uint8)
    progress = np.full((len(qs), width), np.nan, np.float32)
    for k, parts in enumerate(source):
        for p, i in parts:
            m, (a, _) = picked[p]
            labels[k] |= m.labels[a + i]
            progress[k] = np.fmax(progress[k], m.progress[a + i])
    return qs, times, labels, progress, [m for m, _ in picked]


def _windows(rng, times, valid, spec: DatasetSpec):
    """(start index, end index) of the windows of a movement whose every frame has a pose."""
    out = []
    t0 = times[0] + rng.uniform(0, spec.step_min_s)
    while t0 + spec.window_s <= times[-1] + 1e-9:
        sel = np.flatnonzero((times >= t0) & (times < t0 + spec.window_s))
        if len(sel) and valid[sel].all():
            out.append((int(sel[0]), int(sel[-1]) + 1))
        t0 += rng.uniform(spec.step_min_s, spec.step_max_s)
    return out


def _pack(windows: list) -> dict:
    """The arrays of a split's file from its windows (dicts of per-frame arrays)."""
    n, m = len(windows), max(len(w["t_s"]) for w in windows)
    width = windows[0]["labels"].shape[1]
    out = {"length": np.array([len(w["t_s"]) for w in windows], np.int32),
           "t_s": np.full((n, m), np.nan, np.float32),
           "points_px": np.full((n, m, len(C.POINT_NAMES), 2), np.nan, np.float32),
           "world_m": np.full((n, m, len(C.POINT_NAMES), 3), np.nan, np.float32),
           "state_deg": np.full((n, m, len(C.STATE_COLUMNS) - 7), np.nan, np.float32),
           "root_bl": np.full((n, m, 3), np.nan, np.float32),
           "labels": np.zeros((n, m, width), np.uint8),
           "progress": np.full((n, m, width), np.nan, np.float32),
           "image_size": np.array([w["image_size"] for w in windows], np.int32),
           "hfov_deg": np.array([w["hfov_deg"] for w in windows], np.float32)}
    for i, w in enumerate(windows):
        k = len(w["t_s"])
        for key in ("t_s", "points_px", "world_m", "state_deg", "root_bl", "labels", "progress"):
            out[key][i, :k] = w[key]
    return out


def _keeper(take):
    """The Physical model's keep for retarget (feet held on the take's saved floor), None
    with the Kinematic model or without a floor."""
    if not kinematics.Correction.defaults().physical:
        return None
    return dynamics.keeper(saved_floor(take.path, take.body_model), take.body_model)


def build(spec: DatasetSpec, root: Path = C.DATASETS_DIR):
    """
    Generator of (fraction done, text) that writes the dataset of spec in root and returns its
    folder. ValueError if spec is not right (check) or a take cannot be used.
    """
    problem = check(spec, root)
    if problem:
        raise ValueError(problem)
    root = Path(root)
    final = root / spec.name
    partial = root / f".{spec.name}{C.DATASET_PARTIAL}"
    root.mkdir(parents=True, exist_ok=True)
    partial.mkdir()           # FileExistsError if another one is being written
    try:
        tree = label_tree(spec)
        nodes = annotations.tree_nodes(tree)
        sources = [t for split in SPLITS for t in spec.takes.get(split, [])]
        movements = {}
        for k, take in enumerate(sources):
            head = f"Correcting {take.id} ({k + 1} / {len(sources)})   "
            steps = relayed(read_movement(take.path, take.body_model, take.hfov),
                            lambda step, head=head: (step[0], head + step[1]))
            times, corrected, w, h = yield from scaled(
                steps, READ_SHARE * k / len(sources), READ_SHARE * (k + 1) / len(sources))
            qs = [None if c is None or c.q is None else c.q for c in corrected]
            if all(q is None for q in qs):
                raise ValueError(f"{take.id}: no corrected pose")
            labels, progress = annotations.frame_labels(take.segments, len(times), nodes)
            movements[take.id] = _Movement(take, np.asarray(times, float), qs, labels,
                                           progress, w, h, annotations.runs(labels, nodes))

        rng = np.random.default_rng(spec.seed)
        variation = kinematics.Variation(**spec.variation)
        noisy = any(v for k, v in vars(variation).items() if k != "wobble_period_s")
        number = counts(spec.total, spec.percents)
        columns = annotations.class_columns(nodes)
        class_counts = {}
        rows, done = [], 0
        for split in SPLITS:
            if not number[split]:
                continue
            split_movements = [movements[t.id] for t in spec.takes.get(split, [])]
            count = {c: 0 for c in columns if any(c in m.pieces for m in split_movements)}
            class_counts[split] = count
            windows, idle = [], 0
            while len(windows) < number[split]:
                spliced = bool(spec.splice_percent) and rng.uniform(0, 100) < spec.splice_percent
                if spliced:
                    target, picks = None, []
                    for _ in range(spec.splice_pieces):
                        picks.append(_behind(rng, count, picks))
                    qs, times, labels, progress, used = _spliced(rng, split_movements, picks,
                                                                 spec)
                    t_zero = times[0]
                else:
                    target = _behind(rng, count)
                    m, (a, b) = _run_of(rng, split_movements, target)
                    lo = int(np.searchsorted(m.times, m.times[a] - spec.window_s, "left"))
                    hi = int(np.searchsorted(m.times, m.times[b] + spec.window_s, "right"))
                    used = [m]
                    qs, times = m.qs[lo:hi], m.times[lo:hi]
                    labels, progress = m.labels[lo:hi], m.progress[lo:hi]
                    t_zero = m.times[0]
                base = used[0]
                take = base.take
                takes_text = "+".join(dict.fromkeys(m.take.id for m in used))
                sex = (("male", "female")[int(rng.integers(2))] if spec.sex == "mixed"
                       else spec.sex)
                subject_seed, noise_seed = (int(s) for s in rng.integers(2 ** 32, size=2))
                subject = kinematics.draw_subject(take.body_model, sex, subject_seed)
                poses, shown = kinematics.retarget(
                    subject, qs, base.w, base.h, take.hfov, times,
                    noise_seed if noisy else None, variation, with_times=True,
                    keep=_keeper(take))
                frame_labels = _at_shown(labels, times, shown, nearest=True)
                frame_progress = _at_shown(progress, times, shown, nearest=False)
                valid = np.array([p is not None for p in poses])
                kept = 0
                for first, end in _windows(rng, times, valid, spec):
                    if len(windows) >= number[split]:
                        break
                    present = [c for c in count if frame_labels[first:end, columns[c]].any()]
                    if target is not None:
                        if target not in present:
                            continue
                        if count[target] > min(count.values()):
                            break
                    for c in present:
                        count[c] += 1
                    kept += 1
                    span = poses[first:end]
                    windows.append({
                        "t_s": times[first:end] - times[first],
                        "points_px": np.array([p.xy_norm * np.array([base.w, base.h])
                                               for p in span]),
                        "world_m": np.array([p.world for p in span]),
                        "state_deg": np.array([p.state for p in span]),
                        "root_bl": features.roots(span),
                        "labels": frame_labels[first:end],
                        "progress": frame_progress[first:end],
                        "image_size": (base.w, base.h), "hfov_deg": float(take.hfov)})
                    row = len(windows) - 1
                    rows.append({
                        "window": f"{split}_{row:0{C.DATASET_SAMPLE_DIGITS}d}", "split": split,
                        "row": row, "takes": takes_text, "spliced": int(spliced),
                        "classes": "+".join(present),
                        "start_s": f"{times[first] - t_zero:.4f}", "frames": end - first,
                        "sex": sex, "height_cm": f"{subject['height_cm']:.2f}",
                        "body_cm": f"{subject['body_cm']:.2f}", "subject_seed": subject_seed,
                        "noise_seed": noise_seed if noisy else ""})
                    done += 1
                    yield (READ_SHARE + (1 - READ_SHARE) * done / spec.total,
                           f"{C.DATASET_SPLITS[split][0]}   {len(windows)} / {number[split]}")
                idle = 0 if kept else idle + 1
                if idle >= DRAWS_WITHOUT_WINDOW:
                    raise ValueError(
                        f"{C.DATASET_SPLITS[split][0]}: no window of {spec.window_s:g} s with "
                        f"a pose on every frame"
                        + (f" and {target} on one" if target is not None else ""))
            np.savez_compressed(partial / f"{split}.npz", **_pack(windows))

        with open(partial / "index.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, INDEX_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        write_json(partial / "manifest.json", {
            "name": spec.name, "created": datetime.now().isoformat(timespec="seconds"),
            "seed": spec.seed, "total": spec.total, "percents": spec.percents,
            "counts": number, "sex": spec.sex, "variation": spec.variation,
            "noise": noisy, "correction": asdict(kinematics.Correction.defaults()),
            "window_s": spec.window_s, "step_min_s": spec.step_min_s,
            "step_max_s": spec.step_max_s, "splice_percent": spec.splice_percent,
            "splice_pieces": spec.splice_pieces, "blend_s": spec.blend_s,
            "class_level": C.DATASET_CLASS_LEVEL, "class_counts": class_counts,
            "takes": {split: [{"take": t.id, "labels": t.label_paths,
                               "segments": len(t.segments), "hfov_deg": t.hfov,
                               "model_version": t.body_model.get("version")}
                              for t in spec.takes.get(split, [])] for split in SPLITS},
            "tree": tree, "nodes": [list(n) for n in nodes],
            "point_names": list(C.POINT_NAMES), "state_names": list(C.STATE_COLUMNS[7:]),
            "arrays": SAMPLE_ARRAYS})
        if final.exists():
            raise ValueError(f"Name: {spec.name} exists already")
        os.rename(partial, final)
        return final
    except BaseException:     # also when the job is cancelled
        shutil.rmtree(partial, ignore_errors=True)
        raise
