"""
lib/learning/predict.py

The labels a trained model (lib/learning/train.py) gives a take's corrected poses, for the
timeline of Replay:

    predict    a job of the worker (lib/common/worker.py): per level of the tree, the chunks
               (first, last, label) the model finds, and what Replay counts the reps from
               (lib.learning.reps.count)
    Predictor  a trained model loaded once, which gives frames their label paths; predict and
               the Live tab's process (interface/processes/predict_process.py) use it
    Hold       a label per frame, each kept at least some frames (against flicker), one frame at
               a time, as Live gives them; hold does a whole list
    save_live  writes the labels a take got live, beside it (C.PREDICTED_SUFFIX)

The network is causal and runs once over the whole take, which gives what running it frame by
frame would. A frame's label is a path down the tree, decoded top-down: at level 1 the most
likely label, then at each level the most likely child of the label above, as long as its own
probability reaches its threshold (lib.learning.metrics.decode, as the Results window decodes);
the path stops at the first level that does not, so a level
never has a label its parent lacks. The thresholds are the model's own, tuned per label on
Validation at the end of its training (config.json), unless one fixed threshold is given for
all. Frames without a pose have none. The hold works on the
whole path and only looks back, as it does live. torch is imported inside Predictor only, which
runs in the worker or in Live's predictor process. No user interface here.
"""

import json
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import read_json
from lib.learning import features, metrics
from lib.learning.train import CONFIG, WEIGHTS, frames_in


class Hold:
    """Labels one frame at a time: a new label is taken only once the one before has lasted
    frames."""

    def __init__(self, frames: int):
        self.frames = frames
        self.current, self.kept = None, frames

    def step(self, label):
        if label != self.current and self.kept >= self.frames:
            self.current, self.kept = label, 0
        self.kept += 1
        return self.current


def hold(labels: list, frames: int) -> list:
    """labels (one per frame, None for none) with a new label taken only once the one before
    has lasted frames."""
    held = Hold(frames)
    return [held.step(label) for label in labels]


def _chunks(labels: list) -> list[tuple[int, int, tuple]]:
    """(first, last, label) of the runs of one label, None left out."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] is not None:
                out.append((start, i - 1, labels[start]))
            start = i
    return out


class Predictor:
    """
    The model in model_dir, loaded once; threshold None: its tuned one per label, a number:
    that one for all. ValueError if it has no tuned ones and none is given. Imports torch.
    """

    def __init__(self, model_dir, threshold: float | None = None):
        import torch
        from lib.learning import networks

        self._torch = torch
        self.model_dir = Path(model_dir)
        config = read_json(self.model_dir / CONFIG)
        if threshold is None:
            tuned = config.get("thresholds", {}).get("values")
            if tuned is None:
                raise ValueError(f"{self.model_dir.name} has no tuned thresholds: "
                                 "give a fixed one")
            threshold = np.asarray(tuned, float)
        self.threshold = threshold
        self.config = config
        self.nodes = [tuple(n) for n in config["nodes"]]
        self.levels = max(len(n) for n in self.nodes)
        self.frames = networks.receptive_frames(config)    # how far back it sees
        self.net = networks.build(config)
        self.net.load_state_dict(torch.load(self.model_dir / WEIGHTS, map_location="cpu",
                                            weights_only=True))
        self.net.eval()

    def paths(self, state, world, t, valid, root=None) -> list:
        """The label path of each frame (features.from_poses, root features.roots), None
        where it has none."""
        arrays = {"state_deg": state[None], "world_m": world[None], "t_s": t[None]}
        if root is not None:
            arrays["root_bl"] = root[None]
        x = features.Scaling(**self.config["scaling"]).apply(frames_in(self.config, arrays),
                                                             valid[None])
        with self._torch.no_grad():
            logits, _ = self.net(self._torch.from_numpy(x))
        prob = self._torch.sigmoid(logits)[0].numpy()
        chosen = metrics.decode(prob, self.nodes, self.threshold)
        return [self.nodes[row[row >= 0][-1]] if ok and row[0] >= 0 else None
                for row, ok in zip(chosen, valid)]


def levels_of(paths: list, depth: int) -> dict:
    """{level (1..depth): [(first, last, label path)]} of the label paths of frames."""
    return {level: _chunks([p[:level] if p is not None and len(p) >= level else None
                            for p in paths])
            for level in range(1, depth + 1)}


def predict(model_dir, corrected, times, threshold: float | None = None,
            hold_frames: int = C.PREDICT_HOLD_FRAMES):
    """
    Generator of (fraction done, text) that returns (levels, reps): levels is
    {level (1..): [(first, last, label path)]} for corrected poses (PoseResults or None) at
    times, by the model in model_dir; threshold None: the model's tuned one per label, a
    number: that one for all. reps is what lib.learning.reps.count needs to count the take's
    repetitions: {"nodes", "peaks" (reps.learn_peaks of the model's dataset, or the text of why
    they could not be learned), "paths" (held, per frame), "state", "t", "valid"}.
    """
    from lib.learning import reps

    yield 0.0, f"Loading {Path(model_dir).name}"
    model = Predictor(model_dir, threshold)
    yield 0.3, "Predicting"
    state, world, t, valid = features.from_poses(corrected, times)
    paths = hold(model.paths(state, world, t, valid, features.roots(corrected)), hold_frames)
    try:
        peaks = reps.learn_peaks(C.DATASETS_DIR / model.config.get("dataset", ""), model.nodes)
    except (OSError, ValueError, KeyError) as err:
        peaks = str(err) or type(err).__name__
    return levels_of(paths, model.levels), {"nodes": model.nodes, "peaks": peaks,
                                            "paths": paths, "state": state, "t": t,
                                            "valid": valid}


def save_live(path: Path, model: str, threshold: float | None, hold_frames: int,
              every: int, paths: list):
    """
    Write the label paths a take's frames got live (None: none) to path, which must not
    exist yet: the model's name, the threshold (None: its tuned ones), the hold and the
    stride, and per level the chunks (first, last, label path) as predict gives them.
    OSError if it cannot be written, FileExistsError if it is there.
    """
    depth = max((len(p) for p in paths if p is not None), default=0)
    data = {"model": model, "threshold": "tuned" if threshold is None else threshold,
            "hold_frames": hold_frames, "every_frames": every, "frames": len(paths),
            "levels": {str(level): [[first, last, list(label)] for first, last, label in chunks]
                       for level, chunks in levels_of(paths, depth).items()}}
    with open(path, "x", encoding="utf-8") as f:      # never over a file that is there
        json.dump(data, f, indent=2)
        f.write("\n")
