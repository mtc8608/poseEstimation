"""
lib/learning/predict.py

The labels a trained model (lib/learning/train.py) gives a take's corrected poses, for the
timeline of Replay:

    predict  a job of the worker (lib/common/worker.py): per level of the tree, the chunks
             (first, last, label) the model finds
    hold     a level's label per frame, each kept at least some frames (against flicker)

The network is causal and runs once over the whole take, which gives what running it frame by
frame would. Per level, a frame's label is the most likely one of that level, if its
probability reaches the threshold; frames without a pose have none. The hold only looks back,
as it would live. torch is imported inside the job only. No user interface here.
"""

from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import read_json
from lib.learning import features
from lib.learning.train import CONFIG, WEIGHTS, frames_in


def hold(labels: list, frames: int) -> list:
    """labels (one per frame, None for none) with a new label taken only once the one before
    has lasted frames."""
    out, current, kept = [], None, frames
    for label in labels:
        if label != current and kept >= frames:
            current, kept = label, 0
        kept += 1
        out.append(current)
    return out


def _chunks(labels: list) -> list[tuple[int, int, tuple]]:
    """(first, last, label) of the runs of one label, None left out."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] is not None:
                out.append((start, i - 1, labels[start]))
            start = i
    return out


def predict(model_dir, corrected, times, threshold: float = C.TRAIN_THRESHOLD,
            hold_frames: int = C.PREDICT_HOLD_FRAMES):
    """
    Generator of (fraction done, text) that returns {level (1..): [(first, last, label path)]}
    for corrected poses (PoseResults or None) at times, by the model in model_dir.
    """
    import torch
    from lib.learning import networks

    model_dir = Path(model_dir)
    yield 0.0, f"Loading {model_dir.name}"
    config = read_json(model_dir / CONFIG)
    net = networks.build(config)
    net.load_state_dict(torch.load(model_dir / WEIGHTS, map_location="cpu", weights_only=True))
    net.eval()

    yield 0.3, "Predicting"
    state, world, t, valid = features.from_poses(corrected, times)
    arrays = {"state_deg": state[None], "world_m": world[None], "t_s": t[None]}
    x = features.Scaling(**config["scaling"]).apply(frames_in(config, arrays), valid[None])
    with torch.no_grad():
        logits, _ = net(torch.from_numpy(x))
    prob = torch.sigmoid(logits)[0].numpy()

    nodes = [tuple(n) for n in config["nodes"]]
    out = {}
    for depth in range(1, max(len(n) for n in nodes) + 1):
        cols = [k for k, n in enumerate(nodes) if len(n) == depth]
        if not cols:
            continue
        q = prob[:, cols]
        top = q.argmax(axis=1)
        labels = [nodes[cols[k]] if ok and q[i, k] >= threshold else None
                  for i, (k, ok) in enumerate(zip(top, valid))]
        out[depth] = _chunks(hold(labels, hold_frames))
    return out
