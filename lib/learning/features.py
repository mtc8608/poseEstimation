"""
lib/learning/features.py

What a movement model is given per frame, from the arrays of a dataset's windows
(lib/recordings/dataset.py) or of a take's corrected poses. The same code serves training
(lib/learning/train.py) and predicting (lib/learning/predict.py), so both see the same thing.

    frame_features  per frame, the input groups of C.MODEL_INPUTS joined in one vector
    node_features   per frame and point, positions and velocities (the graph network)
    Scaling         mean and SD of the features, from the training windows; kept with a model
    from_poses      the arrays of a list of PoseResults, as a dataset holds them

Velocities are the change from the frame before over its time step, 0 on a first frame. Only
numpy here: no torch, no user interface.
"""

from dataclasses import dataclass

import numpy as np

import constants as C

N_POINTS = len(C.POINT_NAMES)
N_ANGLES = len(C.STATE_COLUMNS) - 7


def _steps(t):
    """Time step of each frame (..., m), the first one's taken as the second's; never 0."""
    dt = np.diff(t, axis=-1, prepend=np.nan)
    dt[..., 0] = dt[..., 1] if t.shape[-1] > 1 else 1 / C.VIDEO_FPS
    dt = np.where(np.isfinite(dt) & (dt > 0), dt, 1 / C.VIDEO_FPS)
    return dt


def _velocities(world, t):
    """(..., m, 18, 3) m/s, 0 on the first frame."""
    v = np.diff(world, axis=-3, prepend=world[..., :1, :, :]) / _steps(t)[..., None, None]
    v[..., 0, :, :] = 0
    return v


def size(groups) -> int:
    """Features per frame of frame_features."""
    per = {"angles": 2 * N_ANGLES, "positions": 3 * N_POINTS, "velocities": 3 * N_POINTS,
           "dt": 1}
    return sum(per[g] for g in groups)


def frame_features(state_deg, world_m, t_s, groups) -> np.ndarray:
    """
    (..., m, F) float32 of frames with joint angles (..., m, 32) degrees, points (..., m, 18, 3)
    metres and times (..., m) s; groups: keys of C.MODEL_INPUTS, in that order.
    """
    out = []
    for g in C.MODEL_INPUTS:
        if g not in groups:
            continue
        if g == "angles":
            a = np.radians(state_deg)
            out += [np.sin(a), np.cos(a)]
        elif g == "positions":
            out.append(world_m.reshape(*world_m.shape[:-2], 3 * N_POINTS))
        elif g == "velocities":
            v = _velocities(world_m, t_s)
            out.append(v.reshape(*v.shape[:-2], 3 * N_POINTS))
        elif g == "dt":
            out.append(_steps(t_s)[..., None])
    return np.concatenate(out, axis=-1).astype(np.float32)


def node_features(world_m, t_s) -> np.ndarray:
    """(..., m, 18, 6) float32: each point's position and velocity."""
    return np.concatenate([world_m, _velocities(world_m, t_s)], axis=-1).astype(np.float32)


@dataclass
class Scaling:
    """Mean and SD of each feature (the last axis), from the training frames."""

    mean: list
    sd: list

    @classmethod
    def of(cls, x, valid) -> "Scaling":
        """x (..., F) with valid (...) bool: the frames that count."""
        rows = x[valid].reshape(-1, x.shape[-1]).astype(np.float64)
        mean = np.nanmean(rows, axis=0) if len(rows) else np.zeros(x.shape[-1])
        sd = np.nanstd(rows, axis=0) if len(rows) else np.ones(x.shape[-1])
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        return cls(np.nan_to_num(mean).tolist(), sd.tolist())

    def apply(self, x, valid=None) -> np.ndarray:
        """x scaled; NaN, and frames that are not valid, are 0."""
        out = (x - np.asarray(self.mean, np.float32)) / np.asarray(self.sd, np.float32)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        if valid is not None:
            out[~valid] = 0
        return out.astype(np.float32)


def from_poses(poses, times) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    (state_deg (n, 32), world_m (n, 18, 3), t_s (n,), valid (n,)) of corrected poses
    (PoseResults or None) at times, NaN where there is no pose.
    """
    n = len(poses)
    state = np.full((n, N_ANGLES), np.nan, np.float32)
    world = np.full((n, N_POINTS, 3), np.nan, np.float32)
    valid = np.zeros(n, bool)
    for i, p in enumerate(poses):
        if p is not None and p.state is not None and p.world is not None:
            state[i], world[i], valid[i] = p.state, p.world, True
    return state, world, np.asarray(times, np.float64), valid
