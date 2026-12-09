"""
lib/learning/features.py

What a movement model is given per frame, from the arrays of a dataset's windows
(lib/recordings/dataset.py) or of a take's corrected poses. The same code serves training
(lib/learning/train.py) and predicting (lib/learning/predict.py), so both see the same thing.

    frame_features  per frame, the input groups of C.MODEL_INPUTS joined in one vector
    graph_features  per frame and node of a graph (points or bones), the input groups
    GRAPHS          the two graphs: nodes, adjacency split as ST-GCN's, angles per node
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
ANGLE_NAMES = C.STATE_COLUMNS[7:]


def _hops() -> np.ndarray:
    """Edges of C.POINT_EDGES from each point to the nearer hip."""
    hops = np.full(N_POINTS, np.inf)
    hops[[C.POINT_NAMES.index("left_hip"), C.POINT_NAMES.index("right_hip")]] = 0
    for _ in range(N_POINTS):
        for a, b in C.POINT_EDGES:
            hops[a] = min(hops[a], hops[b] + 1)
            hops[b] = min(hops[b], hops[a] + 1)
    return hops


def _partitions(n, edges, hops, partition: str = "spatial") -> np.ndarray:
    """
    (subsets, n, n) adjacency of n nodes joined by edges, split as ST-GCN's partitions
    (C.MODEL_PARTITIONS): spatial (3: each node itself, its neighbours nearer the hips, lower
    hops, the others), distance (2: itself, its neighbours) or uniform (1: both together); each
    row normalised by the node's number of neighbours, itself included.
    """
    a = np.zeros((3, n, n))
    a[0] = np.eye(n)
    for i, j in edges:
        for p, q in ((i, j), (j, i)):
            a[1 if hops[q] < hops[p] else 2, p, q] = 1
    degree = a.sum(axis=(0, 2))
    a = a / np.maximum(degree, 1)[None, :, None]
    if partition == "distance":
        a = np.stack([a[0], a[1] + a[2]])
    elif partition == "uniform":
        a = a.sum(axis=0, keepdims=True)
    return a.astype(np.float32)


def _joint_columns(point: str, joints) -> list[int]:
    """Columns of ANGLE_NAMES of the joints (C.MODEL_*_JOINTS) at a point, by its side."""
    side = point.split("_")[0] if "_" in point else ""
    return [k for k, name in enumerate(ANGLE_NAMES) for j in joints
            if name.startswith(f"q_{j}_") or (side and name.startswith(f"q_{side}_{j}_"))]


def _part(point: str) -> str:
    return point.split("_", 1)[1] if "_" in point else point


@dataclass(frozen=True)
class Graph:
    """
    The nodes a graph kind runs over. ends: per node, the point it is (a, a) or the bone's
    near and far point; angles: per node, its columns of ANGLE_NAMES; edges: the pairs of
    nodes joined; hops: per node, how far from the hips.
    """

    ends: tuple
    angles: tuple
    edges: tuple
    hops: tuple

    def adjacency(self, partition: str = "spatial") -> np.ndarray:
        """(subsets, nodes, nodes) of a partition of C.MODEL_PARTITIONS."""
        return _partitions(self.nodes, self.edges, self.hops, partition)

    @property
    def nodes(self) -> int:
        return len(self.ends)

    @property
    def slots(self) -> int:
        """Angles of the node that has the most."""
        return max(len(k) for k in self.angles)


def _graphs() -> dict:
    hops = _hops()
    points = Graph(tuple((i, i) for i in range(N_POINTS)),
                   tuple(tuple(_joint_columns(p, C.MODEL_POINT_JOINTS.get(_part(p), ())))
                         for p in C.POINT_NAMES),
                   tuple(C.POINT_EDGES), tuple(hops))
    bones = tuple((a, b) if hops[a] <= hops[b] else (b, a) for a, b in C.POINT_EDGES)
    joined = tuple((i, j) for i in range(len(bones)) for j in range(i + 1, len(bones))
              if set(bones[i]) & set(bones[j]))
    angles = tuple(tuple(_joint_columns(C.POINT_NAMES[far], C.MODEL_BONE_JOINTS.get(
        _part(C.POINT_NAMES[far]), ()))) if hops[far] > hops[near] else ()
                   for near, far in bones)
    bone_hops = tuple(hops[a] + hops[b] for a, b in bones)
    return {"points": points, "bones": Graph(bones, angles, joined, bone_hops)}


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


def _pelvis(root_bl, t_s):
    """(..., m, 2): the pelvis's height (camera up, body lengths) minus its median over the
    frames, and its vertical speed (body lengths per second, 0 on the first frame)."""
    if root_bl is None:
        raise ValueError("Pelvis height needs the poses' root (root_bl): this dataset was "
                         "built before it; build it again")
    h = -np.asarray(root_bl, np.float64)[..., 1]
    with np.errstate(all="ignore"):
        rel = h - np.nanmedian(h, axis=-1, keepdims=True)
    speed = np.diff(h, axis=-1, prepend=h[..., :1]) / _steps(t_s)
    return np.stack([rel, speed], axis=-1)


def roots(poses) -> np.ndarray:
    """(n, 3) float32 root position of corrected poses (PoseResult.q) in body lengths, NaN
    without one."""
    out = np.full((len(poses), 3), np.nan, np.float32)
    for i, p in enumerate(poses):
        if p is not None and getattr(p, "q", None) is not None:
            out[i] = np.asarray(p.q[:3], float) / C.IK_BODY_M
    return out


def size(groups) -> int:
    """Features per frame of frame_features."""
    per = {"angles": 2 * N_ANGLES, "positions": 3 * N_POINTS, "velocities": 3 * N_POINTS,
           "dt": 1, "pelvis": 2}
    return sum(per[g] for g in groups)


def frame_features(state_deg, world_m, t_s, groups, root_bl=None) -> np.ndarray:
    """
    (..., m, F) float32 of frames with joint angles (..., m, 32) degrees, points (..., m, 18, 3)
    metres and times (..., m) s, root_bl (..., m, 3) (roots; for "pelvis"); groups: keys of
    C.MODEL_INPUTS, in that order.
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
        elif g == "pelvis":
            out.append(_pelvis(root_bl, t_s))
    return np.concatenate(out, axis=-1).astype(np.float32)


GRAPHS = _graphs()


def node_size(graph: str, groups) -> int:
    """Features per node of graph_features."""
    per = {"angles": 2 * GRAPHS[graph].slots, "positions": 3, "velocities": 3, "dt": 1,
           "pelvis": 2}
    return sum(per[g] for g in groups)


def graph_features(graph: str, state_deg, world_m, t_s, groups, root_bl=None) -> np.ndarray:
    """
    (..., m, nodes, F) float32 of graph "points" or "bones" (GRAPHS), for frames as in
    frame_features: a point's position (a bone's vector, far point minus near) and its
    velocity, the sine and cosine of its angles in its first slots (zeros after them), the
    frame step; groups: keys of C.MODEL_INPUTS, in that order.
    """
    g = GRAPHS[graph]
    near = np.array([a for a, _ in g.ends])
    far = np.array([b for _, b in g.ends])
    pos = world_m[..., far, :] - (world_m[..., near, :] if graph == "bones" else 0)
    out = []
    for group in C.MODEL_INPUTS:
        if group not in groups:
            continue
        if group == "positions":
            out.append(pos)
        elif group == "velocities":
            out.append(_velocities(pos, t_s))
        elif group == "angles":
            slots = np.zeros((*state_deg.shape[:-1], g.nodes, g.slots), np.float32)
            for n, cols in enumerate(g.angles):
                slots[..., n, :len(cols)] = np.radians(state_deg[..., list(cols)])
            out += [np.sin(slots), np.cos(slots)]
        elif group == "dt":
            out.append(np.broadcast_to(_steps(t_s)[..., None, None], (*pos.shape[:-1], 1)))
        elif group == "pelvis":         # the same on every node
            out.append(np.broadcast_to(_pelvis(root_bl, t_s)[..., None, :], (*pos.shape[:-1], 2)))
    return np.concatenate(out, axis=-1).astype(np.float32)


@dataclass
class Scaling:
    """Mean and SD of each feature (the last axis), from the training frames."""

    mean: list
    sd: list

    @classmethod
    def of(cls, x, valid, chunk: int = C.TRAIN_CHUNK_WINDOWS) -> "Scaling":
        """x (windows, ..., F) with valid (windows, ...) bool: the frames that count. NaN is
        left out, as nanmean and nanstd do; two passes of chunk windows, in float64, so no
        copy of the whole is made."""
        f = x.shape[-1]

        def rows(s):
            return x[s:s + chunk][valid[s:s + chunk]].reshape(-1, f).astype(np.float64)

        total, count = np.zeros(f), np.zeros(f)
        for s in range(0, len(x), chunk):
            r = rows(s)
            seen = ~np.isnan(r)
            total += np.where(seen, r, 0).sum(axis=0)
            count += seen.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count                    # NaN where a feature has no value
            squares = np.zeros(f)
            for s in range(0, len(x), chunk):
                r = rows(s) - mean
                squares += np.where(np.isnan(r), 0, r * r).sum(axis=0)
            sd = np.sqrt(squares / count)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        return cls(np.nan_to_num(mean).tolist(), sd.tolist())

    def apply(self, x, valid=None, inplace: bool = False,
              chunk: int = C.TRAIN_CHUNK_WINDOWS) -> np.ndarray:
        """x scaled; NaN, and frames that are not valid, are 0. inplace: x (float32) itself is
        scaled, chunk windows at a time, and returned."""
        mean, sd = np.asarray(self.mean, np.float32), np.asarray(self.sd, np.float32)
        if not inplace:
            out = (x - mean) / sd
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            if valid is not None:
                out[~valid] = 0
            return out.astype(np.float32)
        for s in range(0, len(x), chunk):
            part = x[s:s + chunk]
            part -= mean
            part /= sd
            np.nan_to_num(part, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            if valid is not None:
                part[~valid[s:s + chunk]] = 0
        return x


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
