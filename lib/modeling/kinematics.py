"""
lib/modeling/kinematics.py

The kinematic body model of a person and the fit of their body lengths:

    Body             MuJoCo model with the person's lengths; forward kinematics
    SwingTwistLimit  mink limit of the ball joints
    ImageTask        mink task: image points, and MediaPipe depth relative to the hips
    InertiaTask      mink task: the pose that the movement so far leads to
    clamp            put a configuration inside the joint limits
    vary_movement    noise on a movement (Variation)
    retarget         a corrected movement on another body, varied or not
    splice           pieces of movements joined into one, blended at the joins
    to_state         configuration -> the values of constants.STATE_COLUMNS
    Correction       the parameters of correcting poses
    PoseSolver       corrects MediaPipe's poses with a person's fitted model
    correct_take     corrects a whole take, with what comes after each frame too
    body_relative    a corrected pose seen from the torso
    body_yaw         how far the torso is turned from the camera; yaw_lines, its texts
    read_take        the calibration frames of a raw CSV
    fit              lengths of a person from calibration takes, at the typed height
    comparison       a fitted model next to the literature

World axes are the camera's: metres, x right, y down, z away from the camera.
A body's axes at the zero pose of someone facing the camera are the same: x to the
person's left, y down, z backwards. Zero is the anatomical position. Joint angles
are positive for flexion (ankle: dorsiflexion), abduction, lateral flexion to the
left, internal rotation, trunk or neck rotation to the left, pronation, radial
deviation and inversion. Ball joints are R = swing * twist: the twist about the
bone, the swing a rotation vector perpendicular to it.

No user interface here, and no file is written. Fixed values are in constants.py.
"""

import copy
import csv
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import mink
import mujoco
import numpy as np

import constants as C
from lib.common.take_csv import raw_rows
from lib.common.worker import Helpers, relayed
from lib.modeling.models import PoseResult, to_common

SIDES = ("left", "right")

# Image points the model is fitted to, each also a site: raw MediaPipe joints, and the
# centres of the head and the hands, which are C.POINT_SOURCES' means.
SITES = ["head"] + [f"{side}_{part}" for side in SIDES for part in (
    "shoulder", "elbow", "wrist", "hand", "hip", "knee", "ankle", "heel", "foot_index")]
# The raw joints of each, and all of them.
_SOURCES = [C.POINT_SOURCES.get(name, (name,)) for name in SITES]
_JOINTS = [joint for joints in _SOURCES for joint in joints]

# Body lengths, in the order of the fit's parameter vector (metres there).
LENGTHS = ["shoulder_width", "hip_width", "torso", "neck"] + [
    f"{part}_{side}" for part in ("upper_arm", "forearm", "thigh", "shank")
    for side in SIDES] + ["hand", "ankle_height", "heel", "foot"]


def _part(name: str) -> str:
    """Length or joint name without its side."""
    for side in SIDES:
        name = name.removesuffix(f"_{side}").removeprefix(f"{side}_")
    return name


# ----------------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------------
def _hat(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _quat_to_rotvec(q):
    """Rotation vector of a unit quaternion (w, x, y, z), angle in [0, pi]."""
    q = q if q[0] >= 0 else -q
    s = np.linalg.norm(q[1:])
    return 2 * q[1:] if s < 1e-9 else q[1:] * (2 * math.atan2(s, q[0]) / s)


def _rotvec_to_quat(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * v / a])


def _quat_mul(a, b):
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def _right_jacobian_inv(v):
    """d rotvec / d right perturbation, at the rotation vector v."""
    a = np.linalg.norm(v)
    h = _hat(v)
    if a < 1e-4:
        return np.eye(3) + h / 2 + h @ h / 12
    if a > math.pi - 1e-3:      # near the cut: the plain approximation
        return np.eye(3)
    return np.eye(3) + h / 2 + (1 / a ** 2 - (1 + math.cos(a)) / (2 * a * math.sin(a))) * h @ h


def swing_twist(q):
    """(swing rotation vector, twist angle) of q about y, with q = swing * twist."""
    n = math.hypot(q[0], q[2])
    if n < 1e-9:
        return _quat_to_rotvec(q), 0.0
    t = np.array([q[0] / n, 0, q[2] / n, 0])
    if t[0] < 0:
        t = -t
    swing = _quat_mul(q, np.array([t[0], 0, -t[2], 0]))
    return _quat_to_rotvec(swing), 2 * math.atan2(t[2], t[0])


def _compose(swing, twist):
    return _quat_mul(_rotvec_to_quat(swing),
                     np.array([math.cos(twist / 2), 0, math.sin(twist / 2), 0]))


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------
class Camera:
    """Pinhole camera without distortion, from the field of view."""

    def __init__(self, w: int, h: int, hfov_deg: float):
        self.f = w / 2 / math.tan(math.radians(hfov_deg) / 2)
        self.c = np.array([w / 2, h / 2])

    def project(self, p):
        """Pixels of the points p (N, 3), and d pixel / d point (N, 2, 3)."""
        z = np.maximum(p[:, 2], 0.1)
        uv = self.f * p[:, :2] / z[:, None]
        d = np.zeros((len(p), 2, 3))
        d[:, 0, 0] = d[:, 1, 1] = self.f / z
        d[:, :, 2] = -uv / z[:, None]
        return uv + self.c, d


# ----------------------------------------------------------------------------
# The body
# ----------------------------------------------------------------------------
class Ball:
    """
    A ball joint: its addresses, and the signs that turn its (swing about x, swing
    about z, twist about y) into the angles of the CSV (swing_x, swing_y, twist).
    """

    def __init__(self, model, name, signs):
        jid = model.joint(name).id
        self.name = name
        self.qadr, self.dadr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
        self.signs = np.array(signs, dtype=float)
        key = _part(name)
        lo, hi = zip(*(C.KIN_LIMITS_DEG[f"{key}_{dof}"] for dof in ("swing_x", "swing_y", "twist")))
        self.lo = np.radians([-np.inf if v is None else v for v in lo])
        self.hi = np.radians([np.inf if v is None else v for v in hi])

    def angles(self, quat):
        swing, twist = swing_twist(quat)
        return self.signs * (swing[0], swing[2], twist)

    def quat(self, angles):
        a = self.signs * angles
        return _compose(np.array([a[0], 0, a[1]]), a[2])

    def swing_ratio(self, angles):
        """Position in the elliptical swing cone; 1 is its edge."""
        semi = np.where(angles[:2] >= 0, self.hi[:2], -self.lo[:2])
        return float(np.hypot(*(angles[:2] / semi)))

    def slopes(self, quat):
        """
        (angles (3,), swing ratio, d angles (3, 3), d ratio (3,)), the derivatives to a
        rotation vector applied on the right; None where the twist is not defined.
        At zero swing, where the ratio has no slope, its derivative is 0.
        """
        w, x, y, z = quat.tolist()
        n2 = w * w + y * y
        if n2 < 1e-18:
            return None
        n = math.sqrt(n2)
        c, s = (w / n, y / n) if w >= 0 else (-w / n, -y / n)    # cos, sin of twist / 2
        sw, sx, sz = w * c + y * s, x * c + z * s, z * c - x * s     # swing = quat * twist^-1
        m = math.hypot(sx, sz)
        k = 2 * math.atan2(m, sw) / m if m > 1e-9 else 2.0    # rotation vector = k * (sx, sz)
        d = np.empty((3, 3))
        # d quat / d rotation vector, for each of its axes
        for j, (dw, dx, dy, dz) in enumerate(((-x / 2, w / 2, z / 2, -y / 2),
                                              (-y / 2, -z / 2, w / 2, x / 2),
                                              (-z / 2, y / 2, -x / 2, w / 2))):
            half = (w * dy - y * dw) / n2
            dc, ds = -s * half, c * half
            dsx = dx * c + x * dc + dz * s + z * ds
            dsz = dz * c + z * dc - dx * s - x * ds
            dk = 0.0
            if m > 1e-6:
                dsw = dw * c + w * dc + dy * s + y * ds
                dm = (sx * dsx + sz * dsz) / m
                dk = (2 * (sw * dm - m * dsw) / (m * m + sw * sw) - k * dm) / m
            d[:, j] = k * dsx + dk * sx, k * dsz + dk * sz, 2 * half
        d *= self.signs[:, None]
        angles = self.signs * (k * sx, k * sz, 2 * math.atan2(s, c))
        semi = np.where(angles[:2] >= 0, self.hi[:2], -self.lo[:2])
        part = angles[:2] / semi
        ratio = math.hypot(*part)
        return angles, ratio, d, (part / semi) @ d[:2] / ratio if ratio > 1e-7 else np.zeros(3)


class Body:
    """
    The MuJoCo model. The lengths only enter through offsets that are linear in
    them, kept in self.offsets, so they can be changed in place and differentiated.
    """

    def __init__(self, lengths: dict):
        """lengths: the LENGTHS in metres."""
        spec = mujoco.MjSpec()
        self.offsets = []     # (element name, is it a body, length, direction)

        def add(parent, name, joints, *offsets):
            body = parent.add_body(name=name, mass=1.0, inertia=[0.01] * 3)
            self.offsets += [(name, True, key, np.array(d, float)) for key, d in offsets]
            for jname, axis, low_high in joints:
                if axis is None:
                    body.add_joint(name=jname, type=mujoco.mjtJoint.mjJNT_BALL)
                elif low_high[0] < low_high[1]:      # else held at zero
                    lo, hi = low_high
                    body.add_joint(name=jname, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
                                   limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                                   range=[lo, hi])     # degrees: MjSpec's default
            return body

        def site(body, name, *offsets):
            body.add_site(name=name)
            self.offsets += [(name, False, key, np.array(d, float)) for key, d in offsets]

        def hinge(side, name, axis):
            return f"{side}_{name}", axis, C.KIN_LIMITS_DEG[name]

        pelvis = spec.worldbody.add_body(name="pelvis", mass=1.0, inertia=[0.01] * 3)
        pelvis.add_freejoint(name="root")
        trunk = add(pelvis, "trunk", [("trunk", None, None)])
        head = add(trunk, "head", [("neck", None, None)], ("torso", (0, -1, 0)))
        site(head, "head", ("neck", (0, -1, 0)))
        for side, s in (("left", 1), ("right", -1)):
            upper = add(trunk, f"{side}_upper_arm", [(f"{side}_shoulder", None, None)],
                        ("torso", (0, -1, 0)), ("shoulder_width", (s / 2, 0, 0)))
            site(upper, f"{side}_shoulder")
            fore = add(upper, f"{side}_forearm",
                       [hinge(side, "elbow_flexion", (-1, 0, 0)),
                        hinge(side, "forearm_twist", (0, s, 0))],
                       (f"upper_arm_{side}", (0, 1, 0)))
            site(fore, f"{side}_elbow")
            hand = add(fore, f"{side}_hand",
                       [hinge(side, "wrist_flexion", (-1, 0, 0)),
                        hinge(side, "wrist_deviation", (0, 0, -s))],
                       (f"forearm_{side}", (0, 1, 0)))
            site(hand, f"{side}_wrist")
            site(hand, f"{side}_hand", ("hand", (0, 1, 0)))

            thigh = add(pelvis, f"{side}_thigh", [(f"{side}_hip", None, None)],
                        ("hip_width", (s / 2, 0, 0)))
            site(thigh, f"{side}_hip")
            shank = add(thigh, f"{side}_shank", [hinge(side, "knee_flexion", (1, 0, 0))],
                        (f"thigh_{side}", (0, 1, 0)))
            site(shank, f"{side}_knee")
            foot = add(shank, f"{side}_foot",
                       [hinge(side, "ankle_flexion", (-1, 0, 0)),
                        hinge(side, "ankle_inversion", (0, 0, s))],
                       (f"shank_{side}", (0, 1, 0)))
            site(foot, f"{side}_ankle")
            site(foot, f"{side}_heel", ("ankle_height", (0, 1, 0)), ("heel", (0, 0, 1)))
            site(foot, f"{side}_foot_index", ("ankle_height", (0, 1, 0)), ("foot", (0, 0, -1)))

        self.model = spec.compile()
        # Compiled with the sites at their bodies' origins, which MuJoCo remembers and
        # would use instead of the positions that set_lengths gives them.
        self.model.site_sameframe[:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.nv = m.nv
        self.site_ids = np.array([m.site(name).id for name in SITES])

        # Angle signs: see the module docstring. (x, z, y) as in Ball.angles.
        self.balls = [Ball(m, "trunk", (1, 1, -1)), Ball(m, "neck", (1, 1, -1))]
        for side, s in (("left", 1), ("right", -1)):
            for joint in ("shoulder", "hip"):
                self.balls.append(Ball(m, f"{side}_{joint}", (-1, -s, s)))
        self.hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.hinge_q = m.jnt_qposadr[self.hinges]
        self.hinge_d = m.jnt_dofadr[self.hinges]
        self.hinge_range = m.jnt_range[self.hinges]

        # Of every offset: the body whose frame it is in and its direction there; and
        # which (site, length) it adds to, as a matrix.
        self._term_frames = np.empty(len(self.offsets), int)
        self._term_directions = np.array([d for *_, d in self.offsets])
        self._term_adds = np.zeros((len(SITES), len(LENGTHS), len(self.offsets)))
        for k, (name, is_body, key, _) in enumerate(self.offsets):
            if is_body:
                bid = m.body(name).id
                frame = m.body_parentid[bid]
                moves = [self._below(m.site_bodyid[s], bid) for s in self.site_ids]
            else:
                sid = m.site(name).id
                frame = m.site_bodyid[sid]
                moves = [s == sid for s in self.site_ids]
            self._term_frames[k] = frame
            self._term_adds[moves, LENGTHS.index(key), k] = 1
        self._term_adds = self._term_adds.reshape(-1, len(self.offsets))
        self.set_lengths(np.array([lengths[k] for k in LENGTHS]))

    def _below(self, body, ancestor):
        while body > 0:
            if body == ancestor:
                return True
            body = self.model.body_parentid[body]
        return False

    def set_lengths(self, x):
        """x: the LENGTHS in metres, as a vector."""
        self.x = np.array(x, float)
        pos = {}
        for name, is_body, key, d in self.offsets:
            pos.setdefault((name, is_body), np.zeros(3))
            pos[name, is_body] += self.x[LENGTHS.index(key)] * d
        for (name, is_body), p in pos.items():
            if is_body:
                self.model.body(name).pos[:] = p
            else:
                self.model.site(name).pos[:] = p

    def zero(self):
        return self.model.qpos0.copy()

    def points(self, q, jacobian=False, lengths=False, data=None):
        """
        Positions of SITES (N, 3); with jacobian also d / dq (N, 3, nv), with lengths
        as well followed by d / d lengths (N, 3, nv + len(LENGTHS)).
        """
        d = self.data if data is None else data
        if data is None:
            d.qpos[:] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
        p = d.site_xpos[self.site_ids].copy()
        if not jacobian:
            return p
        j = np.empty((len(p), 3, self.nv))
        for i, s in enumerate(self.site_ids):
            mujoco.mj_jacSite(self.model, d, j[i], None, s)
        if lengths:
            turned = (d.xmat[self._term_frames].reshape(-1, 3, 3)
                      @ self._term_directions[..., None])[..., 0]
            jl = (self._term_adds @ turned).reshape(len(p), len(LENGTHS), 3)
            j = np.concatenate([j, jl.transpose(0, 2, 1)], axis=2)
        return p, j

    def integrate(self, q, dq):
        out = q.copy()
        mujoco.mj_integratePos(self.model, out, dq, 1.0)
        return out


# ----------------------------------------------------------------------------
# Joint limits
# ----------------------------------------------------------------------------
def clamp(body: Body, q):
    """q with every joint inside its limits."""
    q = q.copy()
    q[body.hinge_q] = np.clip(q[body.hinge_q], body.hinge_range[:, 0], body.hinge_range[:, 1])
    for ball in body.balls:
        old = q[ball.qadr:ball.qadr + 4]
        a = ball.angles(old)
        ratio = ball.swing_ratio(a)
        new = a.copy()
        if ratio > 1:
            new[:2] /= ratio
        new[2] = np.clip(a[2], ball.lo[2], ball.hi[2])
        if not np.array_equal(new, a):
            q[ball.qadr:ball.qadr + 4] = ball.quat(new)
    return q


class SwingTwistLimit(mink.Limit):
    """First-order limits of the ball joints; clamp() removes what is left over."""

    def __init__(self, body: Body):
        self.body = body

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        rows, bounds = [], []
        for ball in self.body.balls:
            at = ball.slopes(configuration.q[ball.qadr:ball.qadr + 4])
            if at is None:
                continue
            angles, ratio, d, d_ratio = at
            if max(np.abs(d_ratio).max(), np.abs(d[2]).max()) > 100:    # no usable slope
                continue
            for sign, g, value, limit in ((1, d_ratio, ratio, 1.0),
                                          (1, d[2], angles[2], ball.hi[2]),
                                          (-1, d[2], angles[2], ball.lo[2])):
                if np.isfinite(limit):
                    row = np.zeros(self.body.nv)
                    row[ball.dadr:ball.dadr + 3] = sign * g
                    rows.append(row)
                    bounds.append(max(0.0, sign * (limit - value)))
        if not rows:
            return mink.Constraint()
        return mink.Constraint(G=np.array(rows), h=np.array(bounds))


# ----------------------------------------------------------------------------
# One frame of observations, and its residuals
# ----------------------------------------------------------------------------
class Frame:
    """Observed SITES: pixels (N, 2), world metres (N, 3) and score (N,)."""

    def __init__(self, px, world, score):
        self.px, self.world = px, world
        self.weight = np.where(score >= C.FIT_MIN_SCORE, np.sqrt(np.clip(score, 0, 1)), 0.0)


def _centred(px, world, score) -> Frame:
    """The Frame of the raw _JOINTS; a mean has its joints' lowest score, as in to_common."""
    at = [[_JOINTS.index(joint) for joint in joints] for joints in _SOURCES]
    return Frame(np.array([px[i].mean(axis=0) for i in at]),
                 np.array([world[i].mean(axis=0) for i in at]),
                 np.array([score[i].min() for i in at]))


_HIPS = [SITES.index("left_hip"), SITES.index("right_hip")]


def _image_residual(p, j, frame, camera, sd_px=None, sd_depth=None):
    """
    Robust residual (3N,) of the points p: in the image, then depth relative to the hips
    against MediaPipe's; and its derivatives (3N, m), j (N, 3, m) being the points'. In
    SDs, in pixels and metres; None: the fit's.
    """
    uv, d = camera.project(p)
    k = frame.weight[:, None] / (C.FIT_SD_PX if sd_px is None else sd_px)
    r2, j2 = (uv - frame.px) * k, (d @ j) * k[..., None]
    w2 = _huber(np.linalg.norm(r2, axis=1))[:, None]
    k = frame.weight / (C.FIT_SD_DEPTH_M if sd_depth is None else sd_depth)
    z, jz = p[:, 2], j[:, 2]
    rz = ((z - z[_HIPS].mean()) - (frame.world[:, 2] - frame.world[_HIPS, 2].mean())) * k
    jz = (jz - jz[_HIPS].mean(0)) * k[:, None]
    wz = _huber(np.abs(rz))
    return (np.concatenate([(r2 * w2).ravel(), rz * wz]),
            np.vstack([(j2 * w2[..., None]).reshape(-1, j.shape[2]), jz * wz[:, None]]))


def _huber(r):
    """Weights that make least squares robust; r is (N,) of residual sizes."""
    return np.sqrt(np.minimum(1.0, C.FIT_HUBER / np.maximum(r, 1e-9)))


def _huber_cost(r):
    d = C.FIT_HUBER
    return float(np.where(r <= d, r ** 2, 2 * d * r - d ** 2).sum())


def _data_cost(p, frame, camera, sd_px=None, sd_depth=None):
    """Robust cost of the pixel and depth residuals; SDs None: the fit's."""
    sd_px = C.FIT_SD_PX if sd_px is None else sd_px
    sd_depth = C.FIT_SD_DEPTH_M if sd_depth is None else sd_depth
    uv, _ = camera.project(p)
    r2 = np.linalg.norm(uv - frame.px, axis=1) * frame.weight / sd_px
    z = p[:, 2]
    rz = ((z - z[_HIPS].mean()) - (frame.world[:, 2] - frame.world[_HIPS, 2].mean())) \
        * frame.weight / sd_depth
    return _huber_cost(r2) + _huber_cost(np.abs(rz))


class ImageTask(mink.Task):
    """
    Distance in the image between the model's points and the observed ones, and their
    depth relative to the hips, weak; both robust. The target is set every frame.
    """

    def __init__(self, body: Body, camera: Camera, sd_px=None, sd_depth=None,
                 lm_damping: float = 1e-3):
        super().__init__(cost=np.ones(3 * len(SITES)), gain=1.0, lm_damping=lm_damping)
        self.body, self.camera = body, camera
        self.sd_px, self.sd_depth = sd_px, sd_depth
        self.frame = None

    def _evaluate(self, configuration):
        p, j = self.body.points(configuration.q, True, data=configuration.data)
        return _image_residual(p, j, self.frame, self.camera, self.sd_px, self.sd_depth)

    def compute_error(self, configuration):
        return self._evaluate(configuration)[0]

    def compute_jacobian(self, configuration):
        return self._evaluate(configuration)[1]

    def compute_qp_residual(self, configuration):
        return self._weighted_residual(*self._evaluate(configuration))     # once for both


class InertiaTask(mink.Task):
    """
    Distance to the pose predicted from the frames before, so that velocities do not
    jump. mink's PostureTask would leave the root out.
    """

    def __init__(self, body: Body):
        super().__init__(cost=np.zeros(body.nv), gain=1.0)
        self.target = None

    def set_target(self, q_pred, sd=None):
        """q_pred: the predicted pose, None for none; sd: (nv,), metres and radians."""
        self.target = q_pred
        self.cost = np.zeros_like(self.cost) if q_pred is None else 1 / sd

    def compute_error(self, configuration):
        out = np.zeros(configuration.nv)
        if self.target is not None:
            mujoco.mj_differentiatePos(configuration.model, out, 1.0, self.target,
                                       configuration.q)
        return out

    def compute_jacobian(self, configuration):
        return np.eye(configuration.nv)


@dataclass(frozen=True)
class Correction:
    """
    The parameters of correcting poses, see the constants of the same meaning. whole and
    smooth need the frames that follow, so PoseSolver does without them.
    """

    whole: bool               # frames together, else one after the other
    inertia: bool
    limbs: float              # spread of the accelerations, degrees/s²; smaller is steadier
    neck: float
    trunk: float
    root_rot: float
    root_pos: float           # m/s²
    keep: float               # share of the velocity expected to continue
    sd_px: float              # of an image point
    sd_depth: float           # of MediaPipe's depth, metres
    rest: bool
    rest_move: float          # image movement at rest, percent of the torso's length
    smooth: bool
    smooth_s: float           # SD of the weights, seconds
    # The Physical model (lib/modeling/dynamics.py); the Kinematic one ignores these.
    physical: bool            # correct with the Physical model
    mass_inertia: bool        # inertia weighted by the mass matrix
    contacts_mediapipe: bool  # contacts judged from MediaPipe's points, else the Kinematic pose
    contact_sd: float         # feet in contact held on the floor, metres
    force_sd: float           # force from nowhere, body weights (whole take)
    balance_margin: float     # margin of stability kept above, metres (whole take)
    balance_sd: float

    # Field -> constant, in the order of the Settings fields.
    CONSTANTS = {"whole": "CORRECT_WHOLE_TAKE", "inertia": "INERTIA_ON",
                 "limbs": "INERTIA_SD_LIMBS", "neck": "INERTIA_SD_NECK",
                 "trunk": "INERTIA_SD_TRUNK", "root_rot": "INERTIA_SD_ROOT_ROT",
                 "root_pos": "INERTIA_SD_ROOT_POS", "keep": "INERTIA_VELOCITY_KEEP",
                 "sd_px": "IK_SD_PX", "sd_depth": "IK_SD_DEPTH_M", "rest": "REST_ON",
                 "rest_move": "REST_MOVE_PERCENT", "smooth": "SMOOTH_ON",
                 "smooth_s": "SMOOTH_SD_S", "physical": "PHYSICAL_MODEL",
                 "mass_inertia": "PHYS_MASS_INERTIA",
                 "contacts_mediapipe": "PHYS_CONTACTS_MEDIAPIPE", "contact_sd": "PHYS_CONTACT_SD_M",
                 "force_sd": "PHYS_FORCE_SD_BW", "balance_margin": "PHYS_BALANCE_MARGIN_M",
                 "balance_sd": "PHYS_BALANCE_SD_M"}

    @classmethod
    def defaults(cls) -> "Correction":
        return cls.of({name: getattr(C, name) for name in cls.CONSTANTS.values()})

    @classmethod
    def of(cls, values: dict) -> "Correction":
        """values: by name of the constant."""
        return cls(**{field: values[name] for field, name in cls.CONSTANTS.items()})


def _acceleration_sd(body: Body, correction: Correction):
    """(nv,) spread of the accelerations, m/s² and rad/s²."""
    out = np.full(body.nv, math.radians(correction.limbs))
    out[:3], out[3:6] = correction.root_pos, math.radians(correction.root_rot)
    for ball in body.balls:
        if ball.name in ("trunk", "neck"):
            out[ball.dadr:ball.dadr + 3] = math.radians(getattr(correction, ball.name))
    return out


# ----------------------------------------------------------------------------
# Rest: parts of the body that do not move in the image
# ----------------------------------------------------------------------------
# Part -> (image points, the points that they are measured against).
_REST_PARTS = {"torso": (["head"] + [f"{s}_{p}" for s in SIDES for p in ("shoulder", "hip")], ())}
for _side in SIDES:
    _REST_PARTS[f"{_side}_arm"] = (
        [f"{_side}_{p}" for p in ("elbow", "wrist", "hand")], (f"{_side}_shoulder",))
    _REST_PARTS[f"{_side}_leg"] = (
        [f"{_side}_{p}" for p in ("knee", "ankle", "heel", "foot_index")], (f"{_side}_hip",))


def _rest_dofs(body: Body) -> dict:
    """Part -> the degrees of freedom that hold it."""
    out = {name: [] for name in _REST_PARTS}
    out["torso"] += range(6)
    for ball in body.balls:
        part = "torso" if ball.name in ("trunk", "neck") else (
            ball.name.replace("shoulder", "arm").replace("hip", "leg"))
        out[part] += range(ball.dadr, ball.dadr + 3)
    for h, adr in zip(body.hinges, body.hinge_d):
        side, _, joint = body.model.joint(h).name.partition("_")
        out[f"{side}_{'leg' if joint.startswith(('knee', 'ankle')) else 'arm'}"].append(adr)
    return out


def _at_rest(frames, percent: float) -> set:
    """
    The parts that do not move in these frames. A point without enough score does not
    count; a part with none left is not at rest.
    """
    if len(frames) < 2:
        return set()
    px = np.array([f.px for f in frames])                          # (frames, points, 2)
    seen = np.array([f.weight > 0 for f in frames]).all(axis=0)
    at = {name: px[:, SITES.index(name)] for name in SITES}
    shoulders = (at["left_shoulder"] + at["right_shoulder"]) / 2
    hips = (at["left_hip"] + at["right_hip"]) / 2
    torso = float(np.median(np.linalg.norm(shoulders - hips, axis=1)))
    out = set()
    for part, (points, against) in _REST_PARTS.items():
        if not all(seen[SITES.index(n)] for n in against):
            continue
        moves = []
        for name in points:
            if seen[SITES.index(name)]:
                p = at[name] - (at[against[0]] if against else 0)
                # How far it went, without the noise of single frames; the spread keeps
                # a quick shake from passing for rest.
                half = len(p) // 2
                moves.append(np.linalg.norm(p[-half:].mean(axis=0) - p[:half].mean(axis=0)))
                moves.append(np.linalg.norm(p.std(axis=0)))
        if moves and max(moves) < percent / 100 * torso:
            out.add(part)
    return out


def _rest_sd(body: Body):
    """(nv,) spread of the velocities of a part at rest, m/s and rad/s."""
    out = np.full(body.nv, math.radians(C.REST_SD_DEG_S))
    out[:3] = C.REST_SD_M_S
    return out


def _pose_sd(body: Body):
    """Spread of the pose prior, radians: of each ball joint, and of each hinge."""
    def sd(name):
        part = _part(name)
        for key, value in C.FIT_SD_POSE_DEG.items():
            if part.startswith(key):
                return math.radians(value)
        return math.radians(C.FIT_SD_POSE_DEFAULT_DEG)
    return ([sd(ball.name) for ball in body.balls],
            np.array([sd(body.model.joint(h).name) for h in body.hinges]))


def _pose_prior(body: Body, q, sd, jacobian=False):
    """
    Residual (n,) pulling the joint angles to zero, sd being _pose_sd's; with jacobian
    also d / dq (n, nv).
    """
    ball_sd, hinge_sd = sd
    v = [_quat_to_rotvec(q[ball.qadr:ball.qadr + 4]) for ball in body.balls]
    r = np.concatenate([a / s for a, s in zip(v, ball_sd)] + [q[body.hinge_q] * (1 / hinge_sd)])
    if not jacobian:
        return r
    j = np.zeros((len(r), body.nv))
    for k, (ball, a, s) in enumerate(zip(body.balls, v, ball_sd)):
        j[3 * k:3 * k + 3, ball.dadr:ball.dadr + 3] = _right_jacobian_inv(a) / s
    j[3 * len(v) + np.arange(len(body.hinges)), body.hinge_d] = 1 / hinge_sd
    return r, j


def _init_root(body: Body, frame: Frame, camera: Camera):
    """Configuration at the zero pose, put and turned where the torso is seen."""
    w = {name: frame.world[SITES.index(name)] for name in SITES}
    px = {name: frame.px[SITES.index(name)] for name in SITES}
    hips = (w["left_hip"] + w["right_hip"]) / 2
    x = w["left_hip"] - w["right_hip"] + w["left_shoulder"] - w["right_shoulder"]
    y = hips - (w["left_shoulder"] + w["right_shoulder"]) / 2
    y = y / np.linalg.norm(y)
    x = x - (x @ y) * y
    x = x / np.linalg.norm(x)
    rot = np.column_stack([x, y, np.cross(x, y)])

    mid_hip = (px["left_hip"] + px["right_hip"]) / 2
    mid_shoulder = (px["left_shoulder"] + px["right_shoulder"]) / 2
    # Image sizes of torso and shoulders together give the distance, also when
    # one of them is foreshortened.
    torso, width = body.x[LENGTHS.index("torso")], body.x[LENGTHS.index("shoulder_width")]
    size = math.hypot(torso * np.linalg.norm(rot[:2, 1]), width * np.linalg.norm(rot[:2, 0]))
    seen = math.hypot(np.linalg.norm(mid_hip - mid_shoulder),
                      np.linalg.norm(px["left_shoulder"] - px["right_shoulder"]))
    z = camera.f * size / max(seen, 1.0)
    q = body.zero()
    q[:3] = [*((mid_hip - camera.c) * z / camera.f), z]
    mujoco.mju_mat2Quat(q[3:7], rot.ravel())
    return q


# ----------------------------------------------------------------------------
# Other poses of an arm, to start from
# ----------------------------------------------------------------------------
_ARM_SITES = {side: [SITES.index(f"{side}_{part}") for part in ("elbow", "wrist", "hand")]
              for side in SIDES}


def _with_arm(body: Body, q, side, shoulder, elbow=0.0):
    """
    q with an arm at these angles, radians, of the shoulder (Ball.angles) and the elbow; the
    wrist is straight.
    """
    out = q.copy()
    ball = next(b for b in body.balls if b.name == f"{side}_shoulder")
    out[ball.qadr:ball.qadr + 4] = ball.quat(np.asarray(shoulder))
    for h, adr in zip(body.hinges, body.hinge_q):
        name = body.model.joint(h).name
        if name.startswith((f"{side}_elbow", f"{side}_wrist")):
            out[adr] = elbow if name.endswith("elbow_flexion") else 0.0
    return clamp(body, out)


def _arm_off(body: Body, q, frame: Frame, camera: Camera, side) -> bool:
    """Is an arm of q far from where it is seen, in the image or against MediaPipe's depth?"""
    seen = [i for i in _ARM_SITES[side] if frame.weight[i] > 0]
    if not seen:
        return False
    p = body.points(q)
    uv, _ = camera.project(p)
    depth = (p[:, 2] - p[_HIPS, 2].mean()) - (frame.world[:, 2] - frame.world[_HIPS, 2].mean())
    off = _rms(np.linalg.norm(uv[seen] - frame.px[seen], axis=1))
    return bool(off > C.IK_ARM_OFF_PERCENT / 100 * _torso_px(frame)
                or np.abs(depth[seen]).max() > C.IK_ARM_OFF_M)


# ----------------------------------------------------------------------------
# Pose of a frame, the lengths fixed
# ----------------------------------------------------------------------------
class _Ik:
    """Inverse kinematics by mink, for one body and camera."""

    def __init__(self, body: Body, camera: Camera, sd_px=None, sd_depth=None):
        self.body = body
        self.image = ImageTask(body, camera, sd_px, sd_depth)
        self.inertia = InertiaTask(body)
        self.tasks = [self.image, mink.DampingTask(body.model, cost=0.1), self.inertia]
        self.limits = [mink.ConfigurationLimit(body.model), SwingTwistLimit(body)]

    def solve(self, frame, q, iterations):
        """Pose of a frame, starting from q."""
        config = mink.Configuration(self.body.model, q)
        self.image.frame = frame
        for _ in range(iterations):
            try:
                v = mink.solve_ik(config, self.tasks, 1.0, "daqp",
                                  damping=1e-2, limits=self.limits)
            except mink.NoSolutionFound:
                break
            v = np.clip(v, -0.3, 0.3)          # the problem is only locally linear
            config.update(clamp(self.body, self.body.integrate(config.q, v)))
        return config.q.copy()

    def other_arm(self, frame, q, side, share: float):
        """
        The best pose reached from q with an arm in front of the body, None if its cost is
        not below this share of q's.
        """
        def cost(q):
            return _data_cost(self.body.points(q), frame, self.image.camera,
                              self.image.sd_px, self.image.sd_depth)

        self.inertia.set_target(None)        # it would hold the arm where it is
        best, least = None, share * cost(q)
        for raised, flexion in np.radians(C.IK_FORWARD_ARMS_DEG):
            guess = _with_arm(self.body, q, side, (raised, 0.0, 0.0), flexion)
            found = self.solve(frame, guess, C.IK_RETRY_ITERATIONS)
            if np.isfinite(found).all() and cost(found) < least:
                best, least = found, cost(found)
        return best


class PoseSolver:
    """
    Corrects MediaPipe's poses with a person's fitted model: each is replaced by the
    pose of the model that fits it best, so bone lengths are constant and joints stay
    within their limits. Frames must come in order; each starts from the one before and
    is drawn to where the movement so far leads. The poses (q) are those of body, the
    person at C.IK_BODY_M, scale times smaller; results are at the person's own size.
    """

    def __init__(self, model: dict, w: int, h: int, hfov_deg: float,
                 correction: Correction | None = None):
        """model: a kinematic_model block; w, h: frame size in pixels."""
        self.correction = correction or Correction.defaults()
        self.size = np.array([w, h])
        self.camera = Camera(w, h, hfov_deg)
        # Solved at one size for everybody; rounded, so that scaled lengths give the same.
        x = np.array([model["lengths_cm"][k] / 100 for k in LENGTHS])
        self.scale = float(_BODY @ x) / C.IK_BODY_M
        self.body = Body(dict(zip(LENGTHS, np.round(x / self.scale, 9))))
        self._ik = _Ik(self.body, self.camera, self.correction.sd_px, self.correction.sd_depth)
        self.acceleration_sd = _acceleration_sd(self.body, self.correction)
        self.rest_sd, self.rest_dofs = _rest_sd(self.body), _rest_dofs(self.body)
        self.reset()

    def reset(self):
        self.q = None            # pose of the previous frame, None to start afresh
        self.t = None            # and its time
        self.velocity = None     # (nv,) between the two previous frames, None unknown
        self._recent = []        # (time, Frame) of the last C.REST_WINDOW_S
        self._tried = dict.fromkeys(SIDES, -math.inf)    # when an arm was last tried again

    def observed(self, res: PoseResult) -> Frame | None:
        """What a MediaPipe result says, None if there is nothing to correct."""
        if not res.found or res.raw.world is None:
            return None
        idx = [C.MP_JOINT_NAMES.index(name) for name in _JOINTS]
        return _centred(res.raw.xy_norm[idx].astype(float) * self.size,
                        res.raw.world[idx].astype(float), res.raw.score[idx])

    def _still(self, frame: Frame, t: float) -> set:
        """The parts at rest until t; keeps the frame."""
        self._recent = [(at, f) for at, f in self._recent if at >= t - C.REST_WINDOW_S]
        self._recent.append((t, frame))
        if t - self._recent[0][0] < C.REST_WINDOW_S / 2:
            return set()         # too short to tell
        return _at_rest([f for _, f in self._recent], self.correction.rest_move)

    def _predict(self, dt: float | None, still: set):
        """Set the inertia task for a frame dt after the previous one."""
        self._ik.inertia.set_target(None)
        if dt is None:
            return
        step = np.zeros(self.body.nv)
        sd = np.full(self.body.nv, np.inf)
        if self.correction.inertia and self.velocity is not None:
            step = self.velocity * (self.correction.keep * dt)
            sd = self.acceleration_sd * dt ** 2
        for part in still:       # held where it was
            dofs = self.rest_dofs[part]
            step[dofs], sd[dofs] = 0.0, np.minimum(sd[dofs], self.rest_sd[dofs] * dt)
        if np.isfinite(sd).any():
            target = clamp(self.body, self.body.integrate(self.q, step))
            self._ik.inertia.set_target(target, sd)

    def _arms(self, frame: Frame, q, t: float):
        """(q, whether an arm was changed): arms that are far off are tried in other poses."""
        switched, share = False, 1.0 if self.q is None else C.IK_RETRY_SHARE
        for side in SIDES:
            if t - self._tried[side] >= C.IK_RETRY_S and _arm_off(
                    self.body, q, frame, self.camera, side):
                self._tried[side] = t
                other = self._ik.other_arm(frame, q, side, share)
                if other is not None:
                    q, switched = other, True
        return q, switched

    def solve(self, res: PoseResult, t: float) -> PoseResult | None:
        """
        The corrected pose of a MediaPipe result at t seconds, None if there is nothing
        to correct.
        All its points have score 1: the model also places the joints that are hidden.
        World coordinates are the model's metres relative to the mid-hip, with
        MediaPipe's axes; state holds its joint angles.
        """
        start = time.perf_counter()
        frame = self.observed(res)
        if frame is None:
            self.reset()
            return None
        dt = None if self.q is None else t - self.t
        if dt is not None and not 0 < dt <= C.INERTIA_MAX_GAP_S:
            self.velocity, dt = None, None       # nothing can be said about the movement
            self._recent = []
            self._tried = dict.fromkeys(SIDES, -math.inf)
        still = self._still(frame, t) if self.correction.rest else set()
        self._predict(dt, still)
        if self.q is None:
            q = self._ik.solve(frame, _init_root(self.body, frame, self.camera),
                               C.IK_START_ITERATIONS)
        else:
            q = self._ik.solve(frame, self.q, C.IK_ITERATIONS)
        if not np.isfinite(q).all():
            self.reset()
            return None
        q, switched = self._arms(frame, q, t)
        if switched:
            self.velocity = None         # the arm did not move there
        elif dt is not None:
            velocity = np.empty(self.body.nv)
            mujoco.mj_differentiatePos(self.body.model, velocity, dt, self.q, q)
            self.velocity = velocity
        self.q, self.t = q, t
        return self.result(q, start)

    def result(self, q, start: float) -> PoseResult:
        """The pose q as a result; start: perf_counter time its computation began."""
        p = self.body.points(q)
        uv, _ = self.camera.project(p)
        angles = to_state(self.body, q)
        ms = (time.perf_counter() - start) * 1000
        out = to_common(PoseResult(uv / self.size, np.ones(len(SITES)), infer_ms=ms,
                                   world=(p - p[_HIPS].mean(axis=0)) * self.scale),
                        SITES, *self.size)
        out.state = np.array([angles[c] for c in C.STATE_COLUMNS[7:]])
        out.q = np.array(q, float)
        return out


# ----------------------------------------------------------------------------
# Poses of a whole take, the lengths fixed
# ----------------------------------------------------------------------------
def _limits(body: Body, q, margin=0.0):
    """
    (excess, d / dq) of every joint limit that q is within margin of or beyond, radians.
    excess (n,) is negative inside the limit; d / dq is (n, nv).
    """
    rows, jac = [], []

    def add(value, dofs, slope):
        row = np.zeros(body.nv)
        row[dofs] = slope
        rows.append(value)
        jac.append(row)

    angles = q[body.hinge_q]
    for sign, bound in ((1, body.hinge_range[:, 1]), (-1, body.hinge_range[:, 0])):
        excess = sign * (angles - bound)
        for k in np.flatnonzero(excess > -margin):
            add(excess[k], body.hinge_d[k], sign)
    for ball in body.balls:
        at = ball.slopes(q[ball.qadr:ball.qadr + 4])
        if at is None:
            continue
        a, ratio, d, d_ratio = at
        dofs = slice(ball.dadr, ball.dadr + 3)
        found = [(a[2] - ball.hi[2], d[2]), (ball.lo[2] - a[2], -d[2])]    # ends of the twist
        if ratio > 0.1:                                                    # swing cone
            size = float(np.linalg.norm(a[:2]))
            found.insert(0, (size * (1 - 1 / ratio), a[:2] @ d[:2] / size * (1 - 1 / ratio)
                             + size / ratio ** 2 * d_ratio))
        for excess, slope in found:
            if excess > -margin and np.abs(slope).max() < 100:     # else no usable slope
                add(excess, dofs, slope)
    return np.array(rows), np.array(jac).reshape(-1, body.nv)


def _limit_cost(body: Body, q):
    """What q costs for being beyond the joint limits, in SDs, squared."""
    over = np.maximum(_limits(body, q)[0], 0) / math.radians(C.SMOOTH_SD_LIMIT_DEG)
    return float(over @ over)


def _limit_rows(body: Body, q, g):
    """
    Residual (n,) and d / dq (n, nv), in SDs, of the limits that count at q: those it is
    beyond, and those it is at and the gradient pushes it through. g (nv,) is the
    gradient of the rest; each limit that counts adds its own before the next is judged.
    """
    sd = math.radians(C.SMOOTH_SD_LIMIT_DEG)
    excess, jac = _limits(body, q, math.radians(C.SMOOTH_LIMIT_MARGIN_DEG))
    counts, g = [], g.copy()
    for k, (value, row) in enumerate(zip(excess, jac)):
        if value > 0 or row @ g < 0:
            counts.append(k)
            g += max(value, 0.0) * row / sd ** 2
    return np.maximum(excess[counts], 0.0) / sd, jac[counts] / sd


class _Run:
    """
    Consecutive frames without a gap, as one least-squares problem: the image points and
    depths of every frame, and the acceleration at every frame that has two neighbours.
    """

    def __init__(self, solver: PoseSolver, frames, times):
        self.body, self.camera, self.frames = solver.body, solver.camera, frames
        self.correction = solver.correction
        self.dt = np.diff(times)
        self.sd = solver.acceleration_sd
        # Which degrees of freedom are held between a frame and the next one.
        self.held = np.zeros((len(self.dt), self.body.nv), bool)
        self.rest_sd = solver.rest_sd
        if self.correction.rest:
            half = C.REST_WINDOW_S / 2
            still = [_at_rest([f for f, u in zip(frames, times) if abs(u - t) <= half],
                              self.correction.rest_move) for t in times]
            for k, (a, b) in enumerate(zip(still, still[1:])):
                for part in a & b:
                    self.held[k, solver.rest_dofs[part]] = True

    def _velocities(self, qs):
        """(n - 1, nv)"""
        v = np.empty((len(self.dt), self.body.nv))
        for k, dt in enumerate(self.dt):
            mujoco.mj_differentiatePos(self.body.model, v[k], dt, qs[k], qs[k + 1])
        return v

    def _accelerations(self, v):
        """In SDs (n - 2, nv), of the velocities."""
        if not self.correction.inertia:
            return np.zeros((0, self.body.nv))
        return np.diff(v, axis=0) / ((self.dt[1:] + self.dt[:-1]) / 2)[:, None] / self.sd

    def cost(self, qs):
        v = self._velocities(qs)
        total = float(self._acceleration_cost(qs, v)
                      + ((v / self.rest_sd)[self.held] ** 2).sum())
        for q, frame in zip(qs, self.frames):
            p = self.body.points(q)
            total += _data_cost(p, frame, self.camera, self.correction.sd_px,
                                self.correction.sd_depth) + _limit_cost(self.body, q)
        return total + self.extra_cost(qs)

    def _acceleration_cost(self, qs, v):
        """The accelerations' share of the cost; qs for a subclass that weighs them by pose."""
        del qs
        return (self._accelerations(v) ** 2).sum()

    def _acceleration_system(self, qs, v, bands, g):
        """Add the accelerations' share to the bands and J'r; qs as for _acceleration_cost."""
        del qs
        nv = self.body.nv
        for k, acc in enumerate(self._accelerations(v)):
            before, after = self.dt[k], self.dt[k + 1]
            scale = 1 / ((before + after) / 2) / self.sd
            c = np.array([1 / before, -1 / before - 1 / after, 1 / after])[:, None] * scale
            for i in range(3):
                g[k + i] += c[i] * acc
                for j in range(i + 1):
                    bands[k + i, i - j][np.diag_indices(nv)] += c[i] * c[j]

    def extra_cost(self, qs) -> float:
        """Terms a subclass adds (lib/modeling/dynamics.py); none here."""
        del qs
        return 0.0

    def extra_system(self, qs, bands, g):
        """Their share of the bands and J'r, added before the joint limits; none here."""
        del qs, bands, g

    def system(self, qs):
        """Generator, one step per frame; returns the bands of J'J (n, 3, nv, nv) and J'r."""
        n, nv = len(qs), self.body.nv
        bands = np.zeros((n, 3, nv, nv))     # bands[i, d] is the block (i, i - d)
        g = np.zeros((n, nv))
        for i, (q, frame) in enumerate(zip(qs, self.frames)):
            r, a = _image_residual(*self.body.points(q, True), frame, self.camera,
                                   self.correction.sd_px, self.correction.sd_depth)
            bands[i, 0] = a.T @ a
            g[i] = a.T @ r
            yield i
        v = self._velocities(qs)
        for k in range(len(self.dt)):      # parts at rest
            weight = self.held[k] / self.rest_sd ** 2
            g[k + 1] += weight * v[k] / self.dt[k]
            g[k] -= weight * v[k] / self.dt[k]
            on = np.diag(weight / self.dt[k] ** 2)
            bands[k, 0] += on
            bands[k + 1, 0] += on
            bands[k + 1, 1] -= on
        self._acceleration_system(qs, v, bands, g)
        self.extra_system(qs, bands, g)
        # A pose on a limit must not be pushed through it, so that limit counts too.
        for i, q in enumerate(qs):
            r, j = _limit_rows(self.body, q, g[i])
            bands[i, 0] += j.T @ j
            g[i] += j.T @ r
        return bands, g

    @staticmethod
    def solve(bands, g, damping):
        """Step for (J'J + damping) step = -J'r, by block Cholesky."""
        n, _, nv, _ = bands.shape
        low = np.zeros_like(bands)
        y = np.zeros((n, nv))
        for i in range(n):
            diag = bands[i, 0] + np.diag(damping * np.maximum(np.diag(bands[i, 0]), 1e-6) + 1e-9)
            rhs = -g[i]
            if i >= 2:
                low[i, 2] = np.linalg.solve(low[i - 2, 0], bands[i, 2].T).T
                diag = diag - low[i, 2] @ low[i, 2].T
                rhs = rhs - low[i, 2] @ y[i - 2]
            if i >= 1:
                block = bands[i, 1]
                if i >= 2:
                    block = block - low[i, 2] @ low[i - 1, 1].T
                low[i, 1] = np.linalg.solve(low[i - 1, 0], block.T).T
                diag = diag - low[i, 1] @ low[i, 1].T
                rhs = rhs - low[i, 1] @ y[i - 1]
            low[i, 0] = np.linalg.cholesky(diag)
            y[i] = np.linalg.solve(low[i, 0], rhs)
        x = np.zeros((n, nv))
        for i in reversed(range(n)):
            rhs = y[i]
            if i + 1 < n:
                rhs = rhs - low[i + 1, 1].T @ x[i + 1]
            if i + 2 < n:
                rhs = rhs - low[i + 2, 2].T @ x[i + 2]
            x[i] = np.linalg.solve(low[i, 0].T, rhs)
        return x


def _smooth(body: Body, qs, times, sd: float):
    """Poses averaged over time with Gaussian weights; bone lengths stay as they are."""
    times, out = np.asarray(times, float), []
    diff = np.empty(body.nv)
    for i, q in enumerate(qs):
        mean, total = np.zeros(body.nv), 0.0
        first = int(np.searchsorted(times, times[i] - 3 * sd))
        last = int(np.searchsorted(times, times[i] + 3 * sd, side="right"))
        for j in range(first, last):
            weight = math.exp(-0.5 * ((times[j] - times[i]) / sd) ** 2)
            mujoco.mj_differentiatePos(body.model, diff, 1.0, q, qs[j])
            mean += weight * diff
            total += weight
        out.append(clamp(body, body.integrate(q, mean / total)))
    return out


def correct_take(solver: PoseSolver, results, times, make_run=None):
    """
    Generator of (fraction done, text) that returns the corrected pose of every frame of
    a take (None without one), as solver.correction says. It starts from the poses that
    PoseSolver.solve gives; with whole it then fits the frames together, so that those
    after a frame count as well. make_run(solver, frames, times, poses): the problem of a
    run of frames, a _Run by default (lib/modeling/dynamics.py has its own).
    """
    body, n = solver.body, len(results)
    frames = [solver.observed(res) for res in results]
    start = time.perf_counter()
    qs = [None] * n
    try:
        solver.reset()
        for i, res in enumerate(results):
            if solver.solve(res, float(times[i])) is not None:
                qs[i] = solver.q
            yield 0.4 * (i + 1) / n, f"Poses {i + 1} / {n}"
    finally:
        solver.reset()

    runs, at = [], None       # (first, end) of the frames without a gap between them
    for i in range(n + 1):
        joined = (at is not None and i < n and qs[i] is not None
                  and 0 < times[i] - times[i - 1] <= C.INERTIA_MAX_GAP_S)
        if not joined:
            if at is not None and i - at >= 3:
                runs.append((at, i))
            at = i if i < n and qs[i] is not None else None
    correction = solver.correction
    together = correction.whole and (correction.inertia or correction.rest
                                     or make_run is not None)
    for number, (first, end) in enumerate(runs if together else ()):
        if make_run is None:
            run = _Run(solver, frames[first:end], np.asarray(times[first:end]))
        else:
            run = make_run(solver, frames[first:end], np.asarray(times[first:end]),
                           qs[first:end])
        x, damping = qs[first:end], 1e-3
        cost = run.cost(x)
        for step in range(C.SMOOTH_ITERATIONS):
            done = 0.4 + 0.6 * (number + step / C.SMOOTH_ITERATIONS) / len(runs)
            text = f"Smoothing {number + 1} / {len(runs)}, step {step + 1}"
            bands, g = yield from relayed(run.system(x), lambda _: (done, text))
            gain = 0.0
            for _ in range(C.SMOOTH_TRIES):
                dx = run.solve(bands, g, damping)
                new = [body.integrate(q, d) for q, d in zip(x, dx)]
                new_cost = run.cost(new)
                if new_cost < cost:
                    gain = (cost - new_cost) / cost
                    x, cost, damping = new, new_cost, max(damping / 5, 1e-7)
                    break
                damping *= 5
                yield done, text
            if gain < C.SMOOTH_TOLERANCE:
                break
        qs[first:end] = [clamp(body, q) for q in x]
    if correction.smooth:
        for first, end in runs:
            qs[first:end] = _smooth(body, qs[first:end], times[first:end], correction.smooth_s)
    return [None if q is None else solver.result(q, start) for q in qs]


@dataclass(frozen=True)
class Variation:
    """How a generated subject's movement is varied; see C.GENERATED_VARIATIONS. 0: not at all."""

    amplitude: float = 0.0
    offset: float = 0.0
    tempo: float = 0.0
    delay_s: float = 0.0
    wobble: float = 0.0
    wobble_period_s: float = 1.0
    y0_deg: float = 0.0

    @classmethod
    def defaults(cls) -> "Variation":
        return cls(**{k: start for k, (_, start, *_) in C.GENERATED_VARIATIONS.items()})

    def text(self) -> str:
        """The kinds that are on, for the status line."""
        settings = {"wobble_period_s": "wobble"}
        on = [f"{k} {v:g}" for k, v in vars(self).items()
              if v and getattr(self, settings.get(k, k))]
        return ", ".join(on) or "none"


def _joint_groups(body: Body) -> list:
    """Per joint, the indices of its angles in _joint_angles: 3 of a ball joint, 1 of a hinge."""
    groups, at = [], 0
    for _ in body.balls:
        groups.append(np.arange(at, at + 3))
        at += 3
    for _ in body.hinge_q:
        groups.append(np.array([at]))
        at += 1
    return groups


def _joint_angles(body: Body, q):
    """The joint angles of q, radians: each ball's (swing x, swing z, twist), then the hinges."""
    return np.concatenate([ball.angles(q[ball.qadr:ball.qadr + 4]) for ball in body.balls]
                          + [q[body.hinge_q]])


def _with_joint_angles(body: Body, q, angles):
    """q with these joint angles; the root stays."""
    q = np.array(q, float)
    for k, ball in enumerate(body.balls):
        q[ball.qadr:ball.qadr + 4] = ball.quat(angles[3 * k:3 * k + 3])
    q[body.hinge_q] = angles[3 * len(body.balls):]
    return q


def _smooth_curve(rng, s, periods):
    """A random sum of sines of these periods (in the units of s), at s; its peak at most 1."""
    weights = rng.normal(size=len(periods))
    phases = rng.uniform(0, 2 * math.pi, len(periods))
    curve = sum(w * np.sin(2 * math.pi * s / p + f) for w, p, f in zip(weights, periods, phases))
    return curve / max(np.abs(weights).sum(), 1e-12)


def _warped(rng, t, tempo: float):
    """
    The times (n,) that frames at t show when the take is retimed inside: first and last
    stay, and in between the local speed is within about 1 -+ tempo.
    """
    if not tempo or len(t) < 2 or t[-1] <= t[0]:
        return np.array(t, float)
    k = np.arange(1, C.GENERATED_CURVE_TERMS + 1)
    c = rng.normal(size=len(k))
    s = (t - t[0]) / (t[-1] - t[0])
    grid = np.linspace(0, 1, 1001)
    slope = np.abs((c * math.pi * k * np.cos(math.pi * np.outer(grid, k))).sum(axis=1)).max()
    g = (c * np.sin(math.pi * np.outer(s, k))).sum(axis=1) * tempo / max(slope, 1e-12)
    return t[0] + (s + g) * (t[-1] - t[0])


def _sample(t, values, at):
    """values (n, k) at times t, linearly between them, at the times at; held past the ends."""
    return np.column_stack([np.interp(at, t, values[:, j]) for j in range(values.shape[1])])


def _sample_root(t, roots, at):
    """The root (position, quaternion) at the times at, as _sample; the quaternion normalised."""
    roots = np.array(roots, float)
    for k in range(1, len(roots)):          # the same sign throughout, so that it blends
        if roots[k, 3:] @ roots[k - 1, 3:] < 0:
            roots[k, 3:] *= -1
    out = _sample(t, roots, at)
    out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
    return out


def vary_movement(body: Body, qs, times, seed: int, variation: Variation):
    """
    (configurations, shown) of qs (None where there is none) at times, with the movement
    varied as variation says, from seed. Each run of frames without a gap is varied on its
    own; the root is only retimed (tempo); the joint limits are kept, frame by frame. shown:
    per frame, the time of the original movement that it shows (the tempo; NaN without a
    pose), so that what is known of each original frame can follow it.
    """
    rng = np.random.default_rng(seed)
    out = [None if q is None else np.array(q, float) for q in qs]
    at = [i for i, q in enumerate(out) if q is not None]
    shown_all = np.full(len(out), np.nan)
    if not at:
        return out, shown_all
    v = variation
    t = np.asarray(times, float)
    angles = np.array([_joint_angles(body, out[i]) for i in at])
    roots = np.array([out[i][:7] for i in at])
    groups = _joint_groups(body)
    n = angles.shape[1]

    # Drawn once for the whole take, in a fixed order.
    shown = _warped(rng, t[at], v.tempo)
    delays = rng.uniform(-v.delay_s, v.delay_s, len(groups))
    factors = rng.uniform(1 - v.amplitude, 1 + v.amplitude, n)
    offsets = rng.uniform(-v.offset, v.offset, n) * np.ptp(angles, axis=0)
    low, high = C.GENERATED_PERIOD_SPREAD
    wobble = np.column_stack([
        _smooth_curve(rng, t[at], v.wobble_period_s * rng.uniform(low, high,
                                                                  C.GENERATED_CURVE_TERMS))
        for _ in range(n)]) * v.wobble
    mean = angles.mean(axis=0)
    # Another starting pose moved by the take's changes: the same shift on every frame.
    y0 = rng.uniform(-1, 1, n) * math.radians(v.y0_deg)

    # Runs: frames next to each other, without too long a time between them.
    breaks = [k for k in range(1, len(at))
              if at[k] != at[k - 1] + 1 or not 0 < t[at[k]] - t[at[k - 1]] <= C.INERTIA_MAX_GAP_S]
    varied, new_roots = np.empty_like(angles), np.empty_like(roots)
    for first, end in zip([0, *breaks], [*breaks, len(at)]):
        run_t = t[at[first:end]]
        when = shown[first:end]
        new_roots[first:end] = _sample_root(run_t, roots[first:end], when)
        for group, delay in zip(groups, delays):
            varied[first:end, group] = _sample(run_t, angles[first:end][:, group],
                                               when - delay)
    varied = mean + (varied - mean) * factors * (1 + wobble) + offsets + y0
    for k, i in enumerate(at):
        q = _with_joint_angles(body, out[i], varied[k])
        q[:7] = new_roots[k]
        out[i] = clamp(body, q)
    shown_all[at] = shown
    return out, shown_all


def retarget(model: dict, corrected, w: int, h: int, hfov_deg: float, times=None,
             noise_seed=None, variation: Variation | None = None, with_times=False,
             keep=None):
    """
    The corrected poses of a take (PoseResults with q, configurations, or None) on the body
    of another kinematic_model block: the same joint angles and root, other lengths. Both are
    posed at C.IK_BODY_M, so the root of q fits any body. No solving: forward kinematics only.
    With noise_seed, the movement is varied first (vary_movement, at the frames' times).
    with_times: (poses, shown), shown as vary_movement's (times itself without noise).
    keep(body, configurations, times): the Physical model's last step, which holds the feet
    on the floor (dynamics.keeper); None: none, the Kinematic model.
    """
    solver = PoseSolver(model, w, h, hfov_deg)
    start = time.perf_counter()
    qs = [None if c is None else getattr(c, "q", c) for c in corrected]
    if noise_seed is not None:
        qs, shown = vary_movement(solver.body, qs, times, noise_seed,
                                  variation or Variation.defaults())
    else:
        shown = np.where([q is None for q in qs], np.nan, np.asarray(
            times if times is not None else np.arange(len(qs)), float))
    if keep is not None and times is not None:
        qs = keep(solver.body, qs, times)
    poses = [None if q is None else solver.result(q, start) for q in qs]
    return (poses, shown) if with_times else poses


@lru_cache(maxsize=1)
def _angles_body() -> Body:
    """A body to read and set joint angles and limits with; these do not depend on lengths."""
    return Body(dict.fromkeys(LENGTHS, C.IK_BODY_M / 4))


def _slerp(a, b, w: float):
    """The unit quaternion w of the way from a to b, along the shorter arc."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 1 - 1e-9:
        out = a + w * (b - a)
    else:
        angle = math.acos(dot)
        out = (math.sin((1 - w) * angle) * a + math.sin(w * angle) * b) / math.sin(angle)
    return out / np.linalg.norm(out)


def splice(pieces, blend_s: float):
    """
    One movement made of pieces, each (configurations (None where there is none), times) of
    corrected poses (PoseResult.q, at C.IK_BODY_M). Each piece goes on where the last one
    ends: its root moved there, its times following on at its own frame step. At each join,
    the last frames of a piece and the first of the next, blend_s long, are blended into
    one another (ball joints and the root's turn along the shorter arc, hinges and position
    linearly) and kept in the limits. Returns (configurations, times, source): source[k] is
    the ((piece, frame), ...) that frame k is made of, two inside a blend.
    """
    body = _angles_body()
    qs, times, source = [], [], []
    for p, (piece_qs, piece_t) in enumerate(pieces):
        piece_qs = [None if q is None else np.array(q, float) for q in piece_qs]
        piece_t = np.asarray(piece_t, float)
        if not len(piece_qs):
            continue
        step = float(np.median(np.diff(piece_t))) if len(piece_t) > 1 else 1 / C.VIDEO_FPS
        rel = piece_t - piece_t[0]
        if not qs:
            qs, times = piece_qs, list(rel)
            source = [((p, i),) for i in range(len(piece_qs))]
            continue
        b = min(int(round(blend_s / step)), len(qs) - 1, len(piece_qs) - 1) if blend_s > 0 else 0
        b = max(b, 0)
        # The next piece starts where the blend starts: its root moved to that place.
        at = len(qs) - b if b else len(qs) - 1
        here = next((q for q in qs[at::-1] if q is not None), None)
        first = next((q for q in piece_qs if q is not None), None)
        if here is not None and first is not None:
            shift = here[:3] - first[:3]
            piece_qs = [None if q is None else np.concatenate([q[:3] + shift, q[3:]])
                        for q in piece_qs]
        start = len(qs) - b
        for i in range(b):
            k, w = start + i, (i + 1) / (b + 1)
            old, new = qs[k], piece_qs[i]
            if old is None or new is None:
                qs[k] = new if old is None else old
            else:
                q = old + w * (new - old)                   # position and hinges
                q[3:7] = _slerp(old[3:7], new[3:7], w)
                for ball in body.balls:
                    s = slice(ball.qadr, ball.qadr + 4)
                    q[s] = _slerp(old[s], new[s], w)
                qs[k] = clamp(body, q)
            source[k] = source[k] + ((p, i),)
        t0 = times[-1] + step - (rel[b] if b < len(rel) else 0.0)
        times += list(t0 + rel[b:])
        qs += piece_qs[b:]
        source += [((p, i),) for i in range(b, len(piece_qs))]
    return qs, np.array(times, float), source


# ----------------------------------------------------------------------------
# A pose seen from the torso
# ----------------------------------------------------------------------------
def body_length(model: dict) -> float:
    """Metres from the shoulders to the ankles of a kinematic_model block."""
    return float(_BODY @ [model["lengths_cm"][k] for k in LENGTHS]) / 100


def seen_length(positions) -> float:
    """The same of points (n, 18, 3) without a body model: the median, NaN without any."""
    at = {name: positions[:, i] for i, name in enumerate(C.POINT_NAMES)}

    def far(a, b):
        return np.linalg.norm(a - b, axis=1)
    hips = (at["left_hip"] + at["right_hip"]) / 2
    legs = [far(at[f"{s}_hip"], at[f"{s}_knee"]) + far(at[f"{s}_knee"], at[f"{s}_ankle"])
            for s in SIDES]
    length = far(at["neck"], hips) + (legs[0] + legs[1]) / 2
    length = length[np.isfinite(length)]
    return float(np.median(length)) if len(length) else math.nan


def body_relative(pos, length: float):
    """
    The points (18, 3) of a pose with the neck point at 0, the trunk's axes (x to the
    person's left, y down, z backwards) and length (metres) as unit. The axes are those
    of the neck, the shoulders and the mid-hip: in the body model all of them are fixed to
    the trunk.
    """
    at = {name: np.asarray(p, float) for name, p in zip(C.POINT_NAMES, pos)}
    origin = at["neck"]
    y = (at["left_hip"] + at["right_hip"]) / 2 - origin
    y /= np.linalg.norm(y)
    x = at["left_shoulder"] - at["right_shoulder"]
    x -= (x @ y) * y
    x /= np.linalg.norm(x)
    return (np.asarray(pos, float) - origin) @ np.column_stack([x, y, np.cross(x, y)]) / length


def body_yaw(res) -> float | None:
    """
    How far the torso of a PoseResult is turned about the vertical, degrees: 0 facing along
    the camera's axis, positive towards the person's own left, 180 facing away. The mean
    direction of the lines through the hips and through the shoulders. None without a
    pose in metres or where one of these points is missing or unsure.
    """
    if res is None or not res.found or res.pos is None or res.unit != "m":
        return None
    line = np.zeros(2)
    for part in ("hip", "shoulder"):
        left, right = (C.POINT_NAMES.index(f"{side}_{part}") for side in ("left", "right"))
        across = np.asarray(res.pos[left] - res.pos[right], float)[[0, 2]]      # x, z
        size = np.linalg.norm(across)
        if (min(res.score[left], res.score[right]) < np.float32(C.SIGNAL_SCORE_THRESHOLD)
                or not size > 1e-6):      # also not a number
            return None
        line += across / size
    if not np.linalg.norm(line) > 1e-6:
        return None
    return math.degrees(math.atan2(line[1], line[0]))


def yaw_text(name: str, yaw: float | None) -> str:
    """A body_yaw as text. OpenCV's font has no degree sign."""
    if yaw is None:
        return f"{name} -"
    size = round(abs(yaw))
    side = "" if size in (0, 180) else " left" if yaw > 0 else " right"
    return f"{name} {size} deg{side}"


def yaw_lines(original, corrected) -> list:
    """The texts of a frame's poses; none for the corrected one if there is none."""
    lines = [yaw_text("original", body_yaw(original))]
    if corrected is not None:
        lines.append(yaw_text("corrected", body_yaw(corrected)))
    return lines


# ----------------------------------------------------------------------------
# State columns
# ----------------------------------------------------------------------------
def to_state(body: Body, q) -> dict:
    """The values of constants.STATE_COLUMNS for a configuration; held joints are 0."""
    out = dict(zip(C.STATE_COLUMNS[:3], q[:3]))
    root = q[3:7] if q[3] >= 0 else -q[3:7]
    out.update(zip(C.STATE_COLUMNS[3:7], root / np.linalg.norm(root)))
    for ball in body.balls:
        a = np.degrees(ball.angles(q[ball.qadr:ball.qadr + 4]))
        out.update((f"q_{ball.name}_{dof}_deg", v)
                   for dof, v in zip(("swing_x", "swing_y", "twist"), a))
    for h, adr in zip(body.hinges, body.hinge_q):
        out[f"q_{body.model.joint(h).name}_deg"] = math.degrees(q[adr])
    return {name: float(out.get(name, 0.0)) for name in C.STATE_COLUMNS}


# ----------------------------------------------------------------------------
# Reading calibration takes
# ----------------------------------------------------------------------------
class Take:
    """
    The spread frames of a calibration take, out of total, the size of its image and the
    camera's horizontal field of view, None to use the one for all takes (fit's hfov_deg).
    """

    def __init__(self, name, frames, w, h, total, hfov_deg=None):
        self.name, self.frames, self.w, self.h = name, frames, w, h
        self.total, self.hfov_deg = total, hfov_deg


def read_take(path) -> Take:
    """
    A take by its raw CSV. ValueError if it is not a usable MediaPipe take, OSError
    if it cannot be read.
    """
    path = Path(path)
    index = {name: i for i, name in enumerate(_JOINTS)}
    found = {}       # frame -> [px, world, score]
    sizes = []       # image size, from pixels / normalised
    rows = raw_rows(path)
    try:
        for row in rows:
            if row["model"] != C.CALIB_MODEL:
                raise ValueError(f"recorded with {row['model']}, not MediaPipe")
            i = index.get(row["joint"])
            if i is None:
                continue
            px, world, score = found.setdefault(int(row["frame"]), (
                np.full((len(_JOINTS), 2), np.nan), np.full((len(_JOINTS), 3), np.nan),
                np.zeros(len(_JOINTS))))
            px[i] = float(row["x_px"]), float(row["y_px"])
            world[i] = [float(row[f"world_{a}_m"]) for a in "xyz"]
            score[i] = float(row["score"])
            if abs(float(row["x_norm"])) > 0.1 and abs(float(row["y_norm"])) > 0.1:
                sizes.append((px[i, 0] / float(row["x_norm"]),
                              px[i, 1] / float(row["y_norm"])))
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"{path.name}: {err}") from None
    finally:
        rows.close()
    good = [k for k, (px, world, _) in sorted(found.items())
            if np.isfinite(px).all() and np.isfinite(world).all()]
    if len(good) < 2 or not sizes:
        raise ValueError(f"{path.name}: no frames with a person")
    picked = [good[i] for i in
              np.unique(np.linspace(0, len(good) - 1, min(C.FIT_FRAMES, len(good))).astype(int))]
    w, h = np.median(np.array(sizes), axis=0)
    return Take(path.name, [_centred(*found[k]) for k in picked], round(float(w)), round(float(h)),
                len(good))


# ----------------------------------------------------------------------------
# Fitting the lengths
# ----------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _references(path):
    """(measure, reference, sex) -> (mean, sd or None) of the ratio file."""
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["measure"], r["reference"], r["sex"]):
                (float(r["mean"]), float(r["sd"]) if r["sd"] else None)
                for r in csv.DictReader(f)}


def _reference(measure, reference, sex):
    """(mean, SD) for a sex; both sexes pooled when it is neither or not given."""
    table = _references(C.RATIO_REFERENCES)
    m, f = (table[measure, reference, s] for s in "MF")
    if sex in ("male", "female"):
        return m if sex == "male" else f
    return (m[0] + f[0]) / 2, math.sqrt((m[1] ** 2 + f[1] ** 2) / 2 + (m[0] - f[0]) ** 2 / 4)


def literature(sex) -> dict:
    """
    (mean, SD) of the ratio to body of the LENGTHS that the literature has, with
    the shoulder moved from the acromion to the joint centre.
    """
    off = C.ACROMION_OFFSET_RATIO
    shift = {"torso": -off, "upper_arm": -off, "shoulder_width": -off, "neck": off}
    out = {}
    for key in LENGTHS:
        part = _part(key)
        if part in C.GUESSED_RATIOS:
            continue
        mean, sd = _reference(part, "body", sex)
        out[key] = ((mean + shift.get(part, 0.0)) / (1 - off), sd / (1 - off))
    return out


def _percentiles(path):
    """(measure, reference, sex) -> (p5, p95) of the ratio file, where it has them."""
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["measure"], r["reference"], r["sex"]): (float(r["p5"]), float(r["p95"]))
                for r in csv.DictReader(f) if r["p5"] and r["p95"]}


def _reference_range(measure, reference, sex):
    """(p5, p95) of a ratio for a sex; pooled: the pooled mean -+ C.GENERATED_PERCENTILE_Z SDs."""
    if sex in ("male", "female"):
        return _percentiles(C.RATIO_REFERENCES)[measure, reference, "M" if sex == "male" else "F"]
    mean, sd = _reference(measure, reference, sex)
    z = C.GENERATED_PERCENTILE_Z
    return mean - z * sd, mean + z * sd


def literature_range(sex) -> dict:
    """(p5, p95) of the ratio to body of each part that the literature has, shifted as in literature."""
    off = C.ACROMION_OFFSET_RATIO
    shift = {"torso": -off, "upper_arm": -off, "shoulder_width": -off, "neck": off}
    out = {}
    for part in dict.fromkeys(_part(key) for key in LENGTHS):
        if part not in C.GUESSED_RATIOS:
            out[part] = tuple((v + shift.get(part, 0.0)) / (1 - off)
                              for v in _reference_range(part, "body", sex))
    return out


def _stature(sex) -> tuple[float, float]:
    """(mean, SD) of stature in cm; pooled as in _reference."""
    if sex in C.GENERATED_STATURE_CM:
        return C.GENERATED_STATURE_CM[sex]
    (m, ms), (f, fs) = (C.GENERATED_STATURE_CM[s] for s in ("male", "female"))
    return (m + f) / 2, math.sqrt((ms ** 2 + fs ** 2) / 2 + (m - f) ** 2 / 4)


def draw_subject(model: dict, sex, seed: int) -> dict:
    """
    A generated subject: a block like kinematic_model with lengths_cm, body_cm, height_cm,
    sex and seed, which PoseSolver and body_length take. sex: "male", "female", or anything
    else for both pooled. The stature and every length the literature has are drawn on
    their own, uniformly between p5 and p95; the others between C.GENERATED_GUESSED_RANGE
    times those of model, the base person's kinematic_model. Left and right are the same.
    """
    rng = np.random.default_rng(seed)
    mean, sd = _stature(sex)
    z = C.GENERATED_PERCENTILE_Z
    height = float(rng.uniform(mean - z * sd, mean + z * sd))
    body = _typed(height, sex)[0] * 100
    ranges = literature_range(sex)
    low, high = C.GENERATED_GUESSED_RANGE
    cm = {}
    for part in dict.fromkeys(_part(key) for key in LENGTHS):
        keys = [key for key in LENGTHS if _part(key) == part]
        if part in ranges:
            value = rng.uniform(*ranges[part]) * body
        else:
            base = np.mean([model["lengths_cm"][key] for key in keys])
            value = base * rng.uniform(low, high)
        cm.update(dict.fromkeys(keys, float(value)))
    return {"lengths_cm": cm, "body_cm": float(_BODY @ [cm[k] for k in LENGTHS]),
            "height_cm": height, "sex": sex, "seed": seed}


def length_priors(sex) -> dict:
    """(mean, SD) of the ratio to body of every length."""
    known = literature(sex)
    return {key: (known[key][0], math.hypot(known[key][1], C.SD_ENDPOINT_RATIO))
            if key in known else C.GUESSED_RATIOS[_part(key)] for key in LENGTHS}


# body = torso + thigh + shank, the legs averaged.
_BODY = np.zeros(len(LENGTHS))
_BODY[LENGTHS.index("torso")] = 1
for _part_name in ("thigh", "shank"):
    for _side in SIDES:
        _BODY[LENGTHS.index(f"{_part_name}_{_side}")] = 0.5


# From the soles to the ears, standing: body, and the ankles and neck at its ends.
_TO_EARS = _BODY.copy()
for _part_name in ("ankle_height", "neck"):
    _TO_EARS[LENGTHS.index(_part_name)] = 1


def _typed(height_cm, sex):
    """
    (body, its SD, soles to ears) in metres of a person of this height. The literature
    gives body and the part of the height that is above the ears.
    """
    height = height_cm / 100
    mean, sd = _reference("body", "stature", sex)
    crown = mean * (_reference("stature", "body", sex)[0]
                    - _reference("acromialheight", "body", sex)[0]
                    - _reference("neck", "body", sex)[0])
    off = C.ACROMION_OFFSET_RATIO
    return height * mean * (1 - off), height * sd * (1 - off), height * (1 - crown)


def _torso_px(frame):
    """Length of the torso in the image."""
    at = {name: frame.px[SITES.index(name)] for name in SITES}
    return np.linalg.norm(at["left_shoulder"] + at["right_shoulder"]
                          - at["left_hip"] - at["right_hip"]) / 2


def _rms(values) -> float:
    """Root mean square, 0 of none."""
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else 0.0


def _seen_body(takes):
    """body in MediaPipe's own metres: the median over the frames."""
    def at(frame, name):
        return frame.world[SITES.index(name)]
    lengths = []
    for take in takes:
        for f in take.frames:
            shoulders = (at(f, "left_shoulder") + at(f, "right_shoulder")) / 2
            hips = (at(f, "left_hip") + at(f, "right_hip")) / 2
            legs = [np.linalg.norm(at(f, f"{s}_hip") - at(f, f"{s}_knee"))
                    + np.linalg.norm(at(f, f"{s}_knee") - at(f, f"{s}_ankle")) for s in SIDES]
            lengths.append(np.linalg.norm(shoulders - hips) + sum(legs) / 2)
    return float(np.median(lengths))


def _arms(frames) -> list:
    """Share of the upper arms that are down, sideways and overhead in the image."""
    angles = []
    for f in frames:
        for side in SIDES:
            x, y = f.px[SITES.index(f"{side}_elbow")] - f.px[SITES.index(f"{side}_shoulder")]
            angles.append(math.degrees(math.atan2(abs(x), y)))
    down, overhead = C.FIT_ARM_DEG
    a = np.array(angles)
    return [float(np.mean(v)) for v in (a < down, (a >= down) & (a < overhead), a >= overhead)]


def comparison(model: dict) -> list[dict]:
    """
    One dict per length of a kinematic_model block: key, ratio and cm with their
    SDs, the literature's ratio (lit, lit_sd; None if it has none) and z, the
    difference in SDs of the two together. With a typed height, the literature is that of a person of this height: its
    centimetres, divided by this person's body.
    """
    cm, body, ratios, sds = (model[k] for k in ("lengths_cm", "body_cm", "ratios", "ratio_sd"))
    try:
        known = literature(model.get("sex"))
    except (OSError, KeyError, ValueError):
        known = {}
    sd_cm, scale = {k: sds[k] * body for k in LENGTHS}, 1.0
    if known and model.get("body_source") == "height":
        sd_cm = model["sd_cm"]
        scale = 100 * _typed(model["height_cm"], model.get("sex"))[0] / body
    rows = []
    for k in LENGTHS:
        lit, lit_sd = (v if v is None else v * scale for v in known.get(k, (None, None)))
        z = None if lit is None else (cm[k] / body - lit) / math.hypot(lit_sd, sd_cm[k] / body)
        rows.append({"key": k, "ratio": ratios[k], "ratio_sd": sds[k], "cm": cm[k],
                     "sd_cm": sd_cm[k], "lit": lit, "lit_sd": lit_sd, "z": z,
                     "body_cm": body})
    return rows


class _Fit:
    """The least-squares problem: shared lengths x and one configuration per frame."""

    def __init__(self, takes, sex, hfov_deg):
        self.lines = []         # of the log, not handed on yet
        self.items = []         # (frame, camera, weight of the data terms)
        self.torso_px = []      # of each: the median in its take
        for take in takes:
            camera = Camera(take.w, take.h, take.hfov_deg or hfov_deg)
            weight = math.sqrt(min(1.0, C.FIT_EFFECTIVE_FRAMES / len(take.frames)))
            self.items += [(frame, camera, weight) for frame in take.frames]
            torso = float(np.median([_torso_px(frame) for frame in take.frames]))
            self.torso_px += [max(torso, 1.0)] * len(take.frames)
        # Images do not show the scale. It is MediaPipe's, so that its depths fit, and
        # is held there; to_height changes it.
        self.scale = _seen_body(takes)
        priors = np.array([length_priors(sex)[k] for k in LENGTHS])
        self.prior, self.prior_sd = (priors * self.scale).T
        self.body = Body(dict(zip(LENGTHS, self.prior)))
        self.pose_sd = _pose_sd(self.body)

        # Linear terms on the lengths: (row, target, SD).
        self.linear = [(_BODY, self.scale, 1e-3 * self.scale)]
        for part in ("upper_arm", "forearm", "thigh", "shank"):
            row = np.zeros(len(LENGTHS))
            row[LENGTHS.index(f"{part}_left")], row[LENGTHS.index(f"{part}_right")] = 1, -1
            self.linear.append((row, 0.0, C.SD_LEFT_RIGHT_RATIO * self.scale))

    def to_height(self, height_cm, sex):
        """
        Change to the scale of a person of this height, and from now on hold the height.
        body is then only drawn to the literature's. The lengths and poses are to be put
        at that scale by scaled.
        """
        body, body_sd, ears = _typed(height_cm, sex)
        k = body / self.scale
        items = []
        for frame, camera, weight in self.items:
            frame = copy.copy(frame)
            frame.world = frame.world * k
            items.append((frame, camera, weight))
        self.items = items
        self.prior, self.prior_sd = self.prior * k, self.prior_sd * k
        self.linear = [(_BODY, body, body_sd), (_TO_EARS, ears, C.SD_HEIGHT_RATIO * ears)] + [
            (row, target * k, sd * k) for row, target, sd in self.linear[1:]]
        self.scale = body

    @staticmethod
    def scaled(k, x, qs):
        """x and qs, k times as large and as far from the camera."""
        out = [q.copy() for q in qs]
        for q in out:
            q[:3] *= k
        return x * k, out

    def note(self, text: str):
        """Add a line to the log."""
        self.lines.append(text)

    def note_lengths(self, x, sex):
        """Log the ratios of the lengths, and those of the literature, where it has them."""
        known, body = literature(sex), _BODY @ x
        for k, key in enumerate(LENGTHS):
            lit = f"   literature {known[key][0]:.3f}" if key in known else ""
            self.note(f"   {key.replace('_', ' '):<16}{x[k] / body:.3f}{lit}")

    def count_bad(self, x, qs) -> int:
        """How many frames are badly off."""
        self.body.set_lengths(x)
        return sum(self.is_bad(q, i) for i, q in enumerate(qs))

    def length_terms(self, x):
        """Residual and Jacobian of everything that only involves the lengths."""
        r = [(x - self.prior) / self.prior_sd]
        j = [np.diag(1 / self.prior_sd)]
        for row, target, sd in self.linear:
            r.append([(row @ x - target) / sd])
            j.append(row[None] / sd)
        return np.concatenate(r), np.vstack(j)

    def frame_cost(self, q, item):
        frame, camera, weight = item
        prior = _pose_prior(self.body, q, self.pose_sd)
        return weight ** 2 * (_data_cost(self.body.points(q), frame, camera) + prior @ prior
                              + _limit_cost(self.body, q))

    def errors(self, q, i):
        """How far off the points of frame i are in the image, pixels."""
        frame, camera, _ = self.items[i]
        uv, _ = camera.project(self.body.points(q))
        return np.linalg.norm(uv - frame.px, axis=1)[frame.weight > 0]

    def is_bad(self, q, i):
        """Is q not the pose that frame i shows?"""
        return _rms(self.errors(q, i)) > C.FIT_RETRY_PERCENT / 100 * self.torso_px[i]

    def frame_system(self, q, item):
        """Residual and Jacobians (d / dq, d / d lengths) of one frame."""
        frame, camera, weight = item
        nv = self.body.nv
        r, j = _image_residual(*self.body.points(q, True, True), frame, camera)
        prior, jprior = _pose_prior(self.body, q, self.pose_sd, True)
        r, a = np.concatenate([r, prior]), np.vstack([j[:, :nv], jprior])
        over, jlimit = _limit_rows(self.body, q, a.T @ r)
        b = np.zeros((len(r) + len(over), len(LENGTHS)))
        b[:len(j)] = j[:, nv:]
        return (np.concatenate([r, over]) * weight, np.vstack([a, jlimit]) * weight,
                b * weight)

    def eliminated(self, qs, items, damping):
        """
        What frames add to the lengths' normal matrix and right-hand side, the poses
        eliminated (Schur complement), the solved blocks that give the poses' steps, and
        by how much those of the poses alone are expected to lower the cost.
        """
        n = len(LENGTHS)
        s, g, blocks, gain = np.zeros((n, n)), np.zeros(n), [], 0.0
        for q, item in zip(qs, items):
            r, a, b = self.frame_system(q, item)
            aa = a.T @ a
            aa[np.diag_indices_from(aa)] += damping * np.maximum(np.diag(aa), 1e-6) + 1e-9
            ab, ar = a.T @ b, a.T @ r
            solved = np.linalg.solve(aa, np.column_stack([ab, ar]))
            s += b.T @ b - ab.T @ solved[:, :-1]
            g += b.T @ r - ab.T @ solved[:, -1]
            gain += float(ar @ solved[:, -1])
            blocks.append(solved)
        return s, g, blocks, gain

    def normal(self, x, parts):
        """The lengths' normal matrix and right-hand side; parts: (s, g, ...) of the frames."""
        r, j = self.length_terms(x)
        return j.T @ j + sum(p[0] for p in parts), j.T @ r + sum(p[1] for p in parts)


class _Share:
    """
    The part of a fit that a helper process does: poses of single frames, and the length
    steps of the frames that it is given.
    """

    def __init__(self, takes, sex, hfov_deg):
        self.problem = _Fit(takes, sex, hfov_deg)
        self.body = self.problem.body
        self._ik = {}

    def to_height(self, height_cm, sex):
        self.problem.to_height(height_cm, sex)

    def solve(self, x, i, guess, iterations):
        """
        (pose, cost, is it bad) of frame i, reached from guess (None: the torso's place);
        with 0 iterations of the guess itself.
        """
        if not np.array_equal(x, self.body.x):
            self.body.set_lengths(x)
        frame, camera, _ = item = self.problem.items[i]
        q = _init_root(self.body, frame, camera) if guess is None else guess
        if iterations:
            if camera not in self._ik:
                self._ik[camera] = _Ik(self.body, camera)
            q = self._ik[camera].solve(frame, q, iterations)
        return q, self.problem.frame_cost(q, item), self.problem.is_bad(q, i)

    def start(self, x, indices, qs):
        """Take these frames at these poses; their cost."""
        self.items, self.qs = [self.problem.items[i] for i in indices], qs
        self.body.set_lengths(x)
        self.costs = [self.problem.frame_cost(q, item) for q, item in zip(qs, self.items)]
        return sum(self.costs)

    def system(self, x, damping):
        self.body.set_lengths(x)
        s, g, self.blocks, gain = self.problem.eliminated(self.qs, self.items, damping)
        return s, g, gain

    def attempt(self, x, step):
        """
        Cost of the frames after the step of the lengths, x being the new ones. A frame
        whose own step raises its cost much takes less of it, or none, so that it cannot
        stop the others; an arm that crosses the edge of its joint limits overhead does so.
        """
        self.body.set_lengths(x)
        self.new = [self._moved(q, solved, item, cost, step) for q, solved, item, cost
                    in zip(self.qs, self.blocks, self.items, self.costs)]
        return sum(cost for _, cost in self.new)

    def _moved(self, q, solved, item, cost, step):
        """(pose, cost) of a frame after the step of the lengths; cost: the one before."""
        dq = -(solved[:, -1] + solved[:, :-1] @ step)
        best = None
        for share in C.FIT_STEP_SHARES:
            new = self.body.integrate(q, np.clip(share * dq, -0.5, 0.5))
            new_cost = self.problem.frame_cost(new, item)
            if best is None or new_cost < best[1]:
                best = new, new_cost
            if share == 1.0 and new_cost <= C.FIT_STEP_RISE * cost:
                break
        return best

    def accept(self):
        self.qs, self.costs = map(list, zip(*self.new))

    def poses(self):
        """The poses, put inside the limits: during the steps these are only a penalty."""
        return [clamp(self.body, q) for q in self.qs]


def _each(helpers: Helpers, *args):
    """The same arguments for every helper."""
    return [args] * len(helpers)


def _descend(problem: _Fit, helpers: Helpers, x, qs, steps: int, damping: float):
    """
    Generator of the lengths, whether the cost stopped falling, whether it did so
    although there was still something to gain (a stall), and the damping, after each
    step; returns the poses.
    """
    def length_cost(x):
        r, _ = problem.length_terms(x)
        return r @ r

    n = len(helpers)
    shares = [range(k, len(qs), n) for k in range(n)]
    cost = length_cost(x) + sum(helpers.all(
        "start", [(x, share, [qs[i] for i in share]) for share in shares]))
    for number in range(1, steps + 1):
        improved, refused, expected = False, 0, 0.0
        for _ in range(8):
            parts = helpers.all("system", _each(helpers, x, damping))
            s, g = problem.normal(x, parts)
            step = -np.linalg.solve(s + damping * np.diag(np.diag(s)), g)
            if not refused:         # by the least damping: what a step could gain, as a share
                expected = (sum(p[2] for p in parts) - float(g @ step)) / cost
            new_x = np.maximum(x + np.clip(step, -0.05, 0.05), 0.01)
            new_cost = length_cost(new_x) + sum(
                helpers.all("attempt", _each(helpers, new_x, step)))
            if new_cost < cost:
                improved, gain = True, (cost - new_cost) / cost
                helpers.all("accept", _each(helpers))
                change = np.abs(new_x - x)
                most = int(change.argmax())
                problem.note(f"   step {number}: cost {cost:.2f} -> {new_cost:.2f} "
                             f"({-100 * gain:.3f}%)   damping {damping:.1g}   refused {refused}"
                             f"   {LENGTHS[most].replace('_', ' ')} {100 * change[most]:.2f} cm")
                x, cost = new_x, new_cost
                damping = max(damping / 5, 1e-7)
                break
            refused += 1
            damping = min(damping * 5, 1e6)
        stalled = bool(not improved and expected >= C.FIT_STALL_GAIN)
        converged = bool(not stalled and (not improved or gain < 1e-6))
        if not improved:
            problem.note(f"   step {number}: refused {refused} times, cost {cost:.2f}; "
                         f"{100 * expected:.3g}% to gain was expected"
                         + (": STALLED" if stalled else ""))
        yield x, converged, stalled, damping
        if converged or stalled:
            break
    out = [None] * len(qs)
    for share, poses in zip(shares, helpers.all("poses", _each(helpers))):
        for i, q in zip(share, poses):
            out[i] = q
    return out


# Chains for Helpers.run: each job is the arguments of _Share.solve, each answer what it
# returns, (pose, cost, is it bad); at is such an answer.
def _best(x, i, at, guesses):
    """The cheapest pose of frame i: at, or one reached from the guesses."""
    for found in (yield [(x, i, guess, C.IK_START_ITERATIONS) for guess in guesses]):
        if found[1] < at[1]:
            at = found
    return at


def _from_raised(body: Body, x, i, at):
    """The same, the guesses being the pose with raised arms."""
    for side in SIDES:
        at = yield from _best(x, i, at, list(_raised(body, at[0], side)))
    return at


def _take_poses(body: Body, x, indices, count):
    """The first poses of the frames of a take; count(): called after each."""
    starts = yield [(x, i, None, C.IK_START_ITERATIONS) for i in indices]
    out = []
    for i, at in zip(indices, starts):
        if out:                         # a bad start must not be carried along
            found, = yield [(x, i, out[-1], 15)]
            at = min((found, at), key=lambda v: v[1])
        if at[2]:
            at = yield from _from_raised(body, x, i, at)
        out.append(at[0])
        count()
    return out


def _retry_pose(body: Body, x, i, q, guesses):
    """Another pose for the bad frame i, None if there is no better one."""
    first, = yield [(x, i, q, 0)]
    at = yield from _best(x, i, first, guesses)
    if at[2]:
        at = yield from _from_raised(body, x, i, at)
    return None if at is first else at[0]


def _retry(problem: _Fit, helpers: Helpers, x, qs):
    """
    Generator that returns the poses, the bad ones replaced by the best reached from the
    good frames beside them in the take, or else from raised arms; and whether any was
    replaced.
    """
    problem.body.set_lengths(x)
    bad = [problem.is_bad(q, i) for i, q in enumerate(qs)]
    chains, indices = [], np.flatnonzero(bad)
    for i in indices:
        camera = problem.items[i][1]        # each take has its own
        good = [k for k, item in enumerate(problem.items) if item[1] is camera and not bad[k]]
        n = C.FIT_START_FRAMES
        before = [k for k in good if k < i]
        beside = before[max(len(before) - n, 0):] + [k for k in good if k > i][:n]
        chains.append(_retry_pose(problem.body, x, i, qs[i], [qs[k] for k in beside]))
    found = yield from helpers.run("solve", chains)
    out, replaced = list(qs), 0
    for i, q in zip(indices, found):
        if q is not None:
            out[i] = q
            replaced += 1
    problem.note(f"   badly off: {len(indices)} of {len(qs)} frames; another pose for "
                 f"{replaced}, left badly off: {problem.count_bad(x, out)}")
    return out, replaced > 0


def _halton(i: int, base: int) -> float:
    """Number i (from 1) of a sequence that fills 0 to 1 evenly, however many are taken."""
    out, share = 0.0, 1.0
    while i:
        share /= base
        i, digit = divmod(i, base)
        out += share * digit
    return out


def _raised(body: Body, q, side):
    """q with the arm of a side raised, in C.FIT_START_RAISED ways."""
    ranges = (C.FIT_RAISED_DEG, C.FIT_RAISED_DIRECTIONS_DEG, C.FIT_RAISED_TWISTS_DEG)
    for i in range(1, C.FIT_START_RAISED + 1):
        elevation, direction, twist = (math.radians(lo + (hi - lo) * _halton(i, base))
                                       for (lo, hi), base in zip(ranges, (2, 3, 5)))
        yield _with_arm(body, q, side, (
            elevation * math.cos(direction), elevation * math.sin(direction), twist))


def _stage(problem: _Fit, helpers: Helpers, x, qs, start: float, end: float,
           retries: int = 0):
    """
    Generator: yields (fraction done, text), from start to end, and finally returns the
    lengths, the poses, whether the cost stopped falling and whether that was a stall, see
    _descend, after C.FIT_ITERATIONS steps at most. The bad frames get other poses to
    start from up to retries times, with half of the steps that are left before each.
    """
    done, damping, converged, stalled = 0, 1e-2, False, False

    def progress(_=None):
        return start + (end - start) * done / C.FIT_ITERATIONS, f"Lengths, step {done}"

    def stepped(step):
        nonlocal x, converged, stalled, damping, done
        x, converged, stalled, damping = step
        done += 1
        return progress()

    while done < C.FIT_ITERATIONS:
        left = C.FIT_ITERATIONS - done
        qs = yield from relayed(
            _descend(problem, helpers, x, qs, math.ceil(left / 2) if retries else left, damping),
            stepped)
        changed = False
        if retries:
            retries -= 1
            qs, changed = yield from relayed(_retry(problem, helpers, x, qs), progress)
        if changed:
            converged, stalled, damping = False, False, 1e-2
        elif converged or stalled:
            break
    problem.note(f"   badly off at the end: {problem.count_bad(x, qs)} of {len(qs)} frames")
    return x, qs, converged, stalled


def _fit_lengths(problem: _Fit, helpers: Helpers, takes, height_cm, sex, hfov):
    """Generator of fit's progress that returns the lengths, the poses, converged, stalled."""
    x, n, done = problem.prior.copy(), len(problem.items), 0
    for take in takes:
        down, side, over = _arms(take.frames)
        problem.note(f"{take.name}: {len(take.frames)} of {take.total} frames, "
                     f"{take.w} x {take.h} px, field of view "
                     f"{take.hfov_deg or hfov:g}°; arms down "
                     f"{down:.0%}, sideways {side:.0%}, overhead {over:.0%}")
    problem.note(f"Starting poses, {n} frames, {len(helpers)} processes")

    def count():
        nonlocal done
        done += 1

    chains, first = [], 0
    for take in takes:
        indices = range(first, first + len(take.frames))
        chains.append(_take_poses(problem.body, x, indices, count))
        first = indices.stop
    found = yield from relayed(helpers.run("solve", chains), lambda solved: (
        0.3 * min(solved / (2 * n), 1.0), f"Poses {done} / {n}"))
    qs = [q for poses in found for q in poses]

    split = 0.65 if height_cm else 1.0       # of the progress bar
    problem.note(f"   badly off: {problem.count_bad(x, qs)} of {n} frames")
    problem.note("Stage 1: lengths at MediaPipe's scale")
    x, qs, converged, stalled = yield from _stage(problem, helpers, x, qs, 0.3, split,
                                                  C.FIT_RETRY_ROUNDS)
    problem.note_lengths(x, sex)
    if height_cm:
        ears = _typed(height_cm, sex)[2]
        problem.to_height(height_cm, sex)
        helpers.all("to_height", _each(helpers, height_cm, sex))
        x, qs = problem.scaled(ears / (_TO_EARS @ x), x, qs)
        problem.note(f"Stage 2: at the typed height, {height_cm:g} cm")
        x, qs, converged, stalled = yield from _stage(problem, helpers, x, qs, split, 1.0)
        x, qs = problem.scaled(ears / (_TO_EARS @ x), x, qs)      # what is left, exactly
        problem.note_lengths(x, sex)
    return x, qs, converged, stalled


def _with_lines(problem: _Fit, steps):
    """The steps of a generator with the new lines of the log; returns what it returns."""
    def show(step):
        lines, problem.lines = problem.lines, []
        return *step, lines
    return relayed(steps, show)


def fit(takes, height_cm: float | None, sex, hfov_deg: float | None = None):
    """
    Generator: yields (fraction done, text, new lines of the log) and finally returns the
    kinematic model as a dict of plain JSON values (the kinematic_model block of
    subject.json, without its version). ValueError when it cannot be fitted.

    With a height, the model is as tall as that, exactly, the literature adding what is
    above the ears: the lengths are fitted at MediaPipe's scale, scaled to the height,
    and fitted further with the height held. Without one the scale stays MediaPipe's.
    C.FIT_PROCESSES processes do the work; their number does not change the result, but
    for rounding.
    """
    if not takes:
        raise ValueError("no calibration take")
    hfov = C.CAMERA_HFOV_DEG if hfov_deg is None else hfov_deg
    problem = _Fit(takes, sex, hfov)
    body = problem.body

    count = min(C.FIT_PROCESSES, os.cpu_count() or 1, len(problem.items))
    helpers = Helpers(count, "lib.modeling.kinematics:_Share", (takes, sex, hfov))
    try:
        x, qs, converged, stalled = yield from _with_lines(
            problem, _fit_lengths(problem, helpers, takes, height_cm, sex, hfov))
    finally:
        helpers.stop()

    body.set_lengths(x)
    info, _ = problem.normal(x, [problem.eliminated(qs, problem.items, 0.0)[:2]])
    size = float(_BODY @ x)
    ratios = x / size
    j = (np.eye(len(x)) - np.outer(ratios, _BODY)) / size     # d ratios / d lengths
    cov = np.linalg.inv(info)
    sd = np.sqrt(np.diag(j @ cov @ j.T))
    body_cm = size * 100
    # MediaPipe's scale is held, not known: it has no spread.
    sd_cm = np.sqrt(np.diag(cov)) * 100 if height_cm else sd * body_cm
    errors = [problem.errors(q, i) for i, q in enumerate(qs)]
    percent = [100 / torso * e for e, torso in zip(errors, problem.torso_px)]
    # How far the pelvis is from upright, on average: camera tilt and lean together.
    down = np.mean([_rotate_y(q[3:7]) for q in qs], axis=0)
    tilt = math.degrees(math.atan2(down[2], down[1]))
    far = float((np.abs(x - problem.prior) / problem.prior_sd).max())
    model = {
        "created": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "source_takes": [take.name for take in takes],
        "camera_hfov_deg": hfov,
        "take_hfov_deg": [take.hfov_deg or hfov for take in takes],
        "height_cm": height_cm,
        "sex": sex,
        "ratios": {k: round(float(v), 5) for k, v in zip(LENGTHS, ratios)},
        "ratio_sd": {k: round(float(v), 5) for k, v in zip(LENGTHS, sd)},
        "body_cm": round(float(body_cm), 2),
        "body_source": "height" if height_cm else "mediapipe",
        "lengths_cm": {k: round(float(v * body_cm), 2) for k, v in zip(LENGTHS, ratios)},
        "sd_cm": {k: round(float(v), 2) for k, v in zip(LENGTHS, sd_cm)},
        "limits_deg": {k: list(v) for k, v in C.KIN_LIMITS_DEG.items()},
        "rms_px": round(_rms(np.concatenate(errors)), 2),
        # Of the torso's length in the image: all points, and those of the worst frame.
        "rms_percent": round(_rms(np.concatenate(percent)), 2),
        "worst_percent": round(max(map(_rms, percent)), 2),
        "tilt_deg": round(tilt, 1),
        "converged": converged,
        # The steps were refused although there was still something to gain.
        "stalled": stalled,
        # No length is far from the literature's.
        "literature_only": far < C.FIT_LITERATURE_SD,
    }
    problem.note(f"Result: {model['rms_percent']:.2f}% of the torso off, worst frame "
                 f"{model['worst_percent']:.2f}%, {model['rms_px']:.2f} px; "
                 + ("stalled" if stalled else "converged" if converged
                    else "stopped at the step limit")
                 + f"; furthest length {far:.2f} SD from the literature"
                 + (" (the lengths are still the literature's)"
                    if model["literature_only"] else ""))
    yield 1.0, "Done", problem.lines
    return model


def _rotate_y(quat):
    """The body's downward axis in the world."""
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, np.array([0.0, 1.0, 0.0]), quat)
    return out
