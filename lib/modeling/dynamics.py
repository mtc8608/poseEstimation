"""
lib/modeling/dynamics.py

The Physical model of a person: the masses of the body's segments, gravity, the floor,
and the forces and torques of a movement. The Kinematic model (kinematics.PoseSolver)
works without any of it; the Physical correction (PhysicalSolver, correct_take_physical)
adds mass-weighted inertia, foot contact, plausible forces and balance to it.

    segments         mass, centre of mass and inertia of each segment (Dumas et al. 2007)
    dress            puts them on a kinematics.Body, with gravity
    Floor            the floor plane of a take, in the camera's metres
    static_floor     the floor under the person standing still at the start
    Contacts         which heels and toes are on the floor, frame by frame
    Dynamics         centre of mass, balance, ground force and joint torques of poses
    overlay_points   what the overlay "Floor and forces" draws, as image points
    PhysicalSolver   PoseSolver with mass-weighted inertia and the feet held on the floor
    correct_take_physical   correct_take with the Physical terms
    keep_contacts    generated movements with the feet kept where they stand
    keeper           kinematics.retarget's keep for a take's floor

Masses are per kg of body mass (the body weighs 1), so torques come out in N·m per kg
and forces divided by g in body weights. Axes are the camera's, as in kinematics.py:
metres, x right, y down, z away from the camera; "down" is the floor's, not the camera's.

No user interface here, and no file is written. Fixed values are in constants.py.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime

import mink
import mujoco
import numpy as np

import constants as C
from lib.common.worker import relayed
from lib.modeling import kinematics as K

SIDES = K.SIDES
# The points that touch the floor, in the order of the contact columns.
FOOT_SITES = ["left_heel", "left_foot_index", "right_heel", "right_foot_index"]
_FOOT_AT = [K.SITES.index(name) for name in FOOT_SITES]
_FEET = {"left": [0, 1], "right": [2, 3]}

# Dumas's segment frames (X forward, Y up, Z right) to ours at the zero pose (x to the
# person's left, y down, z backwards).
_TO_OURS = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], float)
_MIRROR = np.diag([1.0, 1.0, -1.0])       # their right side to the left


# ----------------------------------------------------------------------------
# Segments
# ----------------------------------------------------------------------------
def _table(sex) -> dict:
    """Dumas's values for a sex; the mean of both for any other."""
    if sex in C.BSIP_DUMAS:
        return {k: (v, C.BSIP_SHOULDER_BELOW_CJC_MM[sex], C.BSIP_TOE_FROM_AJC_MM[sex])
                for k, v in C.BSIP_DUMAS[sex].items()}

    def mean(a, b):
        if isinstance(a, (tuple, list)):
            return tuple(mean(x, y) for x, y in zip(a, b))
        return (a + b) / 2
    f, m = _table("female"), _table("male")
    return {k: mean(f[k], m[k]) for k in f}


def _segment(row, scale: float, side: str | None):
    """(mass, centre of mass (3), inertia (3, 3)) of a table row in our frame, origin at
    Dumas's; scale: metres per millimetre of theirs."""
    length_mm, mass_pct, com_pct, r = row
    length = length_mm * scale
    mass = mass_pct / 100
    com = np.array(com_pct) / 100 * length
    rxx, ryy, rzz, rxy, rxz, ryz = (np.sign(v) * (abs(v) / 100 * length) ** 2 * mass for v in r)
    inertia = np.array([[rxx, rxy, rxz], [rxy, ryy, ryz], [rxz, ryz, rzz]])
    if side == "left":
        com, inertia = _MIRROR @ com, _MIRROR @ inertia @ _MIRROR
    return mass, _TO_OURS @ com, _TO_OURS @ inertia @ _TO_OURS.T


def segments(lengths: dict, sex) -> dict:
    """
    Body name of kinematics.Body -> (mass per kg of body mass, centre of mass (3) and
    inertia about it (3, 3), in the body's frame). lengths: kinematics.LENGTHS in metres.
    The pelvis, torso and head of Dumas share our torso and neck lengths: the torso
    reaches from the hips to the cervical joint centre and down to the shoulders, the head
    up to the ears, which are taken to be as high as its centre of mass.
    """
    t = _table(sex)
    out = {}
    drop, toe = t["torso"][1], t["torso"][2]
    pelvis, torso, head = t["pelvis"][0], t["torso"][0], t["head"][0]
    trunk_scale = lengths["torso"] / (pelvis[0] + torso[0] - drop)
    up = np.array([0, -1.0, 0])
    m, c, i = _segment(pelvis, trunk_scale, None)
    out["pelvis"] = (m, c + up * trunk_scale * pelvis[0], i)
    m, c, i = _segment(torso, trunk_scale, None)
    out["trunk"] = (m, c + up * trunk_scale * (pelvis[0] + torso[0]), i)
    head_scale = lengths["neck"] / (drop + head[2][1] / 100 * head[0])
    m, c, i = _segment(head, head_scale, None)
    out["head"] = (m, c + up * head_scale * drop, i)
    for side in SIDES:
        for part, ours in (("upper_arm", f"upper_arm_{side}"), ("forearm", f"forearm_{side}"),
                           ("thigh", f"thigh_{side}"), ("shank", f"shank_{side}")):
            row = t[part][0]
            out[f"{side}_{part}"] = _segment(row, lengths[ours] / row[0], side)
        row = t["hand"][0]
        out[f"{side}_hand"] = _segment(row, lengths["hand"] / row[0], side)
        row = t["foot"][0]
        foot = math.hypot(lengths["ankle_height"], lengths["foot"])
        out[f"{side}_foot"] = _segment(row, foot / math.hypot(*toe), side)
    return out


def dress(body: K.Body, sex, down=(0.0, 1.0, 0.0), lengths: dict | None = None):
    """
    Give a Body the segments of a person of this sex (masses per kg) and gravity along
    down (camera axes). lengths: kinematics.LENGTHS in metres, else the body's own.
    """
    m, d = body.model, body.data
    lengths = lengths or dict(zip(K.LENGTHS, body.x))
    for name, (mass, com, inertia) in segments(lengths, sex).items():
        bid = m.body(name).id
        values, axes = np.linalg.eigh(inertia)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        m.body_mass[bid] = mass
        m.body_ipos[bid] = com
        m.body_inertia[bid] = np.maximum(values, 1e-9)
        mujoco.mju_mat2Quat(m.body_iquat[bid], axes.ravel())
    down = np.asarray(down, float)
    m.opt.gravity[:] = C.GRAVITY_M_S2 * down / np.linalg.norm(down)
    mujoco.mj_setConst(m, d)


# ----------------------------------------------------------------------------
# The floor
# ----------------------------------------------------------------------------
@dataclass
class Floor:
    """
    A plane in the camera's metres at the person's own size: height(p) = normal · p +
    offset, normal pointing up. method: "static" (static_floor); frames: the poses it was
    fitted to, in window_s (seconds from the start).
    """

    normal: np.ndarray
    offset: float
    method: str = "static"
    frames: int = 0
    model_version: int | None = None
    window_s: tuple | None = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def down(self) -> np.ndarray:
        return -self.normal

    def height(self, p):
        return np.asarray(p, float) @ self.normal + self.offset

    def scaled(self, factor: float) -> "Floor":
        """The same floor for points factor times smaller (the solving size)."""
        return Floor(self.normal, self.offset / factor, self.method, self.frames,
                     self.model_version, self.window_s, self.created)

    def tilt_deg(self) -> float:
        """Angle between the floor's up and the camera's, degrees."""
        return math.degrees(math.acos(float(np.clip(-self.normal[1], -1, 1))))

    def to_dict(self) -> dict:
        return {"normal": [round(float(v), 6) for v in self.normal],
                "offset_m": round(float(self.offset), 6), "method": self.method,
                "frames": int(self.frames), "model_version": self.model_version,
                "window_s": None if self.window_s is None else list(self.window_s),
                "tilt_deg": round(self.tilt_deg(), 2), "created": self.created}

    @classmethod
    def of(cls, data: dict) -> "Floor":
        """From to_dict's form; ValueError if it is not one."""
        try:
            n = np.array(data["normal"], float)
            if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n) > 0.5:
                raise ValueError("normal")
            window = data.get("window_s")
            return cls(n / np.linalg.norm(n), float(data["offset_m"]), str(data.get("method", "")),
                       int(data.get("frames", 0)), data.get("model_version"),
                       None if window is None else tuple(float(v) for v in window),
                       str(data.get("created", "")))
        except (KeyError, TypeError) as e:
            raise ValueError(f"not a floor: {e}") from None


class Contacts:
    """Which FOOT_SITES are on a floor, with C.CONTACT_HYSTERESIS_FRAMES of hysteresis."""

    def __init__(self, floor: Floor):
        self.floor = floor
        self.reset()

    def reset(self):
        self.on = np.zeros(len(FOOT_SITES), bool)
        self._count = np.zeros(len(FOOT_SITES), int)
        self._last = None             # (time, points)

    def update(self, points, t: float):
        """The contacts at a frame: points (4, 3) at the person's size, its time."""
        moves = self._moves(t, points)
        h = self.floor.height(points)
        low = h.min()
        near = (h < C.CONTACT_HEIGHT_M) | ((h <= low + C.CONTACT_HEIGHT_M)
                                           & (low < C.CONTACT_LOWEST_M))
        return self._step(near, moves)

    def update_image(self, world, pixels, depth, f: float, t: float):
        """
        The contacts at a frame from a 2D and 3D pose of the FOOT_SITES that has no place
        in the room (MediaPipe's): world (4, 3) metres about the hips, camera axes; pixels
        (4, 2); depth (4,) metres from the camera; f the focal length in pixels. Speed from
        the move in the image at that depth; height only against the frame's lowest.
        """
        lifted = np.zeros((len(pixels), 3))
        lifted[:, :2] = np.asarray(pixels, float) * (np.asarray(depth, float) / f)[:, None]
        moves = self._moves(t, lifted)
        h = np.asarray(world, float) @ self.floor.normal
        return self._step(h <= h.min() + C.CONTACT_HEIGHT_M, moves)

    def _moves(self, t: float, points):
        """Speed along the floor of each point since the last frame (m/s), None at a start."""
        speed = None
        if self._last is not None:
            dt = t - self._last[0]
            if 0 < dt <= C.INERTIA_MAX_GAP_S:
                moves = points - self._last[1]
                # A move along the line of sight is not seen by one camera: a still foot
                # whose pose slides towards or away from the camera has not moved.
                rays = points / np.maximum(np.linalg.norm(points, axis=1), 1e-9)[:, None]
                moves = moves - np.einsum("ij,ij->i", moves, rays)[:, None] * rays
                moves = moves - (moves @ self.floor.normal)[:, None] * self.floor.normal
                speed = np.linalg.norm(moves, axis=1) / dt
            else:
                self.reset()
        self._last = (t, np.array(points, float))
        return speed

    def _step(self, near, speed):
        """One frame of the hysteresis; speed None: judged on height alone."""
        now = near if speed is None else near & (speed < C.CONTACT_SPEED_M_S)
        changed = now != self.on
        self._count = np.where(changed, self._count + 1, 0)
        flip = self._count >= C.CONTACT_HYSTERESIS_FRAMES
        self.on = np.where(flip, now, self.on)
        self._count[flip] = 0
        return self.on.copy()

    def of_take(self, points, times):
        """(n, 4) contacts of a whole take, points (n, 4, 3) NaN without a pose."""
        self.reset()
        out = np.zeros(points.shape[:2], bool)
        for i, (p, t) in enumerate(zip(points, times)):
            if np.isfinite(p).all():
                out[i] = self.update(p, float(t))
            else:
                self.reset()
        return out


# ----------------------------------------------------------------------------
# Forces and torques
# ----------------------------------------------------------------------------
def _hull(points):
    """Convex hull (counter-clockwise) of 2D points (n, 2)."""
    pts = sorted(map(tuple, np.round(points, 9)))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _inside_distance(hull, p) -> float:
    """Signed distance from p to the edge of a convex polygon: positive inside."""
    if len(hull) == 1:
        return -float(np.linalg.norm(p - hull[0]))
    if len(hull) == 2:
        a, b = hull
        t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        return -float(np.linalg.norm(p - (a + t * (b - a))))
    edges = np.roll(hull, -1, axis=0) - hull
    normals = np.column_stack([edges[:, 1], -edges[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    inside = -np.einsum("ij,ij->i", p - hull, normals)     # how far inside each edge's line
    if (inside >= 0).all():
        return float(inside.min())
    best = math.inf
    for a, e in zip(hull, edges):
        t = np.clip((p - a) @ e / max(e @ e, 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * e))))
    return -best


def _nearest_on(hull, p):
    """The point of a convex polygon (its edge) nearest to p, 2D."""
    if len(hull) == 1:
        return hull[0]
    best, out = math.inf, hull[0]
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        e = b - a
        t = np.clip((p - a) @ e / max(e @ e, 1e-12), 0, 1)
        q = a + t * e
        if np.linalg.norm(p - q) < best:
            best, out = float(np.linalg.norm(p - q)), q
    return out


def _floor_axes(normal):
    """Two unit vectors along the floor."""
    a = np.cross(normal, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(normal, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    return np.vstack([a, np.cross(normal, a)])


def support_margin(points_on, xcom, floor: Floor) -> float:
    """Signed distance (m) of a point to the support area of the feet points on the
    floor, widened by C.FOOT_HALF_WIDTH_M; NaN without any."""
    if not len(points_on):
        return math.nan
    axes = _floor_axes(floor.normal)
    flat = np.asarray(points_on, float) @ axes.T
    circle = np.array([[math.cos(a), math.sin(a)] for a in np.linspace(0, 2 * math.pi, 12,
                                                                        endpoint=False)])
    widened = (flat[:, None, :] + C.FOOT_HALF_WIDTH_M * circle[None]).reshape(-1, 2)
    return _inside_distance(_hull(widened), np.asarray(xcom, float) @ axes.T)


class Dynamics:
    """
    Forces and torques of a person's poses, by inverse dynamics on a body of their own
    size with Dumas's segments: centre of mass, margin of stability, ground force split
    between the feet in contact, joint torques about the joint angles, the residual force
    and moment that the floor cannot give, and the pelvis's height. Poses are the
    configurations of a PoseSolver (at C.IK_BODY_M); scale is the solver's.
    """

    def __init__(self, model: dict, sex, floor: Floor):
        x = np.array([model["lengths_cm"][k] / 100 for k in K.LENGTHS])
        self.scale = float(K._BODY @ x) / C.IK_BODY_M
        self.length = self.scale * C.IK_BODY_M              # shoulders to ankles, metres
        self.body = K.Body(dict(zip(K.LENGTHS, x)))
        self.floor = floor
        dress(self.body, sex, floor.down)
        m = self.body.model
        self.data = mujoco.MjData(m)
        self.root = m.body("pelvis").id
        self.foot_sites = [m.site(name).id for name in FOOT_SITES]
        self.foot_bodies = [m.site_bodyid[s] for s in self.foot_sites]
        self.torque_index = self._torque_index()
        self._recent = []               # Live: (time, q) of the last frames
        self._pelvis = []               # Live: pelvis heights so far
        self.contacts = Contacts(floor)
        self.floor_centre = None        # where the drawn floor is placed (place_floor)

    def place_floor(self, qs, times):
        """
        Fix where the overlay draws the floor, once for the take: under the median pelvis
        of the poses in the floor's window (the person standing still), else of the first
        pose. qs: a solver's configurations (None without a pose); times as the floor's.
        """
        window = self.floor.window_s or (-np.inf, np.inf)
        picked = [q for q, t in zip(qs, times) if q is not None and window[0] <= t < window[1]]
        picked = picked or [q for q in qs if q is not None][:1]
        if picked:
            pelvis = np.median([self.true(q)[:3] for q in picked], axis=0)
            self.floor_centre = pelvis - self.floor.height(pelvis) * self.floor.normal

    def _torque_index(self):
        """Per C.DYNAMICS_TORQUES: ("ball", Ball, k) or ("hinge", dof) or None (held)."""
        out = []
        for name in C.DYNAMICS_TORQUES:
            found = None
            for ball in self.body.balls:
                for k, dof in enumerate(("swing_x", "swing_y", "twist")):
                    if name == f"tau_{ball.name}_{dof}":
                        found = ("ball", ball, k)
            for h, adr in zip(self.body.hinges, self.body.hinge_d):
                if name == f"tau_{self.body.model.joint(h).name}":
                    found = ("hinge", adr)
            out.append(found)
        return out

    def true(self, q):
        """A solver's configuration at the person's size."""
        out = np.array(q, float)
        out[:3] *= self.scale
        return out

    def points(self, q_true):
        """FOOT_SITES (4, 3) of a configuration at the person's size."""
        return self.body.points(q_true)[_FOOT_AT]

    def frame(self, q, v, a, contacts) -> np.ndarray:
        """C.DYNAMICS_COLUMNS of a pose: configuration (at the person's size), velocity,
        acceleration (nv,) and contacts (4,) bool. Pelvis height not yet relative."""
        m, d = self.body.model, self.data
        d.qpos[:], d.qvel[:], d.qacc[:] = q, v, a
        mujoco.mj_inverse(m, d)
        mujoco.mj_subtreeVel(m, d)
        f = d.qfrc_inverse.copy()
        g = C.GRAVITY_M_S2
        out = dict.fromkeys(C.DYNAMICS_COLUMNS, math.nan)
        com = d.subtree_com[self.root].copy()
        com_v = d.subtree_linvel[self.root].copy()
        n = self.floor.normal
        out.update(com_x_m=com[0], com_y_m=com[1], com_z_m=com[2],
                   com_height_m=float(self.floor.height(com)))
        feet = d.site_xpos[self.foot_sites].copy()
        for name, on in zip(C.DYNAMICS_COLUMNS[13:17], contacts):
            out[name] = float(on)

        # The ground force: the root's force, at the centre of pressure that gives the root's
        # moment as well (kept inside the support area), shared by the feet in contact.
        force = f[:3]
        down = [side for side in SIDES if contacts[_FEET[side]].any()]
        tau = f.copy()
        cop = np.full(3, np.nan)
        if down:
            on = np.asarray(contacts, bool)
            cop, twist = self._pressure_centre(d, force, feet[on])
            centres = {s: feet[_FEET[s]][contacts[_FEET[s]]].mean(axis=0) for s in down}
            if len(down) == 2:
                flat = np.eye(3) - np.outer(n, n)
                dist = {s: np.linalg.norm(flat @ (centres[s] - cop)) for s in down}
                total = sum(dist.values())
                share = ({s: dist[[o for o in down if o != s][0]] / total for s in down}
                         if total > 1e-9 else dict.fromkeys(down, 0.5))
            else:
                share = {down[0]: 1.0}
            # Each foot's force acts at its centre moved by the same shift, so that together
            # they act at the centre of pressure.
            shift = cop - sum(share[s] * centres[s] for s in down)
            jac, jrot = np.empty((3, m.nv)), np.empty((3, m.nv))
            for s in down:
                foot_body = self.foot_bodies[_FEET[s][0]]
                mujoco.mj_jac(m, d, jac, jrot, centres[s] + shift, foot_body)
                tau -= jac.T @ (share[s] * force) + jrot.T @ (share[s] * twist * n)
            grf = force
        else:
            grf = np.zeros(3)
        out.update(grf_x_bw=grf[0] / g, grf_y_bw=grf[1] / g, grf_z_bw=grf[2] / g,
                   grf_vertical_bw=float(grf @ n) / g,
                   grf_horizontal_bw=float(np.linalg.norm(grf - (grf @ n) * n)) / g,
                   cop_x_m=cop[0], cop_y_m=cop[1], cop_z_m=cop[2],
                   residual_force_bw=float(np.linalg.norm(tau[:3])) / g,
                   residual_moment_nm_kg=float(np.linalg.norm(tau[3:6])))

        # Balance: the extrapolated centre of mass against the support area.
        height = float(self.floor.height(com))
        if down and height > 0.05:
            xcom = com + com_v / math.sqrt(g / height)
            on = feet[np.asarray(contacts, bool)]
            out["margin_m"] = support_margin(on, xcom, self.floor)

        # Joint torques about the joint angles: tau_angles = D^-T tau_local.
        for name, where in zip(C.DYNAMICS_TORQUES, self.torque_index):
            if where is None:
                out[name] = 0.0
            elif where[0] == "hinge":
                out[name] = float(tau[where[1]])
        for ball in self.body.balls:
            at = ball.slopes(q[ball.qadr:ball.qadr + 4])
            local = tau[ball.dadr:ball.dadr + 3]
            try:
                angles = np.linalg.solve(at[2].T, local) if at is not None else None
            except np.linalg.LinAlgError:
                angles = None
            for k, dof in enumerate(("swing_x", "swing_y", "twist")):
                out[f"tau_{ball.name}_{dof}"] = math.nan if angles is None else float(angles[k])

        out["pelvis_height"] = float(self.floor.height(q[:3])) / self.length
        out["pelvis_vertical_speed"] = float(v[:3] @ n) / self.length
        return np.array([out[c] for c in C.DYNAMICS_COLUMNS], float)

    def _pressure_centre(self, d, force, feet_on):
        """
        (centre of pressure (3,), free moment about the floor's up) of the ground force:
        the point p on the floor and the moment mu with (p - o) x force + mu n equal to the
        moment the root needs about its origin o, by least squares; p is then moved into the
        support area of feet_on, if outside, and mu taken again.
        """
        n = self.floor.normal
        o = d.xpos[self.root]
        need = d.xmat[self.root].reshape(3, 3) @ d.qfrc_inverse[3:6]
        axes = _floor_axes(n)
        p0 = o - self.floor.height(o) * n
        a = np.column_stack([-np.cross(force, axes[0]), -np.cross(force, axes[1]), n])
        b = need + np.cross(force, p0 - o)
        try:
            u, w, _ = np.linalg.lstsq(a, b, rcond=None)[0]
            p = p0 + u * axes[0] + w * axes[1]
        except np.linalg.LinAlgError:
            p = feet_on.mean(axis=0)
        p = p - self.floor.height(p) * n
        flat = feet_on @ axes.T
        hull = _hull(flat) if len(flat) else flat
        at = p @ axes.T
        if len(hull) and _inside_distance(hull, at) < 0:       # into the area of the points
            at = _nearest_on(hull, at)
            p = p0 + (at - p0 @ axes.T) @ axes
        mu = float(n @ (need - np.cross(p - o, force)))
        return p, mu

    # -- a whole take --------------------------------------------------------
    def of_take(self, qs, times):
        """
        C.DYNAMICS_COLUMNS of every frame of a take (None without a pose): qs are a solver's
        configurations (None where there is none). Velocities and accelerations by central
        differences of the poses smoothed with C.DYN_SMOOTH_SD_S, per run without a gap;
        runs shorter than 3 frames have none. Pelvis height relative to its median.
        """
        times = np.asarray(times, float)
        out = [None] * len(qs)
        body = self.body
        for first, end in _runs(qs, times):
            t = times[first:end]
            run = [self.true(q) for q in qs[first:end]]
            if C.DYN_SMOOTH_SD_S > 0:
                run = K._smooth(body, run, t, C.DYN_SMOOTH_SD_S)
            v, a = _derivatives(body, run, t)
            points = np.array([self.points(q) for q in run])
            contacts = self.contacts.of_take(points, t)
            for k, q in enumerate(run):
                out[first + k] = self.frame(q, v[k], a[k], contacts[k])
        _relative_pelvis(out)
        return out

    # -- Live ----------------------------------------------------------------
    def live(self, q, t: float):
        """The dynamics of the newest pose at t, from the last C.DYN_LIVE_FRAMES; None until
        there are three without a gap. q None: none, and the history starts again."""
        if q is None:
            self._recent = []
            self.contacts.reset()
            return None
        if self._recent and not 0 < t - self._recent[-1][0] <= C.INERTIA_MAX_GAP_S:
            self._recent = []
            self.contacts.reset()
        q = self.true(q)
        self._recent = (self._recent + [(t, q)])[-C.DYN_LIVE_FRAMES:]
        contacts = self.contacts.update(self.points(q), t)
        if len(self._recent) < 3:
            return None
        v, a = _causal_derivatives(self.body, self._recent)
        row = self.frame(q, v, a, contacts)
        at = C.DYNAMICS_COLUMNS.index("pelvis_height")
        self._pelvis.append(row[at])
        row[at] -= float(np.median(self._pelvis[-int(60 * C.VIDEO_FPS):]))
        return row

    def reset_live(self):
        self._recent, self._pelvis = [], []
        self.contacts.reset()


def _runs(qs, times):
    """(first, end) of the frames with a pose and no gap between them, 3 frames or more."""
    out, at = [], None
    n = len(qs)
    for i in range(n + 1):
        joined = (at is not None and i < n and qs[i] is not None
                  and 0 < times[i] - times[i - 1] <= C.INERTIA_MAX_GAP_S)
        if not joined:
            if at is not None and i - at >= 3:
                out.append((at, i))
            at = i if i < n and qs[i] is not None else None
    return out


def _derivatives(body: K.Body, qs, times):
    """Velocities and accelerations (n, nv) of a run, by central differences."""
    n, nv = len(qs), body.nv
    dt = np.diff(times)
    step = np.empty((n - 1, nv))
    for k in range(n - 1):
        mujoco.mj_differentiatePos(body.model, step[k], dt[k], qs[k], qs[k + 1])
    v, a = np.empty((n, nv)), np.zeros((n, nv))
    v[0], v[-1] = step[0], step[-1]
    v[1:-1] = (step[:-1] * dt[1:, None] + step[1:] * dt[:-1, None]) / (dt[:-1] + dt[1:])[:, None]
    a[1:-1] = (step[1:] - step[:-1]) / ((dt[:-1] + dt[1:]) / 2)[:, None]
    a[0], a[-1] = a[1], a[-2]
    return v, a


def _causal_derivatives(body: K.Body, recent):
    """Velocity and acceleration at the newest of [(time, q)], by a quadratic fitted to them
    in the tangent space at the newest pose."""
    t_last, q_last = recent[-1]
    t = np.array([u for u, _ in recent]) - t_last
    x = np.empty((len(recent), body.nv))
    for k, (_, q) in enumerate(recent):
        mujoco.mj_differentiatePos(body.model, x[k], 1.0, q_last, q)
    design = np.column_stack([np.ones_like(t), t, t ** 2])
    coef, *_ = np.linalg.lstsq(design, x, rcond=None)
    return coef[1], 2 * coef[2]


def _relative_pelvis(rows):
    at = C.DYNAMICS_COLUMNS.index("pelvis_height")
    heights = [r[at] for r in rows if r is not None and np.isfinite(r[at])]
    if heights:
        median = float(np.median(heights))
        for r in rows:
            if r is not None:
                r[at] -= median


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def body_up(body: K.Body, q) -> np.ndarray:
    """The up (camera axes) of a standing configuration: ankles to shoulders."""
    p = body.points(q)
    at = K.SITES.index
    ankles = (p[at("left_ankle")] + p[at("right_ankle")]) / 2
    shoulders = (p[at("left_shoulder")] + p[at("right_shoulder")]) / 2
    return _unit(shoulders - ankles)


def static_floor(model: dict, qs, times, version=None) -> Floor | None:
    """
    The floor under a person who stands still, from a solver's Kinematic configurations
    (None without a pose) and their times from the start (take or click): in the first of
    C.FLOOR_STATIC_WINDOWS_S with C.FLOOR_MIN_FRAMES poses, its up the mean ankles-to-
    shoulders and its height the median of the heel and toe points. None in none.
    """
    x = np.array([model["lengths_cm"][k] / 100 for k in K.LENGTHS])
    scale = float(K._BODY @ x) / C.IK_BODY_M
    body = K.Body(dict(zip(K.LENGTHS, x)))
    times = np.asarray(times, float)
    for start, end in C.FLOOR_STATIC_WINDOWS_S:
        picked = [np.array(q, float) for q, t in zip(qs, times)
                  if q is not None and start <= t < end]
        if len(picked) < C.FLOOR_MIN_FRAMES:
            continue
        ups, points = [], []
        for q in picked:
            q[:3] *= scale
            ups.append(body_up(body, q))
            points.append(body.points(q)[_FOOT_AT])
        normal = _unit(np.mean(ups, axis=0))
        offset = -float(np.median(np.concatenate(points) @ normal))
        return Floor(normal, offset, "static", len(picked), version, (start, end))
    return None


# ----------------------------------------------------------------------------
# The overlay
# ----------------------------------------------------------------------------
def overlay_points(dyn: Dynamics, q, row, camera: K.Camera, size) -> dict:
    """
    What the overlay draws for a pose, as normalised image points: "floor" the corners of
    the floor's patch (the part in front of the camera), "com" and "com_floor", "cop" and
    "grf_tip" (the ground force's arrow), "contacts" the feet points on the floor. q: a
    solver's configuration; row: its C.DYNAMICS_COLUMNS or None.
    """
    size = np.asarray(size, float)
    floor = dyn.floor
    q = dyn.true(q)
    pelvis = q[:3]
    out = {}

    def norm(p):
        uv, _ = camera.project(np.atleast_2d(np.asarray(p, float)))
        return (uv / size).astype(np.float32)

    axes = _floor_axes(floor.normal)
    centre = (dyn.floor_centre if dyn.floor_centre is not None
              else pelvis - floor.height(pelvis) * floor.normal)
    forward = axes[0] if abs(axes[0][2]) >= abs(axes[1][2]) else axes[1]
    forward = forward if forward[2] > 0 else -forward          # away from the camera
    side = np.cross(floor.normal, forward)
    # From the camera's near distance to behind the person, along the floor.
    near_s = (C.FLOOR_NEAR_M - centre[2]) / forward[2] if abs(forward[2]) > 1e-6 else -3.0
    corners = [centre + forward * s + side * w for s, w in (
        (near_s, -C.FLOOR_HALF_WIDTH_M), (near_s, C.FLOOR_HALF_WIDTH_M),
        (C.FLOOR_BEHIND_M, C.FLOOR_HALF_WIDTH_M), (C.FLOOR_BEHIND_M, -C.FLOOR_HALF_WIDTH_M))]
    poly = _clip_near(np.array(corners), C.FLOOR_NEAR_M / 2)
    if len(poly) >= 3:
        out["floor"] = norm(poly)
    if row is not None:
        get = dict(zip(C.DYNAMICS_COLUMNS, row))
        com = np.array([get["com_x_m"], get["com_y_m"], get["com_z_m"]])
        if np.isfinite(com).all():
            out["com"] = norm(com)[0]
            out["com_floor"] = norm(com - floor.height(com) * floor.normal)[0]
        cop = np.array([get["cop_x_m"], get["cop_y_m"], get["cop_z_m"]])
        grf = np.array([get["grf_x_bw"], get["grf_y_bw"], get["grf_z_bw"]])
        if np.isfinite(cop).all() and np.isfinite(grf).all():
            out["cop"] = norm(cop)[0]
            out["grf_tip"] = norm(cop + grf * C.GRF_ARROW_M_PER_BW)[0]    # the push on the body
        on = np.array([get[c] for c in C.DYNAMICS_COLUMNS[13:17]]) > 0.5
        if on.any():
            out["contacts"] = norm(dyn.points(q)[on])
    return out


def _clip_near(poly, z_min):
    """A polygon (n, 3) clipped to z >= z_min (in front of the camera)."""
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        if a[2] >= z_min:
            out.append(a)
        if (a[2] >= z_min) != (b[2] >= z_min):
            t = (z_min - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


# ----------------------------------------------------------------------------
# The Physical correction
# ----------------------------------------------------------------------------
def _mass_matrix(body: K.Body, data, q):
    """The mass matrix (nv, nv) at q, normalised by blocks (root position, root turn, joints)
    to about 1 on its diagonal, so that the inertia SDs keep their meaning."""
    m = body.model
    data.qpos[:] = q
    mujoco.mj_kinematics(m, data)
    mujoco.mj_comPos(m, data)
    mujoco.mj_crb(m, data)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, data, full)
    diag = np.diag(full).copy()
    scale = np.empty(m.nv)
    for block in (slice(0, 3), slice(3, 6), slice(6, m.nv)):
        scale[block] = math.sqrt(max(float(diag[block].mean()), 1e-12))
    return full / np.outer(scale, scale)


def _root_factor(full, cost):
    """(k, nv) with factor.T @ factor = diag(cost) @ full @ diag(cost)."""
    weight = cost[:, None] * full * cost[None, :]
    values, vectors = np.linalg.eigh((weight + weight.T) / 2)
    return (vectors * np.sqrt(np.maximum(values, 0))).T


class MassInertiaTask(K.InertiaTask):
    """InertiaTask with its per-axis weights coupled by the (normalised) mass matrix: what
    moves much mass is held more than what moves little, and joints that move the same mass
    are held together."""

    def __init__(self, body: K.Body):
        super().__init__(body)
        self.body = body
        self.data = mujoco.MjData(body.model)

    def compute_qp_residual(self, configuration):
        error = self.compute_error(configuration)
        if self.target is None or not np.any(self.cost):
            zero = np.zeros((1, configuration.nv))
            return zero, np.zeros(1), 0.0
        full = _mass_matrix(self.body, self.data, configuration.q)
        factor = _root_factor(full, np.where(np.isfinite(self.cost), self.cost, 0.0))
        weighted_error = factor @ (-self.gain * error)
        mu = self.lm_damping * float(weighted_error @ weighted_error)
        return factor, weighted_error, mu


class FloorTask(mink.Task):
    """Feet points in contact held at their anchors on the floor: their height, and how far
    they slid along it, within sd (metres at the solving size)."""

    def __init__(self, body: K.Body, floor: Floor, sd: float):
        super().__init__(cost=np.ones(1), gain=1.0)
        self.body, self.floor, self.sd = body, floor, sd
        self.anchors = {}               # index in FOOT_SITES -> anchor (3,)
        self.axes = _floor_axes(floor.normal)

    def rows(self, q, data=None):
        """Residual (k,) and d / dq (k, nv) of the anchored points."""
        if not self.anchors:
            return np.zeros(0), np.zeros((0, self.body.nv))
        p, j = self.body.points(q, True, data=data)
        r, jac = [], []
        for k, anchor in self.anchors.items():
            at = _FOOT_AT[k]
            r += [self.floor.height(p[at]), *(self.axes @ (p[at] - anchor))]
            jac += [self.floor.normal @ j[at], *(self.axes @ j[at])]
        return np.array(r) / self.sd, np.array(jac) / self.sd

    def compute_qp_residual(self, configuration):
        r, jac = self.rows(configuration.q, configuration.data)
        if not len(r):
            return np.zeros((1, configuration.nv)), np.zeros(1), 0.0
        return jac, -r, 0.0

    def compute_error(self, configuration):
        return self.rows(configuration.q, configuration.data)[0]

    def compute_jacobian(self, configuration):
        return self.rows(configuration.q, configuration.data)[1]


class FloorLimit(mink.Limit):
    """No foot point below the floor, to first order."""

    def __init__(self, body: K.Body, floor: Floor):
        self.body, self.floor = body, floor

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        p, j = self.body.points(configuration.q, True, data=configuration.data)
        heights = self.floor.height(p[_FOOT_AT])
        g = np.array([-self.floor.normal @ j[at] for at in _FOOT_AT])
        return mink.Constraint(G=g, h=np.maximum(heights, 0.0))


class PhysicalSolver(K.PoseSolver):
    """
    PoseSolver of the Physical model: its body has Dumas's segments and gravity; the
    inertia is weighted by the mass matrix (correction.mass_inertia); with a floor, feet
    points in contact are held where they touched it and no point goes below it. Without a
    floor (Live, before one is fitted) only the inertia differs. sex: the person's.
    Contacts are judged apart from its own poses, which they pull on: from a Kinematic
    PoseSolver of the same frames (shadow), or from MediaPipe's points
    (correction.contacts_mediapipe), when the shadow only runs while fitting is set (a
    floor is being fitted to its poses). kinematic_q: the shadow's pose of the last frame,
    None if it did not run. judged: when a dict, the contacts of every frame by its time
    (correct_take_physical sets it, for the whole take).
    """

    def __init__(self, model: dict, w: int, h: int, hfov_deg: float,
                 correction: K.Correction | None = None, sex=None, floor: Floor | None = None):
        super().__init__(model, w, h, hfov_deg, correction)
        self.sex = sex
        dress(self.body, sex)
        if self.correction.mass_inertia:
            mass = MassInertiaTask(self.body)
            self._ik.tasks[self._ik.tasks.index(self._ik.inertia)] = mass
            self._ik.inertia = mass
        self._base_limits = list(self._ik.limits)
        self.shadow = K.PoseSolver(model, w, h, hfov_deg, self.correction)
        self._fitting = False
        self.kinematic_q = None
        self._feet_mp = [C.MP_JOINT_NAMES.index(name) for name in FOOT_SITES]
        self.judged = None
        self.floor = None
        self.set_floor(floor)

    @property
    def fitting(self) -> bool:
        return self._fitting

    @fitting.setter
    def fitting(self, on: bool):
        if on and not self._fitting and self.correction.contacts_mediapipe:
            self.shadow.reset()          # it did not follow the frames before
        self._fitting = on

    def set_floor(self, floor: Floor | None):
        """Use this floor (the person's size), None for none."""
        self.floor = floor
        self._ik.tasks = [t for t in self._ik.tasks if not isinstance(t, FloorTask)]
        self._ik.limits = list(self._base_limits)
        self.floor_task, self.contacts = None, None
        if floor is not None:
            dress(self.body, self.sex, floor.down)
            small = floor.scaled(self.scale)
            self.floor_task = FloorTask(self.body, small, self.correction.contact_sd / self.scale)
            self._ik.tasks.append(self.floor_task)
            self._ik.limits.append(FloorLimit(self.body, small))
            self.contacts = Contacts(floor)

    def reset(self):
        super().reset()
        if getattr(self, "shadow", None) is not None:
            self.shadow.reset()
            self.kinematic_q = None
        if getattr(self, "contacts", None) is not None:
            self.contacts.reset()
            self.floor_task.anchors = {}

    def _judge(self, res, t: float):
        """The contacts of this frame, None if they cannot be told."""
        if not self.correction.contacts_mediapipe:
            if self.kinematic_q is None:
                return None
            return self.contacts.update(self.shadow.body.points(self.kinematic_q)[_FOOT_AT]
                                        * self.scale, t)
        raw = res.raw
        if raw is None or raw.world is None or self.q is None:
            return None
        depth = self.body.points(self.q)[_FOOT_AT, 2] * self.scale
        pixels = raw.xy_norm[self._feet_mp].astype(float) * self.size
        return self.contacts.update_image(raw.world[self._feet_mp].astype(float), pixels,
                                          depth, self.camera.f, t)

    def solve(self, res, t: float):
        out = super().solve(res, t)
        self.kinematic_q = None
        if not self.correction.contacts_mediapipe or self._fitting:
            if self.shadow.solve(res, t) is not None:
                self.kinematic_q = self.shadow.q
        if self.contacts is None:
            return out
        on = self._judge(res, t)
        if on is not None and self.q is not None and out is not None:
            p = self.body.points(self.q)[_FOOT_AT]
            small = self.floor_task.floor
            anchors = {}
            for k in np.flatnonzero(on):
                anchors[k] = self.floor_task.anchors.get(k, p[k] - small.height(p[k]) * small.normal)
            self.floor_task.anchors = anchors
            if self.judged is not None:
                self.judged[t] = on
        return out

    def make_run(self, solver, frames, times, qs):
        """kinematics.correct_take's problem of a run, with the Physical terms."""
        return _PhysRun(solver, frames, times, qs)


def correct_take_physical(solver: PhysicalSolver, results, times):
    """kinematics.correct_take with the Physical solver and terms (a generator, as it);
    the whole take keeps the contacts judged frame by frame."""
    solver.judged = {}
    try:
        return (yield from K.correct_take(solver, results, times, make_run=solver.make_run))
    finally:
        solver.judged = None


def _anchors(points, contacts, floor: Floor):
    """(n, 4, 3) the place each point in contact is held at: the mean of its places on the
    floor over its time in contact; NaN where not in contact."""
    out = np.full(points.shape, np.nan)
    for k in range(points.shape[1]):
        on = contacts[:, k]
        i = 0
        while i < len(on):
            if not on[i]:
                i += 1
                continue
            j = i
            while j < len(on) and on[j]:
                j += 1
            flat = points[i:j, k] - floor.height(points[i:j, k])[:, None] * floor.normal
            out[i:j, k] = flat.mean(axis=0)
            i = j
    return out


class _PhysRun(K._Run):
    """
    kinematics._Run with the Physical terms: accelerations weighted by the mass matrix;
    feet in contact held at their anchors and no foot point below the floor; the force from
    nowhere (in flight) and a pulling floor penalised; the margin of stability kept above
    correction.balance_margin while both feet are down.
    """

    def __init__(self, solver: PhysicalSolver, frames, times, qs):
        super().__init__(solver, frames, times)
        self.solver = solver
        self.times = np.asarray(times, float)
        self.data = mujoco.MjData(self.body.model)
        self.floor = solver.floor
        self.dyn = None
        if self.floor is not None:
            small = self.floor.scaled(solver.scale)
            self.small = small
            pts = np.array([self.body.points(q)[_FOOT_AT] for q in qs]) * solver.scale
            judged = solver.judged or {}
            none = np.zeros(len(FOOT_SITES), bool)
            self.contacts = np.array([judged.get(float(t), none) for t in self.times])
            self.anchors = _anchors(pts / solver.scale, self.contacts, small)
            self.sd_contact = solver.correction.contact_sd / solver.scale
            self.dyn = _TrueBody(solver, self.floor)

    # -- accelerations weighted by mass ----------------------------------------
    def _weights(self, qs):
        return [_mass_matrix(self.body, self.data, q) for q in qs]

    def _acceleration_cost(self, qs, v):
        if not self.correction.mass_inertia:
            return super()._acceleration_cost(qs, v)
        acc = self._accelerations(v)
        weights = self._weights(qs)
        return sum(float(a @ weights[k + 1] @ a) for k, a in enumerate(acc))

    def _acceleration_system(self, qs, v, bands, g):
        if not self.correction.mass_inertia:
            return super()._acceleration_system(qs, v, bands, g)
        weights = self._weights(qs)
        for k, acc in enumerate(self._accelerations(v)):
            w = weights[k + 1]
            before, after = self.dt[k], self.dt[k + 1]
            scale = 1 / ((before + after) / 2) / self.sd
            c = np.array([1 / before, -1 / before - 1 / after, 1 / after])[:, None] * scale
            for i in range(3):
                g[k + i] += c[i] * (w @ acc)
                for j in range(i + 1):
                    bands[k + i, i - j] += c[i][:, None] * w * c[j][None, :]

    # -- the floor, forces and balance -------------------------------------------
    def _frame_rows(self, i, q):
        """Residual and d / dq of the rows of one frame: contacts and penetration."""
        r, jac = [], []
        if self.floor is None:
            return np.zeros(0), np.zeros((0, self.body.nv))
        p, j = self.body.points(q, True)
        heights = self.small.height(p[_FOOT_AT])
        axes = _floor_axes(self.small.normal)
        for k, at in enumerate(_FOOT_AT):
            anchor = self.anchors[i, k]
            if np.isfinite(anchor).all():
                r += [heights[k], *(axes @ (p[at] - anchor))]
                jac += [self.small.normal @ j[at], *(axes @ j[at])]
            elif heights[k] < 0:
                r.append(heights[k])
                jac.append(self.small.normal @ j[at])
        if not r:
            return np.zeros(0), np.zeros((0, self.body.nv))
        return np.array(r) / self.sd_contact, np.array(jac) / self.sd_contact

    def _middle_rows(self, k, qs):
        """Residual and d / d(q[k-1], q[k], q[k+1]) (3 blocks of (m, nv)) of frame k's
        force and balance rows."""
        if self.dyn is None:
            return None
        return self.dyn.rows(k, qs, self.times, self.contacts[k], self.correction)

    def extra_cost(self, qs) -> float:
        total = 0.0
        if self.floor is None:
            return total
        for i, q in enumerate(qs):
            r, _ = self._frame_rows(i, q)
            total += float(r @ r)
        for k in range(1, len(qs) - 1):
            rows = self._middle_rows(k, qs)
            if rows is not None:
                total += float(rows[0] @ rows[0])
        return total

    def extra_system(self, qs, bands, g):
        if self.floor is None:
            return
        for i, q in enumerate(qs):
            r, j = self._frame_rows(i, q)
            if len(r):
                bands[i, 0] += j.T @ j
                g[i] += j.T @ r
        for k in range(1, len(qs) - 1):
            rows = self._middle_rows(k, qs)
            if rows is None or not len(rows[0]):
                continue
            r, blocks = rows
            frames = (k - 1, k, k + 1)
            for a in range(3):
                g[frames[a]] += blocks[a].T @ r
                for b in range(a + 1):
                    bands[frames[a], a - b] += blocks[a].T @ blocks[b]


class _TrueBody:
    """Inverse dynamics of a solver's poses on a body of the person's own size, with the
    derivatives the whole-take problem needs."""

    def __init__(self, solver: PhysicalSolver, floor: Floor):
        x = solver.body.x * solver.scale
        self.body = K.Body(dict(zip(K.LENGTHS, x)))
        dress(self.body, solver.sex, floor.down)
        self.scale, self.floor = solver.scale, floor
        self.data = mujoco.MjData(self.body.model)
        self.root = self.body.model.body("pelvis").id
        nv = self.body.nv
        self.columns = np.ones(nv)          # d true / d solver coordinates
        self.columns[:3] = solver.scale
        self.d = [np.zeros((nv, nv)) for _ in range(3)]

    def _true(self, q):
        out = np.array(q, float)
        out[:3] *= self.scale
        return out

    def rows(self, k, qs, times, contacts, correction):
        """(residual (m,), [d / d q[k-1], d / d q[k], d / d q[k+1]] (m, nv) each) of frame k."""
        m, d = self.body.model, self.data
        nv = m.nv
        q0, q1, q2 = (self._true(q) for q in qs[k - 1:k + 2])
        dt0, dt1 = times[k] - times[k - 1], times[k + 1] - times[k]
        s0, s1 = np.empty(nv), np.empty(nv)
        mujoco.mj_differentiatePos(m, s0, dt0, q0, q1)
        mujoco.mj_differentiatePos(m, s1, dt1, q1, q2)
        v = (s0 * dt1 + s1 * dt0) / (dt0 + dt1)
        a = (s1 - s0) / ((dt0 + dt1) / 2)
        d.qpos[:], d.qvel[:], d.qacc[:] = q1, v, a
        mujoco.mj_inverse(m, d)
        f = d.qfrc_inverse.copy()
        mujoco.mjd_inverseFD(m, d, 1e-6, False, *self.d, None, None, None, None)
        dfdq, dfdv, dfda = (x.T for x in self.d)
        # Velocity and acceleration as linear in the three poses, as kinematics._Run does.
        wv = (-dt1 / (dt0 * (dt0 + dt1)), dt1 / (dt0 * (dt0 + dt1)) - dt0 / (dt1 * (dt0 + dt1)),
              dt0 / (dt1 * (dt0 + dt1)))
        wa = np.array([1 / dt0, -1 / dt0 - 1 / dt1, 1 / dt1]) * 2 / (dt0 + dt1)
        blocks = [(dfdv * wv[i] + dfda * wa[i] + (dfdq if i == 1 else 0)) * self.columns
                  for i in range(3)]
        g, n = C.GRAVITY_M_S2, self.floor.normal
        r, jac = [], [[], [], []]
        sd_force = correction.force_sd * g
        if not np.asarray(contacts).any():          # in flight: no force from anywhere
            r += list(f[:3] / sd_force)
            for i in range(3):
                jac[i] += list(blocks[i][:3] / sd_force)
        else:
            up = float(f[:3] @ n)
            if up < 0:                               # the floor cannot pull
                r.append(up / sd_force)
                for i in range(3):
                    jac[i].append(n @ blocks[i][:3] / sd_force)
            both = all(np.asarray(contacts)[_FEET[s]].any() for s in SIDES)
            if both:
                row = self._balance(k, qs, times, contacts, correction, v)
                if row is not None:
                    r.append(row[0])
                    for i in range(3):
                        jac[i].append(row[1][i])
        if not r:
            return np.zeros(0), [np.zeros((0, nv))] * 3
        return np.array(r), [np.array(x).reshape(len(r), nv) for x in jac]

    def _balance(self, k, qs, times, contacts, correction, v):
        """(residual, [3 rows (nv,)]) of the margin below correction.balance_margin, None if
        it is above."""
        m, d = self.body.model, self.data
        coms, jacs = [], []
        for q in qs[k - 1:k + 2]:
            d.qpos[:] = self._true(q)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            jc = np.empty((3, m.nv))
            mujoco.mj_jacSubtreeCom(m, d, jc, self.root)
            coms.append(d.subtree_com[self.root].copy())
            jacs.append(jc * self.columns)
        feet = self.body.points(self._true(qs[k]))[_FOOT_AT][np.asarray(contacts, bool)]
        height = float(self.floor.height(coms[1]))
        if height <= 0.05:
            return None
        omega = math.sqrt(C.GRAVITY_M_S2 / height)
        span = times[k + 1] - times[k - 1]
        xcom = coms[1] + (coms[2] - coms[0]) / span / omega
        margin = support_margin(feet, xcom, self.floor)
        if not np.isfinite(margin) or margin >= correction.balance_margin:
            return None
        axes = _floor_axes(self.floor.normal)
        grad = np.zeros(3)
        for e in axes:            # d margin / d xcom along the floor, numerically
            step = 1e-3
            grad += e * (support_margin(feet, xcom + step * e, self.floor)
                         - support_margin(feet, xcom - step * e, self.floor)) / (2 * step)
        sd = correction.balance_sd
        dx = [-jacs[0] / span / omega, jacs[1], jacs[2] / span / omega]
        return (correction.balance_margin - margin) / sd, [-(grad @ x) / sd for x in dx]


# ----------------------------------------------------------------------------
# Generated movements
# ----------------------------------------------------------------------------
def keep_contacts(body: K.Body, qs, contacts, floor: Floor, sd: float | None = None):
    """
    A generated movement (configurations of body, at the solving size, None where there is
    none) with its feet points kept where they touch the floor: per frame, a solve that
    moves the root and the legs as little as it can while the points in contact (contacts
    (n, 4) bool) stay at their anchors on floor (at the solving size) and none goes below.
    """
    if not len(qs):
        return qs
    sd = sd or C.PHYS_CONTACT_SD_M
    task = FloorTask(body, floor, sd)
    posture = K.InertiaTask(body)
    legs = np.full(body.nv, math.radians(1.0))        # held: the upper body
    legs[:3], legs[3:6] = 0.05, math.radians(5.0)
    for ball in body.balls:
        if ball.name.endswith("_hip"):
            legs[ball.dadr:ball.dadr + 3] = math.radians(10.0)
    for h, adr in zip(body.hinges, body.hinge_d):
        if body.model.joint(h).name.endswith(("knee_flexion", "ankle_flexion", "ankle_inversion")):
            legs[adr] = math.radians(10.0)
    tasks = [posture, task, mink.DampingTask(body.model, cost=0.1)]
    limits = [mink.ConfigurationLimit(body.model), K.SwingTwistLimit(body), FloorLimit(body, floor)]
    out = []
    anchors = {}
    for i, q in enumerate(qs):
        if q is None:
            out.append(None)
            anchors = {}
            continue
        q = np.array(q, float)
        p = body.points(q)[_FOOT_AT]
        on = np.asarray(contacts[i], bool)
        anchors = {k: anchors.get(k, p[k] - floor.height(p[k]) * floor.normal)
                   for k in np.flatnonzero(on)}
        task.anchors = anchors
        posture.set_target(q, legs)
        config = mink.Configuration(body.model, q)
        for _ in range(C.IK_ITERATIONS * 2):
            try:
                v = mink.solve_ik(config, tasks, 1.0, "daqp", damping=1e-2, limits=limits)
            except mink.NoSolutionFound:
                break
            v = np.clip(v, -0.3, 0.3)
            config.update(K.clamp(body, body.integrate(config.q, v)))
        out.append(config.q.copy())
    return out


def keeper(floor: Floor | None, source_model: dict):
    """
    kinematics.retarget's keep for the poses of a take with this floor (the person of
    source_model's size): contacts judged on the generated movement at the source's size,
    then keep_contacts. None without a floor.
    """
    if floor is None:
        return None
    x = np.array([source_model["lengths_cm"][k] / 100 for k in K.LENGTHS])
    scale = float(K._BODY @ x) / C.IK_BODY_M
    small = floor.scaled(scale)

    def keep(body, qs, times):
        points = np.array([np.full((len(FOOT_SITES), 3), np.nan) if q is None
                           else body.points(np.asarray(q, float))[_FOOT_AT] * scale for q in qs])
        contacts = Contacts(floor).of_take(points, np.asarray(times, float))
        return keep_contacts(body, qs, contacts, small, C.PHYS_CONTACT_SD_M / scale)
    return keep
