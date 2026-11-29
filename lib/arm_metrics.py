"""
lib/arm_metrics.py

    elbow_angle_deg  angle between upper arm and forearm
    ArmTracker       wrist/elbow world position, elbow angle, wrist speed

All fixed values come from constants.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import constants as C
from lib.utils import Ema

if TYPE_CHECKING:   # type hint only; keeps MediaPipe and LiteRT out of this import
    from lib.models import PoseResult


# ----------------------------------------------------------------------------
# Arm metrics: wrist and elbow position, elbow angle, wrist speed
# ----------------------------------------------------------------------------
def elbow_angle_deg(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float:
    """Angle at the elbow between upper arm and forearm; 180 = straight arm."""
    u = shoulder - elbow
    v = wrist - elbow
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    cos = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


class ArmTracker:
    """
    Per-frame arm metrics from a PoseResult in the common layout.

    Positions are PoseResult.pos: world metres, or image pixels with z = NaN
    for a 2D model. In pixels the angle and speed are those of the projection
    on the image: the angle is only right when the arm is parallel to it.

    update() returns {side: {"wrist": (3,), "elbow": (3,), "angle": deg,
    "speed": units/s}} for side in constants.ARM_SIDES. Anything whose joints are
    missing or below ARM_SCORE_THRESHOLD is NaN. Speed is the wrist
    displacement between consecutive valid frames divided by the time step,
    smoothed with an EMA; the EMA restarts after a gap.
    """

    def __init__(self, alpha: float = C.SPEED_EMA_ALPHA):
        self._alpha = alpha
        self.reset()

    def reset(self):
        self._speed = {s: Ema(self._alpha) for s in C.ARM_SIDES}
        self._prev = {s: None for s in C.ARM_SIDES}   # (t_s, wrist xyz) or None

    def update(self, t_s: float, res: PoseResult) -> dict:
        nan3 = np.full(3, np.nan)
        have = res.found and res.pos is not None
        dims = 3 if res.unit == "m" else 2      # a 2D model has no z
        out = {}
        for side in C.ARM_SIDES:
            i_sh, i_el, i_wr = C.ARM_JOINT_IDX[side]

            def get(i):
                if have and res.score[i] >= C.ARM_SCORE_THRESHOLD:
                    return res.pos[i].astype(np.float64)
                return None

            sh, el, wr = get(i_sh), get(i_el), get(i_wr)
            angle = (elbow_angle_deg(sh[:dims], el[:dims], wr[:dims])
                     if sh is not None and el is not None and wr is not None
                     else float("nan"))

            speed = float("nan")
            prev = self._prev[side]
            if wr is None:
                self._prev[side] = None
                self._speed[side].value = None      # restart smoothing after a gap
            else:
                if prev is not None and t_s > prev[0]:
                    raw = float(np.linalg.norm((wr - prev[1])[:dims]) / (t_s - prev[0]))
                    speed = self._speed[side].update(raw)
                self._prev[side] = (t_s, wr)

            out[side] = {
                "wrist": wr if wr is not None else nan3,
                "elbow": el if el is not None else nan3,
                "angle": angle,
                "speed": speed,
            }
        return out
