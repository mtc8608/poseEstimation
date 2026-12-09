"""
lib/ui/signals.py

What can be plotted over time, and its values:

    Signal   one thing that can be plotted
    SIGNALS  all of them, by id
    axis_label  the text of an axis with some of them
    History  the poses of the frames so far, original and corrected, with their forces
    Track    one version's poses over a stretch of frames
    margin_s how long before a curve's start the smoothing of a speed must begin
    curve    the values of a signal over a track
    summary  how smooth a signal is over a track

All fixed values come from constants.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import constants as C
from lib.common.smoothing import Ema

if TYPE_CHECKING:   # type hint only; keeps MediaPipe and LiteRT out of this import
    from lib.modeling.models import PoseResult


# ----------------------------------------------------------------------------
# The signals
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Signal:
    id: str
    label: str
    region: str          # key of constants.SIGNAL_REGIONS
    category: str        # key of constants.SIGNAL_CATEGORIES
    quantity: str        # a key of _AXIS_LABELS
    has_original: bool   # False: only the body model has it


def _region(name: str) -> str:
    """Region of a point or joint name."""
    side, _, part = name.partition("_")
    if side not in ("left", "right"):
        return "centre"
    return f"{side}_{'arm' if part.startswith(C.SIGNAL_ARM_PARTS) else 'leg'}"


def _all_signals() -> dict[str, Signal]:
    out = []
    for point in C.POINT_NAMES:
        for quantity in ("x", "y", "z", "speed"):
            out.append(Signal(f"{point}.{quantity}", f"{point} {quantity}".replace("_", " "),
                              _region(point), "speed" if quantity == "speed" else "position",
                              quantity, True))
    for joint in C.SIGNAL_ANGLES:
        out.append(Signal(f"{joint}.angle", f"{joint} angle".replace("_", " "),
                          _region(joint), "angle", "angle", True))
    for column in C.STATE_COLUMNS[7:]:       # without the root
        name = column.removeprefix("q_").removesuffix("_deg")
        out.append(Signal(column, name.replace("_", " "), _region(name),
                          "state", "state", False))
    for column in C.DYNAMICS_TORQUES:
        name = column.removeprefix("tau_")
        out.append(Signal(column, f"{name} torque".replace("_", " "), _region(name),
                          "dynamics", "torque", False))
    for column, (label, quantity) in C.SIGNAL_DYNAMICS.items():
        out.append(Signal(column, label, "centre", "dynamics", quantity, False))
    return {s.id: s for s in out}


SIGNALS = _all_signals()

# quantity -> (text on an axis, its unit) with metres and, if it differs, with pixels.
_AXIS_LABELS = {
    "x": (("x (m)", "m"), ("x (px)", "px")),
    "y": (("y (m, down)", "m"), ("y (px, down)", "px")),
    "z": (("z (m)", "m"), ("z (none in 2D)", "")),
    "speed": (("speed (m/s)", "m/s"), ("speed (px/s)", "px/s")),
    "angle": (("angle (°)", "°"), ("angle (°, 2D)", "°")),
    "state": (("model joint angle (°)", "°"),) * 2,
    "torque": (("torque (N·m/kg)", "N·m/kg"),) * 2,
    "force": (("force (body weights)", "BW"),) * 2,
    "height": (("height (m)", "m"),) * 2,
    "body_length": (("pelvis height (body lengths)", "BL"),) * 2,
    "body_speed": (("pelvis speed (body lengths/s)", "BL/s"),) * 2,
}


# Forces and torques with the person's mass (History.mass_kg), instead of per kg.
_ABSOLUTE_LABELS = {"torque": ("torque (N·m)", "N·m"), "force": ("force (N)", "N")}


def axis_label(ids, unit: str, absolute: bool = False) -> str:
    """The text of an axis with these signals: their quantity, or the units of several.
    absolute: forces and torques with the person's mass."""
    labels = [_ABSOLUTE_LABELS[SIGNALS[key].quantity]
              if absolute and SIGNALS[key].quantity in _ABSOLUTE_LABELS
              else _AXIS_LABELS[SIGNALS[key].quantity][unit != "m"] for key in ids]
    texts = list(dict.fromkeys(text for text, _ in labels))
    if len(texts) == 1:
        return texts[0]
    return ", ".join(dict.fromkeys(u for _, u in labels if u))


# ----------------------------------------------------------------------------
# Poses over time
# ----------------------------------------------------------------------------
class Track(NamedTuple):
    t: np.ndarray        # (N,) seconds
    pos: np.ndarray      # (N, 18, 3) PoseResult.pos, NaN without a pose
    score: np.ndarray    # (N, 18), 0 without a pose
    state: np.ndarray    # (N, 32) PoseResult.state, NaN without one
    dynamics: np.ndarray  # (N, len(C.DYNAMICS_COLUMNS)) PoseResult.dynamics, NaN without
    mass_kg: float | None = None    # forces and torques with this mass, None: per kg


class History:
    """
    The poses of the frames so far, in arrays that grow as needed, so that a curve of
    many frames is made without a loop over them. mass_kg: the person's, to show forces
    in N and torques in N·m; None: per kg (body weights, N·m/kg).
    """

    VERSIONS = ("original", "corrected")

    def __init__(self, mass_kg: float | None = None):
        self.mass_kg = mass_kg
        self._start, self._end = 0, 0      # the frames kept are between these
        self._allocate(256)

    def _allocate(self, size):
        points, states = len(C.POINT_NAMES), len(C.STATE_COLUMNS) - 7
        old = getattr(self, "_data", None)
        kept = slice(self._start, self._end)
        count = self._end - self._start
        data = {"t": np.zeros(size)}
        for v in self.VERSIONS:
            data[v, "pos"] = np.full((size, points, 3), np.nan, np.float32)
            data[v, "score"] = np.zeros((size, points), np.float32)
            data[v, "state"] = np.full((size, states), np.nan, np.float32)
            data[v, "dynamics"] = np.full((size, len(C.DYNAMICS_COLUMNS)), np.nan, np.float32)
        if old is not None:
            for key, values in data.items():
                values[:count] = old[key][kept]
        self._data, self._start, self._end = data, 0, count

    def __len__(self):
        return self._end - self._start

    @property
    def t(self) -> np.ndarray:
        return self._data["t"][self._start:self._end]

    def append(self, t: float, original: PoseResult | None, corrected: PoseResult | None):
        if self._end == len(self._data["t"]):
            # Room is made by dropping what is not kept, or by doubling.
            self._allocate(max(256, 2 * len(self)))
        k, self._end = self._end, self._end + 1
        self._data["t"][k] = t
        for version, res in (("original", original), ("corrected", corrected)):
            if res is not None and res.found and res.pos is not None:
                self._data[version, "pos"][k] = res.pos
                self._data[version, "score"][k] = res.score
                if res.state is not None:
                    self._data[version, "state"][k] = res.state
                if getattr(res, "dynamics", None) is not None:
                    self._data[version, "dynamics"][k] = res.dynamics

    def drop_before(self, t: float):
        self._start += int(np.searchsorted(self.t, t))

    def track(self, version: str, since: float = -math.inf) -> Track:
        """The frames from a time on."""
        first = self._start + int(np.searchsorted(self.t, since))
        part = slice(first, self._end)
        return Track(self._data["t"][part], *(self._data[version, key][part]
                                              for key in ("pos", "score", "state",
                                                          "dynamics")), self.mass_kg)


# ----------------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------------
def margin_s() -> float:
    """
    How long before a curve's start the smoothing of a speed must begin, so that its
    start no longer counts (constants.PLOT_SMOOTHING_ERROR).
    """
    alpha = C.SPEED_EMA_ALPHA
    frames = math.log(C.PLOT_SMOOTHING_ERROR) / math.log(1 - alpha) if alpha < 1 else 0
    return max(C.PLOT_SMOOTHING_MARGIN_S, frames / C.VIDEO_FPS)


def _points(name: str, track: Track) -> np.ndarray:
    """(N, 3) positions of a point; NaN where it is missing or its score is low."""
    idx = [C.POINT_NAMES.index(n) for n in C.SIGNAL_MID_POINTS.get(name, (name,))]
    out = track.pos[:, idx].astype(float).mean(axis=1)
    # In the scores' own precision, as they are compared everywhere else.
    out[(track.score[:, idx] < np.float32(C.SIGNAL_SCORE_THRESHOLD)).any(axis=1)] = np.nan
    return out


def _speed(t, points) -> np.ndarray:
    """
    Displacement between consecutive frames divided by the time step, smoothed; NaN,
    and the smoothing restarts, where a point is missing.
    """
    out = np.full(len(t), np.nan)
    ema = Ema(C.SPEED_EMA_ALPHA)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1).tolist()
    for k, (step, dt) in enumerate(zip(steps, np.diff(t).tolist()), start=1):
        if not math.isfinite(step):
            ema.value = None
        elif dt > 0:
            out[k] = ema.update(step / dt)
    return out


def _angle(a, b, c) -> np.ndarray:
    """Angle at b, degrees; NaN where a point is missing or coincides with b."""
    u, v = a - b, c - b
    size = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    size[size == 0] = np.nan
    return np.degrees(np.arccos(np.clip((u * v).sum(axis=1) / size, -1.0, 1.0)))


def curve(signal_id: str, track: Track, unit: str) -> np.ndarray:
    """
    The signal's value at every frame of the track, NaN where there is none. unit is
    that of the positions: with "px" angle and speed are those of the projection on
    the image.
    """
    signal = SIGNALS[signal_id]
    if signal.category == "state":
        return track.state[:, C.STATE_COLUMNS.index(signal_id) - 7].astype(float)
    if signal.category == "dynamics":
        values = track.dynamics[:, C.DYNAMICS_COLUMNS.index(signal_id)].astype(float)
        if track.mass_kg is not None and signal.quantity == "force":
            values *= track.mass_kg * C.GRAVITY_M_S2       # body weights to N
        elif track.mass_kg is not None and signal.quantity == "torque":
            values *= track.mass_kg                         # per kg to N·m
        return values
    dims = 3 if unit == "m" else 2      # a 2D model has no z
    name = signal_id.rpartition(".")[0]
    if signal.category == "position":
        return _points(name, track)[:, "xyz".index(signal.quantity)]
    if signal.category == "speed":
        return _speed(track.t, _points(name, track)[:, :dims])
    return _angle(*(_points(n, track)[:, :dims] for n in C.SIGNAL_ANGLES[name]))


def summary(signal_id: str, track: Track, unit: str) -> dict:
    """
    Numbers of a curve, NaN without enough values: jitter (SD of what a short moving
    average removes), rest (for a speed its level at the quietest times, else how far the
    averaged curve moves within a window then) and range (of the middle 90 percent).
    """
    values = curve(signal_id, track, unit)
    out = dict.fromkeys(("jitter", "rest", "range"), float("nan"))
    known = np.isfinite(values)
    if known.sum() < 2 or not len(track.t) > 1:
        return out
    dt = float(np.median(np.diff(track.t)))
    short = max(3, 2 * round(C.SUMMARY_JITTER_S / dt / 2) + 1)
    if known.sum() < 2 * short:
        return out
    # Averages of the known values only.
    weights = np.convolve(known, np.ones(short), "same")
    sums = np.convolve(np.where(known, values, 0.0), np.ones(short), "same")
    mean = np.where(known, sums / np.maximum(weights, 1), np.nan)
    inside = known & (weights == short)
    if not inside.any():
        return out
    out["jitter"] = float(np.std((values - mean)[inside]))
    low, high = np.percentile(values[known], [5, 95])
    out["range"] = float(high - low)
    if SIGNALS[signal_id].category == "speed":
        out["rest"] = float(np.percentile(values[known], C.SUMMARY_REST_PERCENT))
    else:
        window = max(2, round(C.SUMMARY_REST_S / dt))
        moves = [np.ptp(mean[i:i + window]) for i in range(len(mean) - window + 1)
                 if np.isfinite(mean[i:i + window]).all()]
        if moves:
            out["rest"] = float(np.percentile(moves, C.SUMMARY_REST_PERCENT))
    return out
