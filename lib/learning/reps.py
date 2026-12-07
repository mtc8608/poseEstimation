"""
lib/learning/reps.py

Repetitions of the movements a trained model (lib/learning/train.py) labels, counted one frame
at a time as Live gives them (the predict thread of interface/processes/pipeline.py), or over a
whole take on Replay (count), by one of three methods (C.REPS_METHODS):

    PhaseCounter     the phases the model predicts: a rep is an Eccentric followed by a
                     Concentric, counted when the Concentric ends
    PeakCounter      one joint angle per variant, learned from the model's dataset
                     (learn_peaks): a rep goes down past one part of its swing and back up
    AutocorrCounter  the period of the joint angles over the last seconds (of their first
                     principal component): a rep of the movement for every period that passes

    movements   the top-level labels counted: those with both phases (C.REPS_DOWN_PHASE,
                C.REPS_UP_PHASE) below them; the rows of the Reps card
    variants    the labels whose children are both phases (Lunge > Left), one angle each
    learn_peaks the angle and its top and bottom per variant, from the train split
    make        the counter of a method
    count       a counter run over every frame of a whole take (Replay)

Which movement a frame is of is always the model's label at level 1, so every method needs
the model; frames of other labels (Swing, Nothing) or without one count for nothing. The angles
are the body model's joint angles of the corrected pose (features.ANGLE_NAMES, degrees). Only
numpy here: no torch, no user interface.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import constants as C
from lib.learning.features import ANGLE_NAMES


def movements(nodes) -> list[str]:
    """The top-level labels of nodes (label paths) that have both phases below them."""
    down = {n[0] for n in nodes if len(n) > 1 and n[-1] == C.REPS_DOWN_PHASE}
    up = {n[0] for n in nodes if len(n) > 1 and n[-1] == C.REPS_UP_PHASE}
    out = []
    for n in nodes:
        if n[0] in down and n[0] in up and n[0] not in out:
            out.append(n[0])
    return out


def variants(nodes) -> list[tuple]:
    """The label paths of nodes whose children include both phases."""
    nodes = [tuple(n) for n in nodes]
    return [n[:-1] for n in nodes
            if len(n) > 1 and n[-1] == C.REPS_DOWN_PHASE and n[:-1] + (C.REPS_UP_PHASE,) in nodes]


@dataclass(frozen=True)
class Peak:
    """A variant's angle (column of ANGLE_NAMES) and its value at the top and the bottom of a
    rep, degrees."""

    angle: int
    top: float
    bottom: float

    @property
    def name(self) -> str:
        return ANGLE_NAMES[self.angle]


def learn_peaks(dataset_dir, nodes, edge: float = C.REPS_EDGE_PROGRESS) -> dict[tuple, Peak]:
    """
    {variant: Peak} from the train split of the dataset in dataset_dir: per variant, the frames
    where its Eccentric has just begun (progress <= edge) are the top, those where it nearly
    ended (>= 1 - edge) the bottom; the angle chosen is the one whose medians there lie furthest
    apart against their spread. A variant without such frames, or whose best angle moves less
    than C.REPS_ANGLE_MIN_SD_DEG, is left out. FileNotFoundError if the split is not there,
    ValueError if its arrays do not fit nodes.
    """
    path = Path(dataset_dir) / "train.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{Path(dataset_dir).name} is gone")
    nodes = [tuple(n) for n in nodes]
    with np.load(path) as data:
        state, progress = data["state_deg"], data["progress"]
    if progress.shape[-1] != len(nodes) or state.shape[-1] != len(ANGLE_NAMES):
        raise ValueError(f"{Path(dataset_dir).name} does not fit the model's labels")
    out = {}
    for variant in variants(nodes):
        p = progress[..., nodes.index(variant + (C.REPS_DOWN_PHASE,))]
        top, bottom = state[p <= edge], state[p >= 1 - edge]      # NaN progress is neither
        if not len(top) or not len(bottom):
            continue
        apart = np.nanmedian(bottom, axis=0) - np.nanmedian(top, axis=0)
        spread = np.sqrt((np.nanvar(top, axis=0) + np.nanvar(bottom, axis=0)) / 2) + 1e-6
        score = np.nan_to_num(np.abs(apart) / spread, nan=-1.0)
        best = int(np.argmax(score))
        if abs(apart[best]) < C.REPS_ANGLE_MIN_SD_DEG:
            continue
        out[variant] = Peak(best, float(np.nanmedian(top[:, best])),
                            float(np.nanmedian(bottom[:, best])))
    return out


class Counter:
    """counts: {movement: reps} over the rows; problem: why it counts nothing, else ""."""

    def __init__(self, nodes, problem: str = "", switch_s: float = C.REPS_SWITCH_S):
        self.counts = {name: 0 for name in movements(nodes)}
        self.problem = problem
        self.switch_s = switch_s
        self.settled = None       # the movement counted for
        self._pending, self._lasted = None, 0.0     # another one, and seconds it was seen
        self._last_t = None       # time of the frame before

    def _movement(self, path):
        """The counted movement of a label path, None if it is none of them."""
        return path[0] if path and path[0] in self.counts else None

    def _settle(self, movement, t: float):
        """
        The movement counted for, after a frame of movement at t: another one only once it has
        been seen for switch_s. Frames of no counted movement (Nothing between reps) neither
        add to that time nor clear it; a frame of the movement counted for, or of a third one,
        does.
        """
        dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
        self._last_t = t
        if movement is None:
            return self.settled
        if movement == self.settled:
            self._pending, self._lasted = None, 0.0
            return self.settled
        if movement != self._pending:
            self._pending, self._lasted = movement, 0.0
        else:
            self._lasted += dt
        if self._lasted >= self.switch_s:
            self.settled, self._pending, self._lasted = movement, None, 0.0
        return self.settled

    def step(self, path, state, t: float, valid: bool):
        """A frame: its held label path (None: none), the angles of its pose (ANGLE_NAMES),
        its time in seconds and whether it has a pose."""


class PhaseCounter(Counter):
    """A rep when a Concentric of at least min frames ends after an Eccentric of at least
    as many, within one movement."""

    def __init__(self, nodes, min_frames: int = C.REPS_MIN_PHASE_FRAMES):
        super().__init__(nodes)
        self.min_frames = min_frames
        self.movement = self.phase = None
        self.run = 0              # frames the phase has lasted
        self.down = False         # an Eccentric long enough came before

    def step(self, path, state, t, valid):
        movement = self._movement(path)
        phase = path[-1] if movement is not None and len(path) > 1 else None
        if phase not in (C.REPS_DOWN_PHASE, C.REPS_UP_PHASE):
            phase = None          # Setup, Isometric, a variant alone: neither
        if movement == self.movement and phase == self.phase:
            self.run += 1
            return
        long_enough = self.run >= self.min_frames
        if self.phase == C.REPS_DOWN_PHASE and long_enough:
            self.down = True
        elif self.phase == C.REPS_UP_PHASE and long_enough and self.down:
            self.counts[self.movement] += 1
            self.down = False
        if movement != self.movement:
            self.down = False
        self.movement, self.phase, self.run = movement, phase, 1


class PeakCounter(Counter):
    """
    A rep when the variant's angle goes from its top past C.REPS_PEAK_DOWN of the way to its
    bottom, then back past C.REPS_PEAK_UP. The variant is the longest part of the label path
    that has a Peak, within the movement counted for (another movement only once it has lasted
    C.REPS_SWITCH_S); another variant starts over. While the label is none of them (the model
    often calls the top of a rep Nothing) the last variant's angle is still followed.
    """

    def __init__(self, nodes, peaks: dict, down: float = C.REPS_PEAK_DOWN,
                 up: float = C.REPS_PEAK_UP):
        super().__init__(nodes, "" if peaks else "no angle could be learned")
        self.peaks, self.down, self.up = peaks, down, up
        self.variant = None
        self.armed = False        # it went down far enough

    def step(self, path, state, t, valid):
        variant = None
        movement = self._settle(self._movement(path), t)
        if movement is not None and path and path[0] == movement:
            variant = next((path[:k] for k in range(len(path), 0, -1) if path[:k] in self.peaks),
                           None)
        if variant is not None and variant != self.variant:
            self.variant, self.armed = variant, False
        variant = self.variant
        if variant is None or not valid:
            return
        peak = self.peaks[variant]
        value = state[peak.angle]
        if np.isnan(value):
            return
        way = (value - peak.top) / (peak.bottom - peak.top)   # 0 at the top, 1 at the bottom
        if not self.armed and way >= self.down:
            self.armed = True
        elif self.armed and way <= self.up:
            self.counts[variant[0]] += 1
            self.armed = False


def period(times, angles, hz: float = C.REPS_AUTOCORR_HZ, low: float = C.REPS_PERIOD_MIN_S,
           high: float = C.REPS_PERIOD_MAX_S, least: float = C.REPS_AUTOCORR_MIN,
           min_sd: float = C.REPS_ANGLE_MIN_SD_DEG) -> float | None:
    """
    The period in seconds of angles (n, k) at times (n,), None if there is none: resampled at
    hz, of the angles that move (SD >= min_sd, no NaN) the first principal component (the one
    direction the body moves along most), its autocorrelation; the first lag between low and
    high where it peaks at least at least. A mean over the angles, each z-scored, drowns the
    few that make the movement among those that only drift.
    """
    times = np.asarray(times, float)
    if len(times) < 2 or times[-1] - times[0] < 2 * low:
        return None
    grid = np.arange(times[0], times[-1], 1 / hz)
    x = np.stack([np.interp(grid, times, angles[:, j]) for j in range(angles.shape[1])], axis=1)
    x = x[:, ~np.isnan(x).any(axis=0)]
    x = x[:, x.std(axis=0) >= min_sd] if x.size else x
    if not x.size:
        return None
    x = x - x.mean(axis=0)
    x = x @ np.linalg.svd(x, full_matrices=False)[2][0]
    x = (x - x.mean()) / x.std()
    n = len(x)
    first, last = max(int(np.ceil(low * hz)), 2), min(int(high * hz), n * 2 // 3)
    if last <= first:
        return None
    r = {lag: float(np.mean(x[:-lag] * x[lag:])) for lag in range(first - 1, last + 2)
         if lag < n}
    for lag in range(first, last + 1):
        if (lag + 1 in r and r[lag] >= least and r[lag] >= r[lag - 1]
                and r[lag] >= r[lag + 1]):
            return lag / hz
    return None


class AutocorrCounter(Counter):
    """
    The period of the joint angles over the last window_s seconds, found again every every
    frames; each time a period has passed, a rep of the last counted movement seen. The angles
    of every frame with a pose are kept, whatever its label: the model often calls the pause
    between two reps Nothing. It starts over when another counted movement has lasted
    C.REPS_SWITCH_S (shorter ones are flicker of the model), or when none has been seen for
    window_s.
    """

    def __init__(self, nodes, window_s: float = C.REPS_AUTOCORR_WINDOW_S,
                 every: int = C.REPS_AUTOCORR_EVERY):
        super().__init__(nodes)
        self.window_s, self.every = window_s, every
        self.movement = None
        self.seen_t = None        # time the movement was last seen
        self._restart()

    def _restart(self):
        self.times, self.angles = [], []
        self.period = None
        self.passed = 0.0         # periods passed since the last rep
        self.frames = 0
        self.last_t = None

    def step(self, path, state, t, valid):
        seen = self._movement(path)
        movement = self._settle(seen, t)
        if movement != self.movement:
            self.movement = movement
            self._restart()
        if movement is not None and seen == movement:
            self.seen_t = t
        elif movement is not None and t - self.seen_t > self.window_s:
            self.movement = self.settled = None
            self._restart()
        if self.movement is None or not valid:
            return
        self.times.append(t)
        self.angles.append(np.asarray(state, float))
        while self.times[-1] - self.times[0] > self.window_s:
            self.times.pop(0)
            self.angles.pop(0)
        if self.frames % self.every == 0:
            self.period = period(self.times, np.stack(self.angles))
        self.frames += 1
        if self.period is not None and self.last_t is not None:
            self.passed += (t - self.last_t) / self.period
            while self.passed >= 1:
                self.counts[self.movement] += 1
                self.passed -= 1
        self.last_t = t


def make(method: str, nodes, peaks) -> Counter:
    """The counter of method (key of C.REPS_METHODS) over nodes; peaks: learn_peaks' answer,
    or the text of why it failed."""
    if method == "peaks":
        if isinstance(peaks, str):
            return Counter(nodes, peaks)
        return PeakCounter(nodes, peaks)
    if method == "autocorr":
        return AutocorrCounter(nodes)
    return PhaseCounter(nodes)


def count(method: str, nodes, peaks, paths, state, times, valid) -> Counter:
    """The counter of method (as make) after every frame of a take: paths its held label paths
    (None: none), state its angles (n, ANGLE_NAMES), times in seconds, valid whether it has a
    pose."""
    counter = make(method, nodes, peaks)
    for path, angles, t, ok in zip(paths, state, times, valid):
        counter.step(path, angles, float(t), bool(ok))
    return counter
