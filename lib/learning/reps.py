"""
lib/learning/reps.py

Repetitions of the movements a trained model (lib/learning/train.py) labels, counted one frame
at a time as Live gives them (the predict thread of interface/processes/pipeline.py), or over a
whole take on Replay (count), by one of four methods (C.REPS_METHODS):

    PhaseCounter     the phases the model predicts: a rep is an Eccentric followed by a
                     Concentric, counted when the Concentric ends
    PeakCounter      one joint angle per variant, learned from the model's dataset
                     (learn_peaks): a rep goes down past one part of its swing and back up
    AutocorrCounter  without labels: the period of the joint angles (of their first principal
                     component) over windows of several lengths; a set starts when the
                     autocorrelation at that period is high enough for long enough and ends
                     when it has been low for long enough (Periodic); a rep for every period
                     that passes within a set
    SignalCounter    within the same sets, the peaks of that first principal component, at
                     least most of a period apart and not much lower than a typical one: a
                     rep for each

    principal, periodicity
                the first principal component of a window of angles; its autocorrelation
                peak and period
    Periodic, parse_periodic, periodic_texts
                when a set starts and ends, and the Reps card's boxes of it

    movements   the top-level labels counted: those with both phases (C.REPS_DOWN_PHASE,
                C.REPS_UP_PHASE) below them; the rows of the Reps card
    variants    the labels whose children are both phases (Lunge > Left), one angle each
    learn_peaks the angle and its top and bottom per variant, from the train split
    make        the counter of a method
    count       a counter run over every frame of a whole take (Replay)
    count_job   both PERIODIC methods over a whole take in one pass, as a job of the worker
                (Replay)
    annotated   the reps of a take's annotated segments, the ground truth (Replay)

For Phases and Angle peaks, which movement a frame is of is always the model's label at level
1, so they need the model; frames of other labels (Swing, Nothing) or without one count for
nothing. Autocorrelation and Signal peaks (PERIODIC) read no labels and count in one row,
C.REPS_ROW. The angles
are the body model's joint angles of the corrected pose (features.ANGLE_NAMES, degrees). Only
numpy here: no torch, no user interface.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import parse_number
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
    C.REPS_SWITCH_S); another variant starts over, unless it follows the same angle (the model
    switches between Squat > ArmsCross and Squat > ArmsStraight within a rep), which keeps the
    armed rep. While the label is none of them (the model often calls the top of a rep Nothing)
    the last variant's angle is still followed.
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
            same = (self.variant is not None and variant[0] == self.variant[0]
                    and self.peaks[variant].angle == self.peaks[self.variant].angle)
            self.variant, self.armed = variant, self.armed and same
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


def principal(times, angles, hz: float = C.REPS_AUTOCORR_HZ,
              min_sd: float = C.REPS_ANGLE_MIN_SD_DEG):
    """
    (grid, signal) of angles (n, k) at times (n,): resampled at hz onto grid, of the angles
    that move (SD >= min_sd, no NaN) the first principal component (the one direction the body
    moves along most), z-scored; (grid, None) if no angle moves. A mean over the angles, each
    z-scored, drowns the few that make the movement among those that only drift.
    """
    grid = np.arange(times[0], times[-1], 1 / hz)
    x = np.stack([np.interp(grid, times, angles[:, j]) for j in range(angles.shape[1])], axis=1)
    x = x[:, ~np.isnan(x).any(axis=0)]
    x = x[:, x.std(axis=0) >= min_sd] if x.size else x
    if not x.size or len(grid) < 3:
        return grid, None
    x = x - x.mean(axis=0)
    x = x @ np.linalg.svd(x, full_matrices=False)[2][0]
    sd = x.std()
    return grid, (x - x.mean()) / sd if sd > 0 else None


def periodicity(x, hz: float = C.REPS_AUTOCORR_HZ, low: float = C.REPS_PERIOD_MIN_S,
                high: float = C.REPS_PERIOD_MAX_S, first: float = C.REPS_PERIOD_FIRST):
    """
    (r, period in seconds) of x (sampled at hz): r is the highest local peak of its
    autocorrelation at lags between low and high, and at most half its length (two periods in
    view); the period is the lag of the first peak at least first times r. (0.0, None) if
    there is no peak. Each lag's correlation is the Pearson r of x and x lagged, so a window
    that is short or does not stay level still gives values between -1 and 1.
    """
    n = len(x)
    lo, hi = max(int(np.ceil(low * hz)), 2), min(int(high * hz), n // 2)
    if hi <= lo:
        return 0.0, None
    x = np.asarray(x, float)
    lags = np.arange(lo - 1, min(hi + 2, n - 1))
    # Pearson r of x[:n-L] and x[L:] for every lag L at once, from running sums.
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    cross = np.correlate(x, x, "full")[n - 1 + lags]
    m = n - lags
    ma, mb = c1[n - lags] / m, (c1[n] - c1[lags]) / m
    va = c2[n - lags] / m - ma ** 2
    vb = (c2[n] - c2[lags]) / m - mb ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (cross / m - ma * mb) / np.sqrt(va * vb)
    r = np.where((va > 1e-12) & (vb > 1e-12) & np.isfinite(r), r, -1.0)
    peaks = [i for i in range(1, len(lags) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1]]
    if not peaks:
        return 0.0, None
    best = max(r[i] for i in peaks)
    if best <= 0:
        return 0.0, None
    i = next(i for i in peaks if r[i] >= first * best)
    return float(best), float(lags[i] / hz)


@dataclass(frozen=True)
class Periodic:
    """When Autocorrelation and Signal peaks start and end a set (the Reps card's boxes)."""

    windows_s: tuple = C.REPS_WINDOWS_S
    start_r: float = C.REPS_START_R
    stop_r: float = C.REPS_STOP_R
    confirm_s: float = C.REPS_CONFIRM_S
    reset_s: float = C.REPS_RESET_S


# The Reps card's boxes of Periodic: field -> (label, least, most); windows_s is a list.
PERIODIC_BOXES = {"windows_s": ("Windows s", 2 * C.REPS_PERIOD_MIN_S, C.REPS_WINDOW_MAX_S),
                  "start_r": ("Start r", 0.0, 1.0),
                  "stop_r": ("Stop r", 0.0, 1.0),
                  "confirm_s": ("Confirm s", 0.0, C.REPS_SET_TIME_MAX_S),
                  "reset_s": ("Reset s", 0.0, C.REPS_SET_TIME_MAX_S)}


def periodic_texts(settings: Periodic = Periodic()) -> dict:
    """{field: text of its box} of settings, as the Reps card shows and stores them."""
    return {"windows_s": ", ".join(f"{w:g}" for w in settings.windows_s),
            **{key: f"{getattr(settings, key):g}" for key in PERIODIC_BOXES if key != "windows_s"}}


def parse_periodic(texts: dict) -> tuple:
    """(Periodic, "", "") of the Reps card's texts (a missing one: its default), else (None,
    the field that is wrong, why)."""
    default, values = periodic_texts(), {}
    for key, (_label, lo, hi) in PERIODIC_BOXES.items():
        raw = str(texts.get(key, default[key]))
        try:
            if key == "windows_s":
                parts = [p for p in raw.replace(",", " ").split() if p]
                if not 1 <= len(parts) <= C.REPS_WINDOWS_MAX:
                    raise ValueError(f"must be 1 to {C.REPS_WINDOWS_MAX} numbers")
                values[key] = tuple(sorted({parse_number(p, lo, hi) for p in parts}))
            else:
                values[key] = parse_number(raw, lo, hi)
        except ValueError as err:
            return None, key, str(err)
    if values["stop_r"] > values["start_r"]:
        return None, "stop_r", "must not be above Start r"
    return Periodic(**values), "", ""


IDLE, CANDIDATE, COUNTING = "Idle", "Candidate", "Counting"


class AutocorrCounter(Counter):
    """
    Repetitions of whatever the body repeats, without labels: the period of the joint angles'
    first principal component, found again every every frames over each window of
    settings.windows_s seconds; the window whose autocorrelation peak r is highest gives the
    period. A set starts as a candidate once r reaches start_r, and counts once r has stayed
    at least stop_r for confirm_s; then the whole periods since its onset (the start of the
    window that found it, not before the last set ended) are counted at once, as Levy and
    Wolf (2015) count the repetitions of their first block. While a set counts, every frame
    adds its time over the period (RepNet's integration), as long as r stays at least stop_r.
    Once r has stayed below stop_r for reset_s, or there was no pose for that long, the set
    ends. All reps are counted in one row, C.REPS_ROW; the labels are not used.
    """

    def __init__(self, nodes=(), settings: Periodic = Periodic(),
                 every: int = C.REPS_AUTOCORR_EVERY):
        super().__init__(nodes)
        self.counts = {C.REPS_ROW: 0}
        self.settings, self.every = settings, every
        self.times, self.angles = deque(), deque()
        self.frames = 0
        self.r, self.period, self.window = 0.0, None, None
        self.state = IDLE
        self.ended_t = -np.inf    # when the last set ended
        self.onset = self.since = self.low_since = None
        self.passed = 0.0         # periods passed since the last rep
        self.last_t = self.pose_t = None
        self._grid = self._x = None     # the longest window's signal, for SignalCounter

    @property
    def status(self) -> str:
        """The state, r, period and window, for the Reps card."""
        period = f"{self.period:.2f} s" if self.period is not None else "-"
        window = f"{self.window:g} s" if self.window is not None else "-"
        return f"{self.state}   r {self.r:.2f}   period {period}   window {window}"

    def _keep(self, state, t, valid) -> bool:
        """Keep a frame's angles if it has a pose; whether it did."""
        if valid:
            self.pose_t = t
            self.times.append(t)
            self.angles.append(np.asarray(state, float))
            longest = max(self.settings.windows_s)
            while self.times[-1] - self.times[0] > longest:
                self.times.popleft()
                self.angles.popleft()
        elif self.pose_t is not None and t - self.pose_t >= self.settings.reset_s:
            self.times.clear()
            self.angles.clear()
            self.r, self.period, self.window = 0.0, None, None
            self.pose_t = None
            if self.state != IDLE:
                self._end(t)
        return bool(valid)

    def _measure(self):
        """r, period and window of the kept angles, the best of the windows."""
        self.r, self.period, self.window = 0.0, None, None
        self._grid = self._x = None
        times = np.asarray(self.times)
        if len(times) < 2 or times[-1] - times[0] < 2 * C.REPS_PERIOD_MIN_S:
            return
        angles = np.stack(self.angles)
        for window in sorted(self.settings.windows_s):
            keep = times >= times[-1] - window
            grid, x = principal(times[keep], angles[keep])
            if x is None:
                continue
            self._grid, self._x = grid, x
            r, period = periodicity(x)
            if period is not None and r > self.r:
                self.r, self.period, self.window = r, period, window

    def _end(self, t):
        self.state, self.ended_t = IDLE, t
        self.onset = self.since = self.low_since = None
        self.passed = 0.0

    def _update(self, t) -> bool:
        """Move the state on at t; whether a set has just been confirmed."""
        s = self.settings
        if self.state == IDLE:
            if self.period is not None and self.r >= s.start_r:
                self.state, self.since = CANDIDATE, t
                self.onset = max(t - self.window, self.ended_t)
            return False
        if self.r < s.stop_r or self.period is None:
            if self.state == CANDIDATE:
                self._end(self.ended_t)       # a false start: the last set's end stays
                return False
            if self.low_since is None:
                self.low_since = t
            elif t - self.low_since >= s.reset_s:
                self._end(t)
            return False
        self.low_since = None
        if self.state == CANDIDATE and t - self.since >= s.confirm_s:
            self.state = COUNTING
            return True
        return False

    def step(self, path, state, t, valid):
        if self._keep(state, t, valid):
            if self.frames % self.every == 0:
                self._measure()
            self.frames += 1
        confirmed = self._update(t)
        if confirmed:
            whole = (t - self.onset) / self.period
            self.counts[C.REPS_ROW] += int(whole)
            self.passed = whole - int(whole)
        elif (self.state == COUNTING and self.low_since is None and self.last_t is not None):
            self.passed += (t - self.last_t) / self.period
            while self.passed >= 1:
                self.counts[C.REPS_ROW] += 1
                self.passed -= 1
        self.last_t = t


class SignalCounter(AutocorrCounter):
    """
    The peaks of the joint angles' first principal component, as RecoFit counts (Morris et al.
    2014), within the sets AutocorrCounter finds: the signal of the longest window, found again
    as often, at the period of the best window; a rep for each peak since the set's onset and
    at least gap periods after the last one counted, once it is final_s old (it can no longer
    grow). The peaks are the local maxima above least_z, the highest first, none closer than
    gap periods to a higher one, and none lower than height times the typical-th percentile of
    their heights (the half reps between). The side of the signal taken is the one it passes
    beyond 1 SD more often: with a pause at one end of a rep (standing between squats), the
    other end. The reps already in the window when the set is confirmed are counted then.
    """

    def __init__(self, nodes=(), settings: Periodic = Periodic(), gap: float = C.REPS_SIGNAL_MIN_GAP,
                 height: float = C.REPS_SIGNAL_MIN_HEIGHT, least_z: float = C.REPS_SIGNAL_MIN_Z,
                 final_s: float = C.REPS_SIGNAL_FINAL_S, typical: float = C.REPS_SIGNAL_TYPICAL):
        super().__init__(nodes, settings)
        self.gap, self.height, self.least_z = gap, height, least_z
        self.final_s, self.typical = final_s, typical
        self.last_peak = -np.inf      # time of the last peak counted

    def peaks(self, grid, x) -> list[float]:
        """Times of the peaks of x (z-scored, at grid) that count, at the current period."""
        if np.mean(x > 1) < np.mean(x < -1):
            x = -x
        i = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > self.least_z)) + 1
        apart = self.gap * self.period * C.REPS_AUTOCORR_HZ
        kept = []
        for k in i[np.argsort(-x[i])]:
            if all(abs(k - j) >= int(apart) for j in kept):
                kept.append(k)
        if not kept:
            return []
        low = self.height * np.percentile(x[kept], self.typical)
        return [float(grid[k]) for k in sorted(kept)
                if x[k] >= low and grid[k] < grid[-1] - self.final_s]

    def step(self, path, state, t, valid):
        measured = False
        if self._keep(state, t, valid):
            measured = self.frames % self.every == 0
            if measured:
                self._measure()
            self.frames += 1
        self._update(t)
        if (measured and self.state == COUNTING and self.low_since is None
                and self._x is not None):
            for when in self.peaks(self._grid, self._x):
                if when >= self.onset and when > self.last_peak + self.gap * self.period:
                    self.counts[C.REPS_ROW] += 1
                    self.last_peak = when
        self.last_t = t


PERIODIC = ("autocorr", "signal")     # the methods that count without labels


def make(method: str, nodes, peaks, settings: Periodic = Periodic()) -> Counter:
    """The counter of method (key of C.REPS_METHODS) over nodes; peaks: learn_peaks' answer,
    or the text of why it failed; settings: the start and end of a set of the PERIODIC ones."""
    if method == "peaks":
        if isinstance(peaks, str):
            return Counter(nodes, peaks)
        return PeakCounter(nodes, peaks)
    if method == "autocorr":
        return AutocorrCounter(nodes, settings)
    if method == "signal":
        return SignalCounter(nodes, settings)
    return PhaseCounter(nodes)


def count(method: str, nodes, peaks, paths, state, times, valid,
          settings: Periodic = Periodic()) -> Counter:
    """The counter of method (as make) after every frame of a take: paths its held label paths
    (None: none; the PERIODIC methods do not read them), state its angles (n, ANGLE_NAMES),
    times in seconds, valid whether it has a pose."""
    counter = make(method, nodes, peaks, settings)
    if paths is None:
        paths = [None] * len(times)
    for path, angles, t, ok in zip(paths, state, times, valid):
        counter.step(path, angles, float(t), bool(ok))
    return counter


def annotated(segments) -> dict[str, int]:
    """The reps of a take's annotated segments (lib.recordings.annotations.Segment), per
    top-level label, by the rule of PhaseCounter without its least length: in the order the
    phase segments start, a Concentric counts when an Eccentric of the same movement came just
    before it. The ground truth of Replay's table."""
    counts = {}
    movement, down = None, False
    phases = [s for s in segments
              if len(s.labels) > 1 and s.labels[-1] in (C.REPS_DOWN_PHASE, C.REPS_UP_PHASE)]
    for segment in sorted(phases, key=lambda s: (s.first, s.last)):
        if segment.labels[0] != movement:
            movement, down = segment.labels[0], False
        if segment.labels[-1] == C.REPS_DOWN_PHASE:
            down = True
        elif down:
            counts[movement] = counts.get(movement, 0) + 1
            down = False
    return counts


def count_job(state, times, valid, settings: Periodic = Periodic()):
    """Generator of (fraction done, text) that returns {method: ({row: reps}, problem)} of
    every PERIODIC method over a whole take (as count, without labels), in one pass: Replay's
    job of the worker."""
    counters = {method: make(method, (), {}, settings) for method in PERIODIC}
    n = len(times)
    for i, (angles, t, ok) in enumerate(zip(state, times, valid)):
        for counter in counters.values():
            counter.step(None, angles, float(t), bool(ok))
        if i % C.REPS_JOB_STEP_FRAMES == 0:
            yield i / max(n, 1), f"frame {i} / {n}"
    return {method: (dict(counter.counts), counter.problem)
            for method, counter in counters.items()}
