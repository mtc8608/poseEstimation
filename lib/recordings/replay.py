"""
lib/recordings/replay.py

The poses and the frames of a video that is played back:

    FileClock    time of each frame of a take, from its CSV
    FrameReader  any frame of a video file, by its number
    read_raw     the poses in a raw CSV
    ReplayTake   what is known of a video: its poses, original and corrected
    open_take    makes the ReplayTake of a video
    correct      corrects the poses of one again, with other parameters
    correct_take   corrects them with the take's floor, and adds their dynamics
    take_floor   the floor of a take: its file, else fitted and saved
    saved_floor  the floor in a take's file, if it is for its body model
    read_movement  the corrected poses of a take, without its video (Dataset tab)
    pose_model   the model of a take's raw CSV
    describe     a few facts about a video, without opening it as a take

A take's poses are those of its raw CSV; a video without one is run through a model.
No user interface here. The one file written is a take's floor, <stem>_floor.json
(take_floor). Fixed values are in constants.py.
"""

import csv
import dataclasses
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import constants as C
from lib.common.take_csv import cell, raw_rows
from lib.common.worker import scaled
from lib.modeling import dynamics, kinematics
from lib.modeling.models import PoseResult, load_model, to_common
from lib.recordings import subjects
from lib.recordings.video import frame_step, open_capture


# ----------------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------------
class FileClock:
    """
    Time of each frame of a video file, in seconds.

    Uses t_s from the CSV of the same name when there is one. It has a row per
    frame; CSVs of older takes have several, and none for frames without a pose,
    so those are interpolated. Frames past the last known time, or all frames
    when there is no CSV, advance at 1 / fps.
    """

    def __init__(self, video_path: Path, fps: float):
        self.step = frame_step(fps)
        known = {0: 0.0}   # frame -> t_s; a take starts at t_s = 0
        self.has_csv = False
        try:
            with open(video_path.with_suffix(".csv"), newline="") as f:
                for row in csv.DictReader(f):
                    known[int(row["frame"])] = float(row["t_s"])
            self.has_csv = len(known) > 1
        except (OSError, KeyError, TypeError, ValueError, csv.Error):
            known = {0: 0.0}   # no CSV, or not one of ours: use the fps
        frames = sorted(known)
        self.times = np.interp(np.arange(frames[-1] + 1), frames,
                               [known[k] for k in frames])

    def t(self, frame_idx: int) -> float:
        last = len(self.times) - 1
        if frame_idx <= last:
            return float(self.times[frame_idx])
        return float(self.times[last]) + (frame_idx - last) * self.step


class FrameReader:
    """
    Any frame of a video by its number. OpenCV's seeking lands on a neighbouring frame in
    some phone videos, so scan() notes every frame's time first, and after a seek the
    time tells which frame it is.
    """

    def __init__(self, path: Path):
        self.path = path
        self.ms = []           # each frame's time in the file
        self.fps = 0.0
        self._cap = None
        self._open()

    def __getstate__(self):
        """All but the open file: a reader can be sent from a process to another."""
        return {**self.__dict__, "_cap": None, "_shown": None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def _open(self):
        self.close()
        self._next = 0         # number of the frame that is read next
        self._shown = None     # (number, frame) last given
        self._cap = open_capture(self.path)

    def __len__(self):
        return len(self.ms)

    def scan(self):
        """Generator of (fraction done, text); ValueError if there are no frames."""
        self.ms = []
        self._open()
        self.fps = self._cap.get(cv2.CAP_PROP_FPS)
        total = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        while self._cap.grab():
            self.ms.append(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            if len(self.ms) % 30 == 0:
                yield (min(1.0, len(self.ms) / total) if total > 0 else 0.0,
                       f"{len(self.ms)} frames")
        if not self.ms:
            raise ValueError(f"{self.path.name}: no frames could be read")
        # With repeated times a frame cannot be told from its neighbours.
        self._can_seek = len(self.ms) < 2 or bool((np.diff(self.ms) > 0).all())
        self._open()

    def times(self) -> np.ndarray:
        """Seconds from the first frame, always increasing."""
        t = (np.array(self.ms) - self.ms[0]) / 1000
        step = frame_step(self.fps)
        for k in range(1, len(t)):
            if t[k] <= t[k - 1]:        # a file without usable times
                t[k] = t[k - 1] + step
        return t

    def frame(self, i: int) -> np.ndarray:
        """Frame i; ValueError if it cannot be read."""
        if self._shown is not None and self._shown[0] == i:
            return self._shown[1]
        if not 0 <= i - self._next <= C.REPLAY_READ_ON_FRAMES:
            self._seek(i)
        while self._next <= i:
            if not self._cap.grab():
                raise ValueError(f"{self.path.name}: frame {i} could not be read")
            self._next += 1
        ok, frame = self._cap.retrieve()
        if not ok:
            raise ValueError(f"{self.path.name}: frame {i} could not be read")
        self._shown = i, frame
        return frame

    def _seek(self, i):
        """Put the reader at a frame up to i, so that reading on gets there."""
        if self._can_seek:
            for back in C.REPLAY_SEEK_BACK_FRAMES:
                start = max(0, i - back)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                if not self._cap.grab():
                    continue
                ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                at = int(np.abs(np.array(self.ms) - ms).argmin())
                if at < i and abs(self.ms[at] - ms) < C.REPLAY_TIME_TOLERANCE_MS:
                    self._next = at + 1
                    return
        self._open()      # from the start, in order

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ----------------------------------------------------------------------------
# Poses
# ----------------------------------------------------------------------------
_JOINTS = {"mediapipe": C.MP_JOINT_NAMES, "movenet": C.MN_JOINT_NAMES,
           "yolo": C.MN_JOINT_NAMES}


def read_raw(path: Path, w: int, h: int) -> tuple[str, dict[int, PoseResult]]:
    """
    (model key, frame number -> pose) of a raw CSV; frames without a person have none.
    ValueError if it is not a raw CSV of a take, OSError if it cannot be read.
    """
    key, found = None, {}
    rows = raw_rows(path)
    try:
        for row in rows:
            if key is None:
                key = row["model"]
                names = _JOINTS[key]
            elif row["model"] != key:
                raise ValueError("more than one model")
            joints = found.setdefault(int(row["frame"]), {})
            joints[names.index(row["joint"])] = [cell(row[c]) for c in (
                "x_norm", "y_norm", "z_rel", "score",
                "world_x_m", "world_y_m", "world_z_m")]
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"{path.name}: {err}") from None
    finally:
        rows.close()
    if key is None:
        raise ValueError(f"{path.name}: no poses")
    out = {}
    for k, joints in found.items():
        if len(joints) != len(names):
            raise ValueError(f"{path.name}: frame {k} is not complete")
        data = np.array([joints[i] for i in range(len(names))], np.float32)
        has_z = np.isfinite(data[:, 2]).all()
        has_world = np.isfinite(data[:, 4:]).all()
        raw = PoseResult(data[:, :2], data[:, 3], data[:, 2] if has_z else None,
                         data[:, 4:] if has_world else None)
        out[k] = to_common(raw, names, w, h)
    return key, out


@dataclass
class ReplayTake:
    """
    A video and its poses, one entry per frame. corrected holds None where there is no
    corrected pose; corrected_reason says why there is none at all.
    """

    path: Path
    reader: FrameReader
    source: str               # "raw CSV", or the model that was run
    model_key: str
    unit: str                 # of PoseResult.pos
    times: np.ndarray         # seconds
    results: list[PoseResult]
    corrected: list[PoseResult | None]
    corrected_reason: str
    w: int
    h: int
    body_model: dict | None   # the kinematic_model block it was corrected with
    hfov: float               # field of view it was corrected with
    floor: dict | None = None  # the floor its dynamics were found on (Floor.to_dict)

    def close(self):
        self.reader.close()


def _run_model(reader: FrameReader, key: str, times):
    """Generator of (fraction done, text) that returns the poses of every frame."""
    model = load_model(key)      # its own, so that no tracking is carried over
    try:
        results = []
        for i, t in enumerate(times):
            results.append(model.process(reader.frame(i), int(t * 1000)))
            yield (i + 1) / len(times), f"{C.POSE_MODELS[key]}   {i + 1} / {len(times)}"
        return results
    finally:
        model.close()


def correct(results, times, w: int, h: int, body_model: dict, hfov: float, correction=None,
            sex=None, floor=None, fit: bool = True):
    """
    Generator of (fraction done, text) that returns the corrected pose of every frame.
    correction: a kinematics.Correction, None for the saved one. With its physical, the
    Physical model on floor (a dynamics.Floor; None: with fit, fitted to the first seconds,
    not saved; without one, mass-weighted inertia only), for a person of that sex.
    """
    correction = correction or kinematics.Correction.defaults()
    if not correction.physical:
        solver = kinematics.PoseSolver(body_model, w, h, hfov, correction)
        return (yield from kinematics.correct_take(solver, results, times))
    if floor is None and fit:
        floor = yield from scaled(_fit_floor(results, times, w, h, body_model, hfov, correction),
                                  0.0, 0.3)
    solver = dynamics.PhysicalSolver(body_model, w, h, hfov, correction, sex, floor)
    return (yield from scaled(dynamics.correct_take_physical(solver, results, times), 0.3, 1.0))


def _fit_floor(results, times, w, h, body_model, hfov, correction):
    """Generator that returns the dynamics.static_floor of a take's first seconds, from
    their Kinematic poses frame by frame; None if it has too few."""
    end = max(stop for _, stop in C.FLOOR_STATIC_WINDOWS_S)
    n = int(np.searchsorted(np.asarray(times, float), end))
    draft = dataclasses.replace(correction, whole=False, smooth=False, physical=False)
    solver = kinematics.PoseSolver(body_model, w, h, hfov, draft)
    poses = yield from kinematics.correct_take(solver, results[:n], times[:n])
    return dynamics.static_floor(body_model, [None if p is None else p.q for p in poses],
                                 times[:n], body_model.get("version"))


def _sex(path: Path, body_model: dict):
    """The person's sex from their subject.json, else the body model's."""
    sex = subjects.load(path.parent).data.get("sex")
    return sex if sex else body_model.get("sex")


def saved_floor(path: Path, body_model: dict):
    """The take's saved dynamics.Floor if it was fitted for this body model, else None."""
    try:
        saved = subjects.read_floor(path.parent, path.stem)
        if saved is not None and saved.get("model_version") == body_model.get("version"):
            return dynamics.Floor.of(saved)
    except (OSError, ValueError):
        pass
    return None


def take_floor(path: Path, results, times, w, h, body_model: dict, hfov: float,
               correction=None, again: bool = False):
    """
    Generator that returns the dynamics.Floor of a take: from <stem>_floor.json when it was
    fitted for this body model (its version), else (or again) fitted to the Kinematic poses
    of its first seconds (dynamics.static_floor) and saved there (used unsaved if it cannot
    be written). None if those have too few poses.
    """
    correction = correction or kinematics.Correction.defaults()
    saved = None if again else saved_floor(path, body_model)
    if saved is not None:
        return saved
    floor = yield from _fit_floor(results, times, w, h, body_model, hfov, correction)
    if floor is None:
        return None
    try:
        subjects.save_floor(path.parent, path.stem, floor.to_dict())
    except OSError:
        pass
    return floor


def correct_take(path: Path, results, times, w: int, h: int, body_model: dict, hfov: float,
                 correction=None, again: bool = False):
    """
    Generator of (fraction done, text) that returns (corrected, floor dict or None) of a
    take: its poses corrected as correct does, on the take's floor (take_floor; again:
    fitted again), each with its dynamics and overlay points (PoseResult.dynamics, overlay)
    found on the model that corrected them; without a floor, none.
    """
    correction = correction or kinematics.Correction.defaults()
    floor = yield from scaled(take_floor(path, results, times, w, h, body_model, hfov,
                                         correction, again), 0.0, 0.2)
    sex = _sex(path, body_model)
    corrected = yield from scaled(correct(results, times, w, h, body_model, hfov, correction,
                                          sex, floor, fit=False), 0.2, 0.9)
    if floor is None:
        return corrected, None
    yield 0.9, "Forces and torques"
    dyn = dynamics.Dynamics(body_model, sex, floor)
    rows = dyn.of_take([None if c is None else c.q for c in corrected], times)
    dyn.place_floor([None if c is None else c.q for c in corrected], times)
    camera = kinematics.Camera(w, h, hfov)
    for c, row in zip(corrected, rows):
        if c is not None:
            c.dynamics = row
            c.overlay = dynamics.overlay_points(dyn, c.q, row, camera, (w, h))
    return corrected, floor.to_dict()


def open_take(path: Path, model_key: str | None = None, body_model: dict | None = None,
              hfov: float = 0.0, reason: str = "", correction=None):
    """
    Generator of (fraction done, text) that returns the ReplayTake of a video. model_key:
    the model to run if it has no raw CSV; None: the video only, at the file's own times,
    without poses. body_model: the kinematic_model block to
    correct with, None with the reason why not; correction: as for correct. ValueError or OSError if it cannot be
    opened. Nothing stays open if it fails or is closed.
    """
    reader = FrameReader(path)
    try:
        yield from scaled(reader.scan(), 0.0, 0.1 if model_key else 1.0)
        h, w = reader.frame(0).shape[:2]
        if model_key is None:
            return ReplayTake(path, reader, "", "", "", reader.times(), [], [], "", w, h, None,
                              hfov)
        clock = FileClock(path, reader.fps)
        times = (np.array([clock.t(i) for i in range(len(reader))]) if clock.has_csv
                 else reader.times())
        source = "raw CSV"
        try:
            model_key, poses = read_raw(path.with_name(f"{path.stem}{C.RAW_CSV_SUFFIX}"), w, h)
            results = [poses.get(i, PoseResult()) for i in range(len(reader))]
        except (OSError, ValueError):     # there is none that can be used
            source = C.POSE_MODELS[model_key]
            for_model = _run_model(reader, model_key, times)
            results = yield from scaled(for_model, 0.1, 0.5)
        unit = "m" if model_key == C.CALIB_MODEL else "px"
        corrected = [None] * len(results)
        if model_key != C.CALIB_MODEL:
            body_model, reason = None, f"needs {C.POSE_MODELS[C.CALIB_MODEL]}"
        floor = None
        if body_model is not None:
            corrected, floor = yield from scaled(
                correct_take(path, results, times, w, h, body_model, hfov, correction),
                0.5, 1.0)
            reason = ""
        return ReplayTake(path, reader, source, model_key, unit, times, results, corrected,
                          reason, w, h, body_model, hfov, floor)
    except BaseException:        # also when the generator is closed
        reader.close()
        raise


def read_movement(path: Path, body_model: dict, hfov: float, correction=None):
    """
    Generator of (fraction done, text) that returns (times, corrected, w, h) of a take: its
    poses from its raw CSV, corrected with body_model as open_take does. Only the first frame
    of the video is read, for its size. ValueError or OSError if the take has no CSV, no raw
    CSV of C.CALIB_MODEL or no frame.
    """
    cap = open_capture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"{path.name}: no frames could be read")
    h, w = frame.shape[:2]
    clock = FileClock(path, fps)
    if not clock.has_csv:
        raise ValueError(f"{path.name}: no CSV of the take")
    times = np.array(clock.times, float)
    key, poses = read_raw(path.with_name(f"{path.stem}{C.RAW_CSV_SUFFIX}"), w, h)
    if key != C.CALIB_MODEL:
        raise ValueError(f"{path.name}: needs {C.POSE_MODELS[C.CALIB_MODEL]}")
    results = [poses.get(i, PoseResult()) for i in range(len(times))]
    correction = correction or kinematics.Correction.defaults()
    floor = sex = None
    if correction.physical:          # the saved floor; without one, fitted and not saved
        sex, floor = _sex(path, body_model), saved_floor(path, body_model)
    corrected = yield from correct(results, times, w, h, body_model, hfov, correction, sex, floor)
    return times, corrected, w, h


# ----------------------------------------------------------------------------
# Describing
# ----------------------------------------------------------------------------
def pose_model(path: Path) -> str | None:
    """
    The model key of a video's raw CSV, from its first row; None if it has no rows. OSError,
    ValueError or csv.Error if there is none that can be read.
    """
    rows = raw_rows(path.with_name(f"{path.stem}{C.RAW_CSV_SUFFIX}"))
    try:
        row = next(rows, None)
    finally:
        rows.close()
    return None if row is None else row["model"]


def _csv_end(path: Path) -> tuple[int, float] | None:
    """(frame, t_s) of the last row of a take's CSV, None if there is none; the rest is not read."""
    try:
        with open(path, "rb") as file:
            head = next(csv.reader([file.readline().decode()]))
            file.seek(max(file.tell(), path.stat().st_size - C.CSV_TAIL_BYTES))
            row = next(csv.reader([file.read().decode().splitlines()[-1]]))
        return int(row[head.index("frame")]), float(row[head.index("t_s")])
    except (OSError, ValueError, IndexError, StopIteration, csv.Error):
        return None


def _length_text(frames: int, seconds: float) -> str:
    fps = f"   {(frames - 1) / seconds:.1f} fps" if frames > 1 and seconds > 0 else ""
    return f"{seconds:.1f} s   {frames} frames{fps}"


def describe(path: Path) -> str:
    """
    A line per fact about a video: whose take it is, its kind and note, length, size, camera
    angle and poses, and the file. What is not known is left out. No frame is decoded.
    """
    lines = [path.name]
    folder = subjects.person_folder(path)
    if folder is not None:
        lines.append(subjects.load(folder).label)
    kind = subjects.take_kind(path.stem)
    if kind is not None:
        lines.append(f"{C.TAKE_KINDS[kind]} take")
    try:
        info = subjects.info(path.parent, path.stem)
    except (OSError, ValueError) as err:
        info = {}
        lines.append(str(err))
    if info.get("note"):
        lines.append(f"Note: {info['note']}")

    end = _csv_end(path.with_suffix(".csv"))
    if end is not None:
        lines.append(_length_text(end[0] + 1, end[1]))
    try:
        cap = open_capture(path)
    except ValueError:
        lines.append("Not a readable video")
    else:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if end is None and frames > 0:
            lines.append(_length_text(frames,
                                      (frames - 1) * frame_step(cap.get(cv2.CAP_PROP_FPS))))
        lines.append(f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f} x "
                     f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} px")
        cap.release()
    if info.get("camera_hfov_deg"):
        lines.append(f"Field of view {info['camera_hfov_deg']:g}°")
    try:
        key = pose_model(path)
        if key is not None:
            lines.append(f"Poses: raw CSV, {C.POSE_MODELS.get(key, key)}")
    except (OSError, ValueError, csv.Error):
        lines.append("Poses: none stored")
    try:
        stat = path.stat()
        lines.append(f"{stat.st_size / 1e6:.1f} MB   "
                     f"{datetime.fromtimestamp(stat.st_mtime):%Y-%m-%d %H:%M}")
    except OSError as err:
        lines.append(err.strerror or str(err))
    return "\n".join(lines)
