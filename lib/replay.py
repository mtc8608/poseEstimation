"""
lib/replay.py

The poses and the frames of a video that is played back:

    FileClock    time of each frame of a take, from its CSV
    FrameReader  any frame of a video file, by its number
    read_raw     the poses in a raw CSV
    ReplayTake   what is known of a video: its poses, original and corrected
    open_take    makes the ReplayTake of a video
    correct      corrects the poses of one again, with other parameters

A take's poses are those of its raw CSV; a video without one is run through a model.
No user interface here, and no file is written. Fixed values are in constants.py.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import constants as C
from lib import kinematics
from lib.models import PoseResult, load_model, to_common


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
        self.fps = fps if np.isfinite(fps) and fps > 0 else C.VIDEO_FPS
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
        return float(self.times[last]) + (frame_idx - last) / self.fps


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
        self._cap = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        self._next = 0         # number of the frame that is read next
        self._shown = None     # (number, frame) last given
        if not self._cap.isOpened():
            self.close()
            raise ValueError(f"{self.path.name}: not a readable video")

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
        fps = self.fps if np.isfinite(self.fps) and self.fps > 0 else C.VIDEO_FPS
        for k in range(1, len(t)):
            if t[k] <= t[k - 1]:        # a file without usable times
                t[k] = t[k - 1] + 1 / fps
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
    def cell(text):
        return float(text) if text else np.nan

    key, found = None, {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != C.RAW_CSV_HEADER:
            raise ValueError(f"{path.name}: not a raw CSV of a take")
        try:
            for row in reader:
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


def correct(results, times, w: int, h: int, body_model: dict, hfov: float, correction=None):
    """
    Generator of (fraction done, text) that returns the corrected pose of every frame.
    correction: a kinematics.Correction, None for the saved one.
    """
    solver = kinematics.PoseSolver(body_model, w, h, hfov, correction)
    return (yield from kinematics.correct_take(solver, results, times))


def open_take(path: Path, model_key: str, body_model: dict | None, hfov: float, reason: str,
              correction=None):
    """
    Generator of (fraction done, text) that returns the ReplayTake of a video. model_key:
    the model to run if it has no raw CSV; body_model: the kinematic_model block to
    correct with, None with the reason why not; correction: as for correct. ValueError or OSError if it cannot be
    opened. Nothing stays open if it fails or is closed.
    """
    reader = FrameReader(path)
    try:
        for done, text in reader.scan():
            yield 0.1 * done, text
        h, w = reader.frame(0).shape[:2]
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
            results = yield from _scaled(for_model, 0.1, 0.5)
        unit = "m" if model_key == C.CALIB_MODEL else "px"
        corrected = [None] * len(results)
        if model_key != C.CALIB_MODEL:
            body_model, reason = None, f"needs {C.POSE_MODELS[C.CALIB_MODEL]}"
        if body_model is not None:
            corrected = yield from _scaled(
                correct(results, times, w, h, body_model, hfov, correction), 0.5, 1.0)
            reason = ""
        return ReplayTake(path, reader, source, model_key, unit, times, results, corrected,
                          reason, w, h, body_model, hfov)
    except BaseException:        # also when the generator is closed
        reader.close()
        raise


def _scaled(steps, start, end):
    """The steps of a generator between two fractions; returns what it returns."""
    while True:
        try:
            done, text = next(steps)
        except StopIteration as stop:
            return stop.value
        try:
            yield start + (end - start) * done, text
        except GeneratorExit:
            steps.close()
            raise
