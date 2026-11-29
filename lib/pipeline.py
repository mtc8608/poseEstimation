"""
lib/pipeline.py

The work of the Live tab, in threads, so that the window only has to show the results:

    camera --> model --> inverse kinematics --> results()
                   \\--> recorder

    Config    what to run: pose model, body model
    Take      a recording: asked for with Pipeline.arm, then filled in by the threads
    Result    the poses of one frame
    Pipeline  starts and stops the threads of a camera

Outside a take only the newest frame counts: one that still waits when the next arrives is
dropped. Frames of a take are all kept, in order, and wait up to constants.TAKE_QUEUE_MB;
beyond that they are refused before anything is done with them, so the rows of the CSVs
still match the frames of the video.

Only NumPy, OpenCV and the models run here for long, and they let other threads run
meanwhile. No user interface: the window asks for results() and events(). Fixed values are
in constants.py.
"""

import csv
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import constants as C
from lib.kinematics import Correction, PoseSolver
from lib.models import PoseResult
from lib.utils import Ema, write_pose_row, write_rows


# ----------------------------------------------------------------------------
# What goes through the pipeline
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    model_key: str
    model: object             # wrapper of lib/models.py
    body_model: dict | None   # kinematic_model block to correct with, or None
    hfov: float               # field of view to use with it
    reason: str               # why there is no body model
    correction: Correction    # how to correct
    generation: int           # grows with every change

    @property
    def can_correct(self) -> bool:
        return self.body_model is not None and self.model_key == C.CALIB_MODEL


@dataclass(eq=False)
class Take:
    folder: Path
    kind: str                 # key of constants.TAKE_KINDS
    deadline: float           # perf_counter time from which a frame starts it
    t_start: float | None = None      # time of its first frame
    frames: int = 0           # written so far
    lost: int = 0             # refused because too much was waiting
    failed: bool = False      # it could not be started
    csv_path: Path | None = None
    video_path: Path | None = None    # None: the video could not be opened


@dataclass(eq=False)
class Packet:
    """A frame on its way; end: no frame, the take is over."""

    t: float = 0.0            # perf_counter time the frame was read
    image: np.ndarray | None = None   # BGR, never written to: it is recorded
    take: Take | None = None
    end: bool = False
    config: Config | None = None      # given by the model thread, kept from there on
    res: PoseResult | None = None

    @property
    def size(self) -> int:
        return 0 if self.image is None else self.image.nbytes


@dataclass(eq=False)
class Result:
    t: float
    take: Take | None
    config: Config | None
    res: PoseResult | None = None
    corrected: PoseResult | None = None
    ik_text: str = ""         # for the status line
    end: bool = False         # no poses: the take is over


class Inbox:
    """
    Where packets wait for a thread. A packet outside a take takes the place of one that
    waits; those of a take all wait, up to a number or a size.
    """

    def __init__(self, max_packets: int | None = None, max_bytes: float | None = None):
        self._waiting = deque()
        self._bytes = 0       # of the packets of takes
        self._max_packets, self._max_bytes = max_packets, max_bytes
        self._closed = False
        self._change = threading.Condition()

    def _full(self, packet) -> bool:
        if packet.end:
            return False
        return ((self._max_packets is not None and len(self._waiting) >= self._max_packets)
                or (self._max_bytes is not None and self._bytes > 0
                    and self._bytes + packet.size > self._max_bytes))

    def put(self, packet: Packet, wait: bool = False) -> str:
        """"kept", "replaced" another one, or "refused": full (unless wait) or closed."""
        with self._change:
            replaced = False
            while self._waiting and self._waiting[-1].take is None:
                self._waiting.pop()
                replaced = True
            if packet.take is not None:
                while wait and not self._closed and self._full(packet):
                    self._change.wait()
            if self._closed or (packet.take is not None and self._full(packet)):
                return "refused"
            self._waiting.append(packet)
            if packet.take is not None:
                self._bytes += packet.size
            self._change.notify_all()
            return "replaced" if replaced else "kept"

    def get(self) -> Packet | None:
        """The next packet, None when it is closed and empty."""
        with self._change:
            while not self._waiting and not self._closed:
                self._change.wait()
            if not self._waiting:
                return None
            packet = self._waiting.popleft()
            if packet.take is not None:
                self._bytes -= packet.size
            self._change.notify_all()
            return packet

    def close(self, discard: bool = False):
        """Take no more packets; of those that wait only a take's are still given out."""
        with self._change:
            self._closed = True
            kept = [] if discard else [p for p in self._waiting if p.take is not None]
            self._waiting = deque(kept)
            self._bytes = sum(p.size for p in kept)
            self._change.notify_all()


# ----------------------------------------------------------------------------
# The threads
# ----------------------------------------------------------------------------
class Pipeline:
    """
    The threads of one camera (anything with read() and release(), as cv2.VideoCapture);
    t_base is the time from which the models' timestamps count. Its methods are called
    by the window's thread only.
    """

    def __init__(self, capture, config: Config, t_base: float):
        self.camera_fps = 0.0     # smoothed
        self.skipped = 0          # frames outside takes that the models did not see
        self._capture = capture
        self._config = config
        self._t_base = t_base
        self._stopping = threading.Event()
        self._lock = threading.Lock()     # of the fields below
        self._armed = None        # Take that waits for its first frame
        self._take = None         # Take that is being filled
        self._results = deque(maxlen=C.RESULTS_MAX)
        self._newest = None       # (image, Result) not shown yet
        self._events = []
        self._to_model = Inbox(max_bytes=C.TAKE_QUEUE_MB * 1e6)
        self._to_ik = Inbox(max_packets=C.STAGE_QUEUE_FRAMES)
        self._to_recorder = Inbox(max_packets=C.STAGE_QUEUE_FRAMES)
        self._threads = {name: threading.Thread(target=self._guard, args=(name, body),
                                                name=f"pipeline {name}", daemon=True)
                         for name, body in (("camera", self._camera), ("model", self._model),
                                            ("ik", self._ik), ("recorder", self._recorder))}

    def start(self):
        for thread in self._threads.values():
            thread.start()

    def stop(self):
        """End the threads; what was read of a take is still written."""
        self._stopping.set()
        self._threads["camera"].join(C.CAMERA_STOP_S)
        self._to_model.close()        # already, unless the camera hangs
        for name in ("model", "ik", "recorder"):
            self._threads[name].join()

    @property
    def camera_alive(self) -> bool:
        """The camera is still held, after stop(): a read of it hangs."""
        return self._threads["camera"].is_alive()

    def configure(self, config: Config):
        """Use another configuration from the next frame on."""
        self._config = config

    def arm(self, take: Take):
        """Start a take with the first frame at its deadline or after."""
        with self._lock:
            self._armed = take

    def disarm(self) -> bool:
        """Forget the armed take; False if there is none, or it has started."""
        with self._lock:
            armed, self._armed = self._armed, None
            return armed is not None

    def results(self):
        """
        (Results since the last call, newest): newest is (image, Result) of the last
        frame, None if that was given before.
        """
        with self._lock:
            out = list(self._results)
            self._results.clear()
            newest, self._newest = self._newest, None
            return out, newest

    def events(self) -> list:
        """
        What happened since the last call: ("started", take), ("saved", take, error text),
        ("failed_take", take, text), or ("camera" / "model" / "ik" / "recorder", text) when
        that thread ended with an error.
        """
        with self._lock:
            out, self._events = self._events, []
            return out

    def _tell(self, *event):
        with self._lock:
            self._events.append(event)

    def _guard(self, name, body):
        """Run a thread's body. Whatever happens, the threads after it come to an end."""
        try:
            body()
        except Exception as err:     # cameras, models and disks fail in many ways
            self._tell(name, str(err) or type(err).__name__)
            self._stopping.set()
            if name != "camera":
                self._to_model.close(discard=True)
        finally:
            if name == "camera":
                self._to_model.close()
            elif name == "model":
                self._to_ik.close()
                self._to_recorder.close()
            elif name == "ik":
                self._to_ik.close(discard=True)
            else:
                self._to_recorder.close(discard=True)

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def _camera(self):
        interval, last = Ema(), None
        try:
            while not self._stopping.is_set():
                ok, image = self._capture.read()
                if self._stopping.is_set():
                    break
                if not ok:
                    raise OSError("Camera read failed; camera stopped.")
                t = time.perf_counter()
                if last is not None and t > last:
                    self.camera_fps = 1 / interval.update(t - last)
                last = t
                take = self._take_of(t)
                outcome = self._to_model.put(Packet(t, image, take))
                if outcome == "refused" and take is not None:
                    take.lost += 1
                elif outcome == "replaced":
                    self.skipped += 1
        finally:
            # Here and nowhere else: releasing it during a read can crash.
            self._capture.release()

    def _take_of(self, t) -> Take | None:
        """The take a frame read at t belongs to."""
        ended = None
        with self._lock:
            take = self._take
            if take is not None and (take.failed
                                     or t - take.t_start >= C.CAPTURE_DURATION_S):
                ended, self._take = take, None
            if self._take is None and self._armed is not None and t >= self._armed.deadline:
                # Frame 0 of the CSVs and the video.
                self._take, self._armed = self._armed, None
                self._take.t_start = t
            take = self._take
        if ended is not None and not ended.failed:
            self._to_model.put(Packet(take=ended, end=True))
        return take

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def _model(self):
        while (packet := self._to_model.get()) is not None:
            packet.config = config = self._config
            if not packet.end:
                # On the unmirrored frame: a flip swaps left and right.
                packet.res = config.model.process(
                    packet.image, int((packet.t - self._t_base) * 1000))
            if packet.take is not None:
                self._to_recorder.put(packet, wait=True)
            self._to_ik.put(packet, wait=True)

    # ------------------------------------------------------------------
    # Inverse kinematics: for overlay and plots only, files keep the raw pose
    # ------------------------------------------------------------------
    def _ik(self):
        solver = used = None      # used: (generation, width, height) it is for
        while (packet := self._to_ik.get()) is not None:
            result = Result(packet.t, packet.take, packet.config, packet.res, end=packet.end)
            if not packet.end:
                config, (h, w) = packet.config, packet.image.shape[:2]
                if used != (config.generation, w, h):
                    # No pose across a switch of person, model or size.
                    solver, used = None, (config.generation, w, h)
                if not config.can_correct:
                    reason = config.reason or f"needs {C.POSE_MODELS[C.CALIB_MODEL]}"
                    result.ik_text = f"   corrected: {reason}"
                else:
                    try:
                        if solver is None:
                            solver = PoseSolver(config.body_model, w, h, config.hfov,
                                                config.correction)
                        result.corrected = solver.solve(packet.res, packet.t)
                    except Exception as err:     # no corrected pose, nothing worse
                        solver = None
                        result.ik_text = f"   corrected: failed ({err})"
            with self._lock:
                self._results.append(result)
                if not packet.end:
                    self._newest = packet.image, result

    # ------------------------------------------------------------------
    # Recorder
    # ------------------------------------------------------------------
    def _recorder(self):
        files = None              # _Files of the take that is being written
        try:
            while (packet := self._to_recorder.get()) is not None:
                take = packet.take
                if take.failed:
                    continue
                if packet.end:
                    if files is not None:
                        files = self._save(files)
                    continue
                if files is None and not take.frames:
                    try:
                        files = _Files(take, packet.image)
                    except OSError as err:
                        take.failed = True
                        self._tell("failed_take", take, f"Could not start the take: {err}")
                        continue
                    self._tell("started", take)
                if files is None:        # it could not be written to the end
                    continue
                try:
                    files.write(packet)
                except Exception as err:     # keep what there is
                    files = self._save(files, str(err) or type(err).__name__)
        finally:
            if files is not None:
                self._save(files)

    def _save(self, files, error=""):
        """Close the files of a take and say so; returns None, for no files."""
        try:
            files.close()
        except OSError as err:
            error = error or str(err)
        if error:
            files.take.failed = True     # the camera gives it no more frames
        self._tell("saved", files.take, error)
        return None


class _Files:
    """The files of a take: two CSVs and the video. OSError if a CSV cannot be opened."""

    def __init__(self, take: Take, image):
        self.take = take
        h, w = image.shape[:2]
        stem = f"{take.kind}_{datetime.now():%Y%m%d_%H%M%S}"
        path = take.folder / f"{stem}.csv"
        self._csv = open(path, "x", newline="")      # never over an existing take
        try:
            self._raw = open(take.folder / f"{stem}{C.RAW_CSV_SUFFIX}", "x", newline="")
        except OSError:
            self._csv.close()
            path.unlink(missing_ok=True)
            raise
        take.csv_path = path
        self._pose_writer, self._raw_writer = csv.writer(self._csv), csv.writer(self._raw)
        self._pose_writer.writerow(C.POSE_CSV_HEADER)
        self._raw_writer.writerow(C.RAW_CSV_HEADER)
        video = take.folder / f"{stem}{C.VIDEO_EXT}"
        self._video = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*C.VIDEO_FOURCC),
                                      C.VIDEO_FPS, (w, h))
        if self._video.isOpened():
            take.video_path = video
        else:                     # the CSVs go on without it
            self._video = None

    def write(self, packet: Packet):
        take, config, res = self.take, packet.config, packet.res
        h, w = packet.image.shape[:2]
        t = packet.t - take.t_start      # seconds since this take started
        if self._video is not None:
            self._video.write(packet.image)     # raw BGR, unmirrored, no overlays
        write_pose_row(self._pose_writer, take.frames, t, config.model_key, res, w, h)
        if res.found:
            write_rows(self._raw_writer, take.frames, t, config.model_key, res.raw,
                       config.model.joint_names, w, h)
        take.frames += 1

    def close(self):
        try:
            if self._video is not None:
                self._video.release()    # finalises the .mp4 index
        finally:
            try:
                self._csv.close()
            finally:
                self._raw.close()
