"""
interface/processes/pipeline.py

The work of the Live tab, in threads, so that the window only has to show the results:

    camera --> model --> inverse kinematics --> predict --> results()
                   \\--> recorder

    Config      what to run: pose model, body model
    _Floor      the floor under the person on Live, fitted while they stand still
    Prediction  which movement model labels the corrected poses, and how
    Take        a recording: asked for with Pipeline.arm, then filled in by the threads
    Result      the poses of one frame
    Pipeline    starts and stops the threads of a camera

The predict thread gives the corrected poses to a trained movement model, which runs in a
process of its own (interface/processes/predict_process.py), on every Nth frame and on the
last frames it sees back; the label is held between, and kept at least some frames
(lib.learning.predict.Hold). The held labels and the poses' joint angles also count the
repetitions, by the method set with set_reps (lib.learning.reps); the counts start at 0 when
the model, the method or its settings change, or with reset_reps, and are never saved. The
methods that need no labels (reps.PERIODIC) count every frame with a corrected pose, with or
without a Prediction; without one, the thread otherwise only passes the results on. The labels of a
take's frames are written beside it when it ends (lib.learning.predict.save_live); a Prediction
given during a take counts from the end of that take.

Outside a take only the newest frame counts: one that still waits when the next arrives is
dropped. Frames of a take are all kept, in order, and wait up to constants.TAKE_QUEUE_MB;
beyond that they are refused before anything is done with them, so the rows of the CSVs
still match the frames of the video.

The inverse kinematics thread corrects with the Kinematic or the Physical model
(Correction.physical) and finds the forces and torques of the corrected poses
(lib/modeling/dynamics.py) on a floor fitted to the poses of seconds 1 to 3 (else 0 to 2)
after it starts with a person, after fit_floor and from the first frame of each take, the
person taken to stand still then; without enough poses there is no floor, and no forces.
Nothing of it is saved: Replay fits a take's floor file.

Only NumPy, OpenCV and the models run here for long, and they let other threads run
meanwhile. No user interface: the window asks for results() and events(). Fixed values are
in constants.py.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import constants as C
from lib.common.smoothing import Ema
from lib.common.take_csv import TakeWriter
from lib.common.worker import spawn
from lib.learning import features, reps
from lib.learning.predict import Hold, save_live
from lib.modeling import dynamics
from lib.modeling.kinematics import Camera, Correction, PoseSolver
from lib.modeling.models import PoseResult
from lib.recordings.subjects import take_name


# ----------------------------------------------------------------------------
# What goes through the pipeline
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    model_key: str
    model: object             # wrapper of lib/modeling/models.py
    body_model: dict | None   # kinematic_model block to correct with, or None
    hfov: float               # field of view to use with it
    reason: str               # why there is no body model
    correction: Correction    # how to correct
    generation: int           # grows with every change
    sex: str | None = None    # the person's, for the masses of the Physical model

    @property
    def can_correct(self) -> bool:
        return self.body_model is not None and self.model_key == C.CALIB_MODEL


@dataclass(frozen=True)
class Prediction:
    folder: Path              # of the trained model
    threshold: float | None   # None: the model's tuned ones
    hold: int                 # frames a label is kept at least
    every: int                # the model runs on every Nth frame


@dataclass(eq=False)
class Take:
    folder: Path
    kind: str                 # key of constants.TAKE_KINDS
    deadline: float           # perf_counter time from which a frame starts it
    t_start: float | None = None      # time of its first frame
    frames: int = 0           # written so far
    lost: int = 0             # refused because too much was waiting
    failed: bool = False      # it could not be started
    stopped: bool = False     # the user ended it (Pipeline.stop_take)
    csv_path: Path | None = None
    video_path: Path | None = None    # None: the video could not be opened

    @property
    def limit_s(self) -> float | None:
        """Its length in seconds; None: it runs until it is stopped (a pose take)."""
        return None if self.kind == "pose" else C.CAPTURE_DURATION_S

    def over(self, t: float) -> bool:
        """Whether a frame read at t is past its end."""
        return self.stopped or (self.limit_s is not None
                                and t - self.t_start >= self.limit_s)


@dataclass(eq=False)
class Packet:
    """A frame on its way; end: no frame, the take is over."""

    t: float = 0.0            # perf_counter time the frame was read
    image: np.ndarray | None = None   # BGR, never written to: it is recorded
    take: Take | None = None
    end: bool = False
    config: Config | None = None      # given by the model thread, kept from there on
    res: PoseResult | None = None
    result: "Result | None" = None    # given by the ik thread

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
    floor_text: str = ""      # for the status line: the floor is being fitted, or there is none
    end: bool = False         # no poses: the take is over
    predicted: tuple | None = None    # label path of the movement model, held
    predict_text: str = ""    # for the status line
    reps: tuple | None = None     # (method, {movement: reps}, problem text[, readout]); None: none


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


class _Floor:
    """
    The floor on Live, for the inverse kinematics thread only: fitted (dynamics.static_floor)
    to the Kinematic poses of seconds 1 to 3 (else 0 to 2) from start or again, then used
    for the Physical solver and the forces and torques of each corrected pose.
    """

    def __init__(self):
        self.config = self.floor = self.dyn = None
        self.origin = None        # perf_counter time the fit counts from, None: not fitting
        self.qs, self.ts = [], []

    def start(self, config, camera, size, t: float):
        """A new solver: fit from t, with nothing before."""
        self.config, self.camera, self.size = config, camera, size
        self.floor = self.dyn = None
        self.again(t)

    def again(self, t: float):
        self.origin, self.qs, self.ts = t, [], []

    def watch(self, solver):
        """The Physical solver gives its Kinematic poses while the floor is fitted."""
        if isinstance(solver, dynamics.PhysicalSolver):
            solver.fitting = self.origin is not None

    def step(self, solver, corrected, t: float) -> str:
        """After a frame's solve: collect it, fit when it is time, add the dynamics to
        corrected; the status line's text."""
        if self.origin is not None and t >= self.origin:
            q = (solver.kinematic_q if isinstance(solver, dynamics.PhysicalSolver)
                 else solver.q if corrected is not None else None)
            self.qs.append(None if q is None else np.array(q))
            self.ts.append(t - self.origin)
            if t - self.origin >= max(end for _, end in C.FLOOR_STATIC_WINDOWS_S):
                self._fit(solver)
        if self.dyn is not None:
            if corrected is None:
                self.dyn.live(None, t)
            else:
                row = self.dyn.live(solver.q, t)
                corrected.dynamics = row
                corrected.overlay = dynamics.overlay_points(self.dyn, solver.q, row,
                                                            self.camera, self.size)
        if self.origin is not None:
            return "   floor: stand still"
        return "" if self.floor is not None else "   NO FLOOR: no forces"

    def _fit(self, solver):
        config = self.config
        self.floor = dynamics.static_floor(config.body_model, self.qs, self.ts,
                                           config.body_model.get("version"))
        self.dyn = (None if self.floor is None
                    else dynamics.Dynamics(config.body_model, config.sex, self.floor))
        if self.dyn is not None:
            self.dyn.place_floor(self.qs, self.ts)
        self.origin, self.qs, self.ts = None, [], []
        if isinstance(solver, dynamics.PhysicalSolver):
            solver.fitting = False
            solver.set_floor(self.floor)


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
        self._to_predict = Inbox(max_packets=C.STAGE_QUEUE_FRAMES)
        self._prediction = None   # Prediction asked for, None: none
        self._reps_method = C.REPS_METHOD     # key of C.REPS_METHODS
        self._reps_periodic = reps.Periodic()     # a set's start and end, of reps.PERIODIC
        self._reps_reset = 0      # grows with every reset_reps
        self._floor_asked = None  # perf_counter time of the last fit_floor
        self._threads = {name: threading.Thread(target=self._guard, args=(name, body),
                                                name=f"pipeline {name}", daemon=True)
                         for name, body in (("camera", self._camera), ("model", self._model),
                                            ("ik", self._ik), ("predict", self._predict),
                                            ("recorder", self._recorder))}

    def start(self):
        for thread in self._threads.values():
            thread.start()

    def stop(self):
        """End the threads; what was read of a take is still written."""
        self._stopping.set()
        self._threads["camera"].join(C.CAMERA_STOP_S)
        self._to_model.close()        # already, unless the camera hangs
        for name in ("model", "ik", "predict", "recorder"):
            self._threads[name].join()

    @property
    def camera_alive(self) -> bool:
        """The camera is still held, after stop(): a read of it hangs."""
        return self._threads["camera"].is_alive()

    def configure(self, config: Config):
        """Use another configuration from the next frame on."""
        self._config = config

    def set_prediction(self, prediction: Prediction | None):
        """Label the movement with another model or none, from the next frame outside a take."""
        self._prediction = prediction

    def set_reps(self, method: str, periodic: reps.Periodic | None = None):
        """Count the repetitions by another method (key of C.REPS_METHODS) and start and end
        of a set (reps.Periodic; None: as they are), from 0."""
        if periodic is not None:
            self._reps_periodic = periodic
        self._reps_method = method

    def reset_reps(self):
        """Count the repetitions from 0 again."""
        self._reps_reset += 1

    def fit_floor(self):
        """Fit the floor again, to the frames of seconds 1 to 3 from now."""
        self._floor_asked = time.perf_counter()

    def arm(self, take: Take):
        """Start a take with the first frame at its deadline or after."""
        with self._lock:
            self._armed = take

    def stop_take(self, take: Take):
        """End a running take at the next frame; it is saved as usual."""
        with self._lock:
            take.stopped = True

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
        ("failed_take", take, text), ("saved_predicted", take, path or None, error text), or
        ("camera" / "model" / "ik" / "predict" / "recorder", text) when that thread ended with
        an error.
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
                self._to_predict.close()
            elif name == "predict":
                self._to_predict.close(discard=True)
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
            if take is not None and (take.failed or take.over(t)):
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
        floor = _Floor()
        asked = self._floor_asked
        take = None               # the last take seen: its first frame fits the floor again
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
                            if config.correction.physical:
                                solver = dynamics.PhysicalSolver(
                                    config.body_model, w, h, config.hfov, config.correction,
                                    config.sex)
                            else:
                                solver = PoseSolver(config.body_model, w, h, config.hfov,
                                                    config.correction)
                            floor.start(config, Camera(w, h, config.hfov), (w, h), packet.t)
                        if self._floor_asked != asked:
                            asked = self._floor_asked
                            floor.again(asked)
                        if packet.take is not None and packet.take is not take:
                            floor.again(packet.take.t_start)
                        floor.watch(solver)
                        result.corrected = solver.solve(packet.res, packet.t)
                        result.floor_text = floor.step(solver, result.corrected, packet.t)
                    except Exception as err:     # no corrected pose, nothing worse
                        solver = None
                        result.ik_text = f"   corrected: failed ({err})"
            take = packet.take if packet.take is not None else take
            packet.result = result
            self._to_predict.put(packet, wait=True)

    # ------------------------------------------------------------------
    # Movement model: for overlay and the take's labels file
    # ------------------------------------------------------------------
    def _predict(self):
        model = _Model()
        prediction, take = None, None         # in use, and the take its labels are of
        labels, ran = [], False               # of that take's frames; the model ran on one
        counter, counting = None, None        # reps.Counter, and (model, method, ...) it is of
        try:
            while (packet := self._to_predict.get()) is not None:
                result = packet.result
                if packet.end:
                    if packet.take is take and take is not None:
                        self._save_labels(take, prediction, labels, ran)
                        take, labels, ran = None, [], False
                else:
                    if packet.take is not take:       # a take starts: its frames alone
                        take, labels, ran = packet.take, [], False
                        model.restart()
                    if take is None and self._prediction != prediction:
                        prediction = self._prediction
                        model.use(prediction)
                    model.generation(packet.config.generation)
                    result.predicted, result.predict_text = model.step(result)
                    method = self._reps_method
                    if method in reps.PERIODIC:       # no labels: every frame, any model
                        now = (None, method, self._reps_reset, self._reps_periodic)
                        if now != counting:
                            counter, counting = reps.make(method, (), {}, now[3]), now
                        state, _world, _t, valid = features.from_poses([result.corrected],
                                                                       [result.t])
                        counter.step(None, state[0], result.t, bool(valid[0]))
                        result.reps = (method, dict(counter.counts), counter.problem,
                                       counter.status)
                    elif model.ready and not model.failed:
                        now = (model.loaded, method, self._reps_reset, None)
                        if now != counting:
                            counter, counting = reps.make(method, model.nodes, model.peaks), now
                        counter.step(result.predicted, model.state, result.t, model.valid)
                        result.reps = (method, dict(counter.counts), counter.problem)
                    if take is not None:
                        labels.append(result.predicted)
                        ran = ran or model.ready
                with self._lock:
                    self._results.append(result)
                    if not packet.end:
                        self._newest = packet.image, result
        finally:
            model.close()

    def _save_labels(self, take, prediction, labels, ran):
        """Write the labels of a take's frames beside it, if the model ran on any."""
        if not ran or prediction is None:
            return
        if take.csv_path is None:
            self._tell("saved_predicted", take, None, "the take has no files")
            return
        path = take.csv_path.with_name(take.csv_path.stem + C.PREDICTED_SUFFIX)
        try:
            save_live(path, prediction.folder.name, prediction.threshold, prediction.hold,
                      prediction.every, labels[:take.frames] if take.frames else labels)
        except OSError as err:
            self._tell("saved_predicted", take, None, str(err) or type(err).__name__)
            return
        self._tell("saved_predicted", take, path, "")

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


class _Model:
    """
    The movement model of the predict thread, in its own process: started when a Prediction
    is given, its answers awaited without holding the frames up while it loads.
    """

    def __init__(self):
        self.prediction = None
        self.process = self.conn = None
        self.ready = False        # loaded
        self.failed = ""          # why it cannot be used
        self.frames = 0           # how many frames it is given at once
        self.nodes, self.peaks = [], {}     # its label paths; reps.learn_peaks' answer
        self.loaded = 0           # grows with every model that is ready
        self.state, self.valid = None, False    # joint angles of the last frame, it has a pose
        self._buffer = deque()    # (state, world, t, valid) of the last frames
        self._hold = None
        self._count = 0           # frames since the start, for every
        self._raw = None          # its last label, held between the frames it runs on
        self._ms = None
        self._generation = None

    def use(self, prediction):
        """Load another model, None for none."""
        self.close()
        self.prediction = prediction
        if prediction is None:
            return
        try:
            self.process, self.conn = spawn("interface.processes.predict_process:serve")
            self.conn.send(("model", str(prediction.folder), prediction.threshold))
        except OSError as err:
            self.failed = f"cannot start: {err}"
        self.restart()

    def restart(self):
        """No frames before this one count."""
        self._buffer.clear()
        self._hold = Hold(self.prediction.hold) if self.prediction is not None else None
        self._count, self._raw = 0, None

    def generation(self, generation):
        """No frames of another person, pose model or size count."""
        if generation != self._generation:
            self._generation = generation
            self.restart()

    def step(self, result) -> tuple:
        """(held label path or None, text for the status line) of a frame's Result."""
        if self.prediction is None:
            return None, ""
        if not self.ready and not self.failed:
            self._answer(block=False)
        if self.failed:
            return None, f"   predict: {self.failed}"
        if not self.ready:
            return None, "   predict: loading"
        state, world, t, valid = features.from_poses([result.corrected], [result.t])
        self.state, self.valid = state[0], bool(valid[0])
        self._buffer.append((state[0], world[0], t[0], valid[0],
                             features.roots([result.corrected])[0]))
        while len(self._buffer) > self.frames:
            self._buffer.popleft()
        if self._count % self.prediction.every == 0:
            if valid[0]:
                arrays = [np.stack([row[i] for row in self._buffer]) for i in range(5)]
                self.conn.send(("window", *arrays))
                self._answer(block=True)
            else:
                self._raw = None
        self._count += 1
        held = self._hold.step(self._raw)
        if self.failed:
            return None, f"   predict: {self.failed}"
        return held, f"   predict {self._ms:4.1f} ms" if self._ms is not None else ""

    def _answer(self, block: bool):
        """Take what the process says; block: wait for it."""
        try:
            if not block and not self.conn.poll():
                return
            kind, *about = self.conn.recv()
        except (EOFError, OSError):
            self.failed = "its process ended"
            return
        if kind == "ready":
            frames, _levels, nodes, self.peaks = about
            self.nodes = [tuple(n) for n in nodes]
            self.frames, self.ready = max(frames, C.LIVE_PREDICT_MIN_FRAMES), True
            self.loaded += 1
        elif kind == "path":
            path, self._ms = about
            self._raw = tuple(path) if path is not None else None
        else:
            self.failed = about[0]

    def close(self):
        process, conn = self.process, self.conn
        self.process = self.conn = None
        self.prediction, self.ready, self.failed, self._ms = None, False, "", None
        if process is not None:
            conn.close()             # it ends when it notices
            process.join(C.PLOT_STOP_S)
            if process.is_alive():
                process.terminate()
                process.join()


class _Files:
    """The files of a take: two CSVs and the video. OSError if a CSV cannot be opened."""

    def __init__(self, take: Take, image):
        self.take = take
        h, w = image.shape[:2]
        stem = take_name(take.folder, take.kind)
        path = take.folder / f"{stem}.csv"
        self._csvs = TakeWriter(path, take.folder / f"{stem}{C.RAW_CSV_SUFFIX}",
                                "x")      # never over an existing take
        take.csv_path = path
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
        self._csvs.write(take.frames, t, config.model_key, res, config.model.joint_names, w, h)
        take.frames += 1

    def close(self):
        try:
            if self._video is not None:
                self._video.release()    # finalises the .mp4 index
        finally:
            self._csvs.close()
