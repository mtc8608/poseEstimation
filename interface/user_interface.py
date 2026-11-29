"""
interface/user_interface.py

A small Tkinter window for the pose sandbox: a bar with the Settings button, and below it
three tabs. Live:

    +-----------------------------------------------------------+
    |  [Settings]                                               |  bar
    +-----------------------------------------------------------+
    |  [Capture]  (o) MediaPipe ( ) MoveNet ( ) YOLO            |
    |  [x] Show skeleton   [ ] Show corrected   P001            |  controls
    +------------------------------+----------------------------+
    |                              |  signal picker: a tab per  |
    |  live video                  |  body region; original,    |
    |                              |  corrected and colour      |
    +------------------------------+----------------------------+
    |  plots of the ticked signals, one per quantity, over time |  plots
    +-----------------------------------------------------------+
    |  fps, inference time, recording time , frames, file name  |  status
    +-----------------------------------------------------------+

Replay: plays a video file back and forth, see interface/replay_tab.py.
Individuals: the people who are recorded, their data and their takes, see
interface/subjects_tab.py. Play there opens a take on the Replay tab, as Load does.
Import there makes a take of a video file (import_take), with constants.CALIB_MODEL
for a calibration and the selected model for a pose take. Export there writes copies
of takes' videos to constants.EXPORTS_DIR.
Leaving the Live tab releases the camera, returning opens it again; leaving the Replay
tab pauses it. The other tabs are locked during the Capture prompt, the countdown and the
take, and while the Settings window is open.

Run it from the project folder with the project venv:

    .venv/bin/python run.py

What each control does
    (camera)             opens when the window does.
    Capture              asks who is recorded (the individual selected on the
                         Individuals tab is suggested; a new one can be added)
                         and for what: a pose or a calibration take
                         (constants.TAKE_KINDS, also the file name's prefix; a
                         calibration selects constants.CALIB_MODEL). It then
                         runs a constants.COUNTDOWN_S countdown (big digit over the
                         video); pressing it again during the countdown
                         cancels. At zero a take starts: the 18
                         points go to a new CSV in the individual's folder in
                         recordings/, the model's full output to a second one
                         ending in constants.RAW_CSV_SUFFIX, and the raw camera
                         frames (unmirrored, no overlays) to an .mp4 with the
                         same name. The take always runs for
                         constants.CAPTURE_DURATION_S seconds; the last
                         constants.CAPTURE_HIGHLIGHT_S are counted down with a
                         red digit. The points CSV has one row per frame
                         (constants.POSE_CSV_HEADER), the raw one a row per
                         joint (constants.RAW_CSV_HEADER), with frame and t_s
                         counted from the start of that take; CSV frame N is
                         video frame N.
    Settings             edits the numbers, toggles, paths and colours listed in
                         settings.py and stores them in settings.json. Fields
                         marked * apply at the next launch, the others on Save.
                         Greyed out during the countdown and the take; Capture
                         is greyed out while the window is open.
    MediaPipe / MoveNet / YOLO
                         selects the one model that gives the joint locations
                         for the skeleton, plots and CSV. A model is
                         loaded the first time it is selected. Greyed out
                         during the prompt, countdown and take.
    Show skeleton        show or hide the skeleton. The model keeps running
                         and recording either way.
    Show corrected       show or hide the skeleton corrected by the individual's
                         fitted body model (lib.kinematics.PoseSolver, with
                         inertia between frames), in
                         constants.COLOUR_CORRECTED, with thinner lines on top.
                         The pose is corrected whenever it can be, for the plots;
                         files keep the raw pose. The active individual's model
                         is used. Red and disabled without a converged model,
                         grey with the 2D models; the status line says why.

Signal picker and plots
    A signal (lib/signals.py) is a point's x, y, z or speed, the angle at a joint, or
    a joint angle of the body model. Each can be plotted as original (thick, lighter
    shade) and as corrected (thin, full colour, on top); the body model's joint angles
    only as corrected. The choice is kept in settings.json and shared by the Live and
    the Replay tab.
    With MediaPipe positions are world coordinates (metres, hips at the origin, y
    downwards). MoveNet and YOLO are 2D: x and y are image pixels, z is empty, and
    angle and speed (px/s) are those of the projection on the image. Corrected
    positions are in the body model's own metres, whose scale differs a little from
    MediaPipe's. Angles are unsigned, 180 deg = straight. Speed is the frame-to-frame
    speed, EMA-smoothed. Points below constants.SIGNAL_SCORE_THRESHOLD are a gap in
    the original's curve; the corrected one goes on.
    The plots scroll live over the last constants.PLOT_WINDOW_S seconds. When a
    take starts they restart at t = 0 (the CSV's t_s); when it ends they freeze
    on the take until Capture is used again.

All the pose work lives in the lib/ folder, all fixed values in constants.py, the
Settings window in interface/settings_window.py, the Replay and Individuals tabs in
interface/replay_tab.py and interface/subjects_tab.py; this file only builds the main
window and calls them.

How the loop works (and why there are no threads)
    Tkinter must be driven from one thread, its "main loop". Instead of a
    while-loop we schedule a function, _tick(), with root.after(). Each tick
    reads one frame, runs the model(s), draws, records, updates the labels and
    schedules the next tick. cap.read() waits for the camera's next frame
    (about 33 ms at 30 fps), so the window still has time to handle clicks
    between frames. Keeping it all on one thread means nothing in here needs
    locks.
"""

import csv                      # writing the landmark recording
import math                     # ceil for the countdown digit
import shutil                   # copies an imported video
import time                     # timestamps and fps measurement
import tkinter as tk            # the standard-library GUI toolkit
from datetime import datetime   # names each recording after its start time
from pathlib import Path
from tkinter import ttk         # the tabs

import cv2                      # colour conversion, flipping, joining panels
from PIL import Image, ImageTk  # turns a numpy frame into something Tk can show

import constants as C
import settings
from lib import kinematics, subjects, video
from lib.models import load_model
from lib.utils import Ema, draw_skeleton, open_camera, put_label, write_pose_row, write_rows
from interface.playback import SignalPlot
from interface.replay_tab import ReplayTab
from interface.settings_window import SettingsWindow
from interface.signal_picker import SignalPicker
from interface.subjects_tab import CapturePrompt, SubjectsTab


class PoseApp:
    """The whole application: window, widgets, camera, models and recorder."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(C.UI_TITLE)

        # --- pose models: loaded once, on first selection  --------
        self.model_key = next(iter(C.POSE_MODELS))   # the selected model
        self.models = {self.model_key: load_model(self.model_key)}
        self.unit = self.model.unit

        # --- runtime state ------------------------------------------------
        self.cap = None             # cv2.VideoCapture of the camera
        self.dialog_open = False    # the Capture prompt is showing
        self.settings_open = False  # the Settings window is open
        self.closing = False        # the window is being closed
        self.tick_job = None        # id of the scheduled _tick, to cancel it
        self.t_app_start = time.perf_counter()  # base for MediaPipe timestamps
        self.t_prev = None          # time of the previous frame, for fps
        self.tick_count = 0         # frames shown, paces the plot redraws

        # Recording state (None / 0 when not recording).
        self.csv_file = None
        self.csv_writer = None
        self.csv_path = None
        self.raw_file = None        # the model's full output
        self.raw_writer = None
        self.video_writer = None    # cv2.VideoWriter for the raw frames
        self.video_path = None
        self.rec_t_start = None     # perf_counter time the take started
        self.rec_frames = 0         # frames written in the current take
        self.rec_subject = None     # Subject chosen in the Capture prompt
        self.rec_kind = next(iter(C.TAKE_KINDS))    # kind of take chosen there

        # perf_counter time at which a pending countdown ends; None when no
        # countdown is running. Checked on every tick, so no extra timers.
        self.countdown_end = None

        # True after a take ends: the plots keep showing that take and stop
        # taking new samples until Capture is pressed again.
        self.plot_frozen = False

        # Why the ticked signals could not be saved, shown in the status line.
        self.save_note = ""

        # Smoothed readouts.
        self.loop_fps, self.infer_ms, self.ik_ms = Ema(), Ema(), Ema()

        # Corrected pose, see _find_body_model.
        self.body_model = None      # kinematic_model block to use, or None
        self.body_hfov = None       # field of view to use with it
        self.body_reason = ""       # why there is no model to use
        self.solver = None          # kinematics.PoseSolver, made when first needed
        self.solver_key = None      # what it was made for

        # Tk needs a reference to the current image kept alive somewhere,
        # otherwise Python garbage-collects it and the label goes blank.
        self._photo = None

        self._build_widgets()
        # Closing the window with the title-bar X goes through _on_close so the
        # camera is released and the CSV is flushed.
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.start_camera()

    # ------------------------------------------------------------------
    # Widget layout
    # ------------------------------------------------------------------
    def _build_widgets(self):
        pad = C.UI_PADDING

        # The settings are of the whole program, so above the tabs.
        bar = tk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.btn_settings = tk.Button(bar, text="Settings", width=14,
                                      command=self.open_settings)
        self.btn_settings.pack(side=tk.LEFT, padx=pad)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.live = tk.Frame(self.notebook)
        self.notebook.add(self.live, text="Live")

        # Top row: buttons and checkboxes.
        controls = tk.Frame(self.live)
        controls.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)

        self.btn_capture = tk.Button(controls, text="Capture", width=14,
                                     command=self.toggle_capture)
        self.btn_capture.pack(side=tk.LEFT, padx=pad)

        # One variable shared by the radio buttons, so one is always selected.
        self.model_var = tk.StringVar(value=self.model_key)
        self.model_buttons = []
        for key, name in C.POSE_MODELS.items():
            btn = tk.Radiobutton(controls, text=name, value=key, variable=self.model_var,
                                 command=self.select_model)
            btn.pack(side=tk.LEFT)
            self.model_buttons.append(btn)

        # BooleanVar holds a checkbox's state; we read it on every frame.
        self.show_skeleton = tk.BooleanVar(value=True)
        tk.Checkbutton(controls, text="Show skeleton", variable=self.show_skeleton) \
            .pack(side=tk.LEFT, padx=pad)
        self.show_corrected = tk.BooleanVar(value=False)
        self.chk_corrected = tk.Checkbutton(controls, text="Show corrected",
                                            variable=self.show_corrected)
        self.chk_corrected.pack(side=tk.LEFT, padx=pad)
        self.grey = self.chk_corrected.cget("disabledforeground")
        self.active_label = tk.Label(controls, text="")
        self.active_label.pack(side=tk.LEFT, padx=pad)

        # Middle row: live video on the left, signal picker on the right.
        middle = tk.Frame(self.live)
        middle.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)

        # A Label can display an image; we replace its image on every frame.
        # Placeholder text shows while the camera is off.
        self.video = tk.Label(middle, text="Camera off", bg="black", fg="white",
                              width=80, height=24)
        self.video.pack(side=tk.LEFT, anchor="n")

        self.picker = SignalPicker(middle, settings.plot_signals(), self._signals_changed)
        self.picker.frame.pack(side=tk.LEFT, anchor="n", fill=tk.BOTH, expand=True,
                               padx=(3 * pad, pad))

        # Plots strip, full width.
        self.plot = SignalPlot(self.live)
        self.plot.set_selection(self.picker.selection)
        self.plot.widget.pack(side=tk.TOP, fill=tk.X, padx=pad)

        # Bottom: two status lines, performance and recording.
        self.status_perf = tk.Label(self.live, text="", anchor="w", font=("monospace", 10))
        self.status_perf.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.status_rec = tk.Label(self.live, text="Not recording", anchor="w",
                                   font=("monospace", 10))
        self.status_rec.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(0, pad))

        self.replay = ReplayTab(self.notebook, self._replay_context, self._signals_changed,
                                self.picker.selection)
        self.notebook.add(self.replay.frame, text="Replay")

        self.subjects_tab = None     # not there yet when it first reports
        self.subjects_tab = SubjectsTab(self.notebook, self._active_changed, self._play_take,
                                        self.import_take)
        self.notebook.add(self.subjects_tab.frame, text="Individuals")
        self.current_tab = self.notebook.select()
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._sync_buttons()

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------
    def _sync_buttons(self):
        """Set the buttons from the current state, in one place."""
        capture, settings = tk.NORMAL, tk.NORMAL
        text, colour = "Capture", "black"
        if self.csv_writer is not None:          # recording: no early stop
            capture, settings = tk.DISABLED, tk.DISABLED
            text = "Recording"
        elif self.countdown_end is not None:     # Capture cancels the countdown
            settings = tk.DISABLED
            text, colour = "Cancel", "orange"
        if self.dialog_open or self.settings_open:
            capture, settings = tk.DISABLED, tk.DISABLED
        self.btn_capture.config(text=text, fg=colour, state=capture)
        self.btn_settings.config(state=settings)
        # Leaving the Live tab would release the camera.
        locked = (self.csv_writer is not None or self.countdown_end is not None
                  or self.dialog_open or self.settings_open)
        for tab in self.notebook.tabs():     # the one that shows stays usable
            off = locked and tab != self.notebook.select()
            self.notebook.tab(tab, state=tk.DISABLED if off else tk.NORMAL)
        # A take holds one model.
        for btn in self.model_buttons:
            btn.config(state=tk.DISABLED if locked else tk.NORMAL)
        self._find_body_model()
        # Red without a usable model, grey when only the pose model is in the way.
        self.chk_corrected.config(
            state=tk.NORMAL if self._can_correct else tk.DISABLED,
            disabledforeground=self.grey if self.body_model is not None else "red")
        # A frozen plot can also show the corrected poses it holds.
        self.picker.set_available(self._can_correct
                                  or (self.plot_frozen and self.plot.has_corrected))

    def _signals_changed(self, selection):
        """Plot the signals ticked in one of the pickers, on both tabs, and remember them."""
        self.picker.set_selection(selection)
        self.plot.set_selection(selection)
        self.plot.redraw()
        self.replay.set_selection(selection)
        try:
            settings.save_plot_signals(selection)
            self.save_note = ""
        except (OSError, ValueError) as err:
            self.save_note = f"   Could not save the ticked signals: {err}"
            self.status_rec.config(text=self.save_note.strip())
            self.replay.say(self.save_note.strip())

    @property
    def _can_correct(self) -> bool:
        return self.body_model is not None and self.model_key == C.CALIB_MODEL

    def _find_body_model(self):
        """The body model for the camera. Read once here, not per frame."""
        self.body_model, self.body_hfov, self.body_reason = self._body_model(None)

    def _body_model(self, path: Path | None):
        """
        (kinematic_model block or None, field of view, reason why none) of a video: that
        of the individual whose folder it is in, else the active individual's, as for the
        camera (None).
        """
        person, hfov = self.subjects_tab.active, C.CAMERA_HFOV_DEG
        if path is not None:
            folder = subjects.person_folder(path)
            if folder is not None:
                person = subjects.load(folder)
            try:
                info = subjects.info(path.parent, path.stem)
            except (OSError, ValueError) as err:
                return None, hfov, str(err)
            hfov = info.get("camera_hfov_deg") or hfov
        model, reason = subjects.usable_model(person, kinematics.LENGTHS)
        return model, hfov, reason

    def _replay_context(self, path: Path):
        """What the Replay tab needs to open a video: _body_model and the model to run."""
        return (*self._body_model(path), self.model_key)

    def _correct(self, res, w, h, t):
        """(corrected pose or None, text for the status line) of a frame."""
        if not self._can_correct:
            reason = self.body_reason or f"needs {C.POSE_MODELS[C.CALIB_MODEL]}"
            return None, f"   corrected: {reason}"
        key = (self.body_model, self.body_hfov, w, h)
        try:
            if self.solver is None or self.solver_key != key:
                self.solver = kinematics.PoseSolver(self.body_model, w, h, self.body_hfov)
                if self.solver_key not in (None, key) and not self.plot_frozen:
                    # No curve may join the poses of two body models.
                    self.plot.clear(self.plot.t_origin, self.unit)
                self.solver_key = key
                self.ik_ms.value = None
            corrected = self.solver.solve(res, t)
        except Exception as err:     # must not stop the loop or a take: no corrected pose
            self.solver = None
            return None, f"   corrected: failed ({err})"
        if corrected is None:
            return None, ""
        return corrected, f"   IK {self.ik_ms.update(corrected.infer_ms):4.1f} ms"

    @property
    def model(self):
        return self.models[self.model_key]

    def select_model(self):
        """Make the model of the pressed radio button the one that runs."""
        key = self.model_var.get()
        if key == self.model_key:
            return
        try:
            if key not in self.models:
                self.models[key] = load_model(key)
        except Exception as err:     # missing or broken model file: keep the old model
            self.model_var.set(self.model_key)
            self.status_rec.config(text=f"Could not load {C.POSE_MODELS[key]}: {err}")
            return
        self.model_key = key
        self.unit = self.model.unit
        self.infer_ms.value = None
        self.solver = None           # no pose across a model switch
        self._sync_buttons()
        if self.cap is not None and not self.plot_frozen:    # a frozen plot keeps its take
            self.plot.clear(time.perf_counter(), self.unit)

    def _active_changed(self):
        active = self.subjects_tab.active if self.subjects_tab is not None else None
        self.active_label.config(text=active.label if active else "No individual selected")
        if self.subjects_tab is not None:
            self._sync_buttons()

    def _play_take(self, path: Path):
        """Open a take on the Replay tab."""
        self.notebook.select(self.replay.frame)
        self.root.update_idletasks()
        self.replay.open(path)

    def import_take(self, person, path: Path, name: str, hfov_deg: float):
        """
        Generator of (fraction done, text) that makes a take of a video file, whole: a
        copy of the video (converted if it is not an .mp4), both CSVs and the info
        file. Returns a text. If it fails or is closed, nothing is left behind. A video
        that is already the take's own stays where it is.
        """
        folder = person.folder
        final = folder / f"{name}{C.VIDEO_EXT}"
        in_place = final.resolve() == path.resolve()
        # In the order they appear: the pose CSV last, as it makes the take complete.
        targets = [folder / f"{name}{C.RAW_CSV_SUFFIX}", subjects.info_path(folder, name),
                   *([] if in_place else [final]), folder / f"{name}.csv"]
        for target in targets:
            if target.exists():
                raise FileExistsError(f"{target.name} already exists")
        parts = {t: t.with_name(f"{t.name}{C.PART_SUFFIX}") for t in targets}
        made = []      # final files put in place by this import
        key = C.CALIB_MODEL if subjects.take_kind(name) == "calib" else self.model_key
        model = None
        try:
            source, start = path, 0.0     # start: share of the work already done
            if not in_place:
                source = parts[final]
                if path.suffix.lower() == C.VIDEO_EXT:
                    yield 0.0, f"Copying {path.name}"
                    shutil.copyfile(path, source)
                else:
                    start = 0.5
                    for done in video.convert(path, source, C.IMPORT_FORMAT):
                        yield start * done, f"Converting {path.name}"
            yield start, f"Loading {C.POSE_MODELS[key]}"
            model = load_model(key)      # its own, so that no tracking is carried over
            n = found = 0
            with open(parts[folder / f"{name}.csv"], "w", newline="") as pose_file, \
                    open(parts[targets[0]], "w", newline="") as raw_file:
                pose, raw = csv.writer(pose_file), csv.writer(raw_file)
                pose.writerow(C.POSE_CSV_HEADER)
                raw.writerow(C.RAW_CSV_HEADER)
                for t, frame, done in video.frames(source):
                    h, w = frame.shape[:2]
                    res = model.process(frame, int(t * 1000))
                    write_pose_row(pose, n, t, key, res, w, h)
                    if res.found:
                        write_rows(raw, n, t, key, res.raw, model.joint_names, w, h)
                        found += 1
                    n += 1
                    yield start + (1 - start) * done, f"{C.POSE_MODELS[key]}   {n} frames"
            parts[targets[1]].write_text(subjects.info_text(hfov_deg, path), encoding="utf-8")
            for target in targets:
                if target.exists():
                    raise FileExistsError(f"{target.name} already exists")
                parts[target].rename(target)
                made.append(target)
            made = []      # complete: keep them
            return f"{name}: person in {found} of {n} frames"
        finally:
            if model is not None:
                model.close()
            for file in (*parts.values(), *made):
                file.unlink(missing_ok=True)

    def _on_tab_changed(self, _event=None):
        """Hand the camera over between the tabs, and stop what the old one was doing."""
        old, new = self.current_tab, self.notebook.select()
        if new == old:
            return
        if old == str(self.subjects_tab.frame):
            if not self.subjects_tab.confirm_discard():
                self.notebook.select(old)
                return
            self.subjects_tab.cancel()
        self.current_tab = new
        if old == str(self.live):
            self.close_source()
            self.status_rec.config(text="Not recording")
        elif old == str(self.replay.frame):
            self.replay.pause()
        if new == str(self.live):
            self.start_camera()
        elif new == str(self.subjects_tab.frame):
            self.subjects_tab.reload()

    def start_camera(self) -> bool:
        """Open the webcam and start the frame loop. False if it cannot open."""
        try:
            # open_camera raises SystemExit when the device cannot be opened;
            # in a GUI we report it on screen and keep the window alive.
            cap = open_camera(C.CAMERA_INDEX, C.CAPTURE_WIDTH, C.CAPTURE_HEIGHT)
        except SystemExit as err:
            self.status_perf.config(text=str(err))
            return False
        self._start_source(cap)
        self.plot_frozen = False
        self.plot.clear(time.perf_counter(), self.unit)
        self._sync_buttons()
        return True

    def _start_source(self, cap):
        """Run the frame loop on cap."""
        self.close_source()
        self.cap = cap
        self.t_prev = None
        self.solver = None           # no pose across a source switch
        self._sync_buttons()
        self._schedule_tick()

    def close_source(self):
        """Stop the frame loop and release the camera."""
        # A recording or countdown cannot outlive the camera, so end it first.
        if self.countdown_end is not None:
            self.cancel_countdown()
        if self.csv_writer is not None:
            self.stop_capture()
        if self.tick_job is not None:
            self.root.after_cancel(self.tick_job)
            self.tick_job = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._sync_buttons()

    def toggle_capture(self):
        """Counting: cancel. Otherwise ask whom and what to record, go live if needed, count."""
        if self.countdown_end is not None:
            self.cancel_countdown()
            return

        self.subjects_tab.reload()
        active = self.subjects_tab.active
        # The frame loop keeps running behind the prompt, so lock the buttons.
        self.dialog_open = True
        self._sync_buttons()
        try:
            prompt = CapturePrompt(self.root, self.subjects_tab.people,
                                   active.id if active else None)
        finally:
            self.dialog_open = False
            if not self.closing:
                self._sync_buttons()
        person = prompt.result
        if self.closing or person is None:
            return
        self.subjects_tab.reload()       # it may have been added in the prompt
        self.subjects_tab.select(person.id)
        self.rec_subject = person
        self.rec_kind = prompt.kind
        if self.rec_kind == "calib":
            self.model_var.set(C.CALIB_MODEL)
            self.select_model()
            if self.model_key != C.CALIB_MODEL:    # could not be loaded; the status says why
                return
        if self.cap is not None or self.start_camera():
            self.start_countdown()

    def open_settings(self):
        """Open the Settings window; the other buttons are locked meanwhile."""
        self.settings_open = True
        self._sync_buttons()
        SettingsWindow(self.root, self._settings_saved, self._settings_closed)

    def _settings_saved(self, waiting: int):
        if self.subjects_tab.mode == "view":     # reloading would end the editing
            self.subjects_tab.reload()           # the recordings folder may have changed
        text = "Settings saved"
        if waiting:
            text += f"; {waiting} change{'s' if waiting > 1 else ''} at next launch"
        self.status_rec.config(text=text)

    def _settings_closed(self):
        self.settings_open = False
        self._sync_buttons()

    def start_countdown(self):
        self.countdown_end = time.perf_counter() + C.COUNTDOWN_S
        self._sync_buttons()
        # Back to the live rolling plot while counting down.
        if self.plot_frozen:
            self.plot_frozen = False
            self.plot.clear(time.perf_counter(), self.unit)
            self._sync_buttons()

    def cancel_countdown(self):
        self.countdown_end = None
        self._sync_buttons()
        self.status_rec.config(text="Countdown cancelled")

    def start_capture(self, w, h, t_now):
        """
        Open the CSV and the video for a new take in the folder of rec_subject;
        w, h is the frame size. If a CSV cannot be opened there is no take.
        """
        self.countdown_end = None
        folder = self.rec_subject.folder
        stem = f"{self.rec_kind}_{datetime.now():%Y%m%d_%H%M%S}"
        self.csv_path = folder / f"{stem}.csv"
        csv_file = None
        try:
            csv_file = open(self.csv_path, "w", newline="")
            self.raw_file = open(folder / f"{stem}{C.RAW_CSV_SUFFIX}", "w", newline="")
        except OSError as err:
            if csv_file is not None:      # only the raw one failed
                csv_file.close()
                self.csv_path.unlink(missing_ok=True)
            self._sync_buttons()
            self.status_rec.config(text=f"Could not start the take: {err}")
            return
        self.csv_file = csv_file
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(C.POSE_CSV_HEADER)
        self.raw_writer = csv.writer(self.raw_file)
        self.raw_writer.writerow(C.RAW_CSV_HEADER)
        self.video_path = folder / f"{stem}{C.VIDEO_EXT}"
        self.video_writer = cv2.VideoWriter(
            str(self.video_path), cv2.VideoWriter_fourcc(*C.VIDEO_FOURCC),
            C.VIDEO_FPS, (w, h))
        if not self.video_writer.isOpened():
            # Keep the CSV take going; just say the video could not be made.
            self.video_writer = None
            self.video_path = None
        self.rec_t_start = t_now
        self.rec_frames = 0
        # Plots restart at t = 0 so their time axis matches the CSV's t_s.
        self.plot.clear(t_now, self.unit)
        self._sync_buttons()

    def stop_capture(self):
        if self.csv_file is not None:
            self.csv_file.close()
        if self.raw_file is not None:
            self.raw_file.close()
        if self.video_writer is not None:
            self.video_writer.release()   # finalises the .mp4 index
        video_note = (f" + {self.video_path.name}" if self.video_path is not None
                      else " (video could not be opened)")
        self.status_rec.config(
            text=f"Saved {self.rec_frames} frames to {self.csv_path.name}{video_note}")
        self.csv_file = self.csv_writer = None
        self.raw_file = self.raw_writer = None
        self.video_writer = self.video_path = None
        self.rec_t_start = None
        self._sync_buttons()
        # Freeze the plots on the finished take.
        self.plot.redraw()
        self.plot_frozen = True
        self._sync_buttons()

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------
    def _schedule_tick(self):
        self.tick_job = self.root.after(C.UI_TICK_MS, self._tick)

    def _tick(self):
        """One frame: read, infer, record, draw, update status, reschedule."""
        self.tick_job = None
        ok, frame = self.cap.read()     # BGR, shape (H, W, 3)
        if not ok:
            self.close_source()
            self.status_perf.config(text="Camera read failed; camera stopped.")
            return

        t_now = time.perf_counter()
        # MediaPipe's timestamps are the same clock on the app's time base.
        t_mp = t_now - self.t_app_start
        h, w = frame.shape[:2]

        # --- inference on the unmirrored frame (a flip swaps left/right) ----
        res = self.model.process(frame, int(t_mp * 1000))

        # --- countdown -----------------------------------------------------
        # The take starts on the first frame read after the deadline, so that
        # frame is frame 0 of both the CSV and the video.
        if self.countdown_end is not None and t_now >= self.countdown_end:
            self.start_capture(w, h, t_now)

        # --- auto-stop -----------------------------------------------------
        # Checked before writing, so a take holds frames with 0 <= t_s < 10.
        if (self.csv_writer is not None
                and t_now - self.rec_t_start >= C.CAPTURE_DURATION_S):
            self.stop_capture()

        # --- recording -----------------------------------------------------
        if self.csv_writer is not None:
            t_rec = t_now - self.rec_t_start   # seconds since this take started
            if self.video_writer is not None:
                self.video_writer.write(frame)   # raw BGR, unmirrored, no overlays
            write_pose_row(self.csv_writer, self.rec_frames, t_rec, self.model_key,
                           res, w, h)
            if res.found:
                write_rows(self.raw_writer, self.rec_frames, t_rec, self.model_key,
                           res.raw, self.model.joint_names, w, h)
            self.rec_frames += 1

        # --- corrected pose, for overlay and plots only ----------------------
        corrected, ik_text = self._correct(res, w, h, t_now)

        # --- timing --------------------------------------------------------
        if self.t_prev is not None and t_now > self.t_prev:
            self.loop_fps.update(1.0 / (t_now - self.t_prev))
        self.t_prev = t_now
        self.infer_ms.update(res.infer_ms)

        # --- plots ---------------------------------------------------------
        if not self.plot_frozen:
            # Rolling window except during a take, which is kept whole.
            self.plot.add(t_now, res, corrected, rolling=self.csv_writer is None)
            self.tick_count += 1
            if self.tick_count % C.PLOT_REDRAW_EVERY == 0:
                self.plot.redraw()

        # --- compose and show the video ------------------------------------
        shown = self._compose(frame, res, corrected)
        if self.countdown_end is not None:
            remaining = self.countdown_end - t_now
            self._draw_countdown(shown, math.ceil(remaining), C.COLOUR_TEXT)
            self.status_rec.config(text=f"Starting in {remaining:3.1f} s ...")
        elif self.csv_writer is not None:
            remaining = self.rec_t_start + C.CAPTURE_DURATION_S - t_now
            if remaining <= C.CAPTURE_HIGHLIGHT_S:
                self._draw_countdown(shown, math.ceil(remaining), C.COLOUR_HIGHLIGHT)
        self._show(shown)

        # --- status lines --------------------------------------------------
        perf = (f"loop {self.loop_fps.value or 0:5.1f} fps   "
                f"{C.POSE_MODELS[self.model_key]} {self.infer_ms.value:5.1f} ms"
                f"{'' if res.found else ' (no pose)'}{ik_text}")
        self.status_perf.config(text=perf)
        if self.csv_writer is not None:
            elapsed = t_now - self.rec_t_start
            self.status_rec.config(
                text=(f"REC {C.TAKE_KINDS[self.rec_kind]} {elapsed:5.1f} / {C.CAPTURE_DURATION_S:.0f} s   "
                      f"{self.rec_frames} frames   -> {self.csv_path.name}{self.save_note}"))

        self._schedule_tick()

    def _compose(self, frame, res, corrected):
        """The image to display. Drawn on a copy: the original is recorded."""
        img = frame.copy()
        if self.show_skeleton.get():
            draw_skeleton(img, res, C.POINT_NAMES, C.POINT_EDGES)
        if corrected is not None and self.show_corrected.get():
            draw_skeleton(img, corrected, C.POINT_NAMES, C.POINT_EDGES, C.COLOUR_CORRECTED,
                          C.CORRECTED_SCALE)
        # Mirror after drawing (skeleton stays on the body), before the text
        # (text stays readable).
        if C.UI_MIRROR:
            img = cv2.flip(img, 1)
        if self.show_skeleton.get():
            put_label(img, [C.POSE_MODELS[self.model_key]])
        return img

    @staticmethod
    def _draw_countdown(img, n, colour):
        """Draw the digit n, large and centred, onto img in place."""
        text = str(n)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, C.COUNTDOWN_FONT_SCALE, C.COUNTDOWN_THICKNESS)
        h, w = img.shape[:2]
        org = ((w - tw) // 2, (h + th) // 2)
        # Black outline first, coloured digit on top, so it reads on any background.
        cv2.putText(img, text, org, font, C.COUNTDOWN_FONT_SCALE, C.COLOUR_TEXT_BG,
                    C.COUNTDOWN_THICKNESS * 2, cv2.LINE_AA)
        cv2.putText(img, text, org, font, C.COUNTDOWN_FONT_SCALE, colour,
                    C.COUNTDOWN_THICKNESS, cv2.LINE_AA)

    def _show(self, img_bgr):
        """Put a BGR numpy image into the video Label."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)   # Tk/PIL expect RGB
        self._photo = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        # Clearing the text and setting width/height to 0 lets the Label size
        # itself to the image (the placeholder used character units).
        self.video.config(image=self._photo, text="", width=0, height=0)

    # ------------------------------------------------------------------
    # Shut-down
    # ------------------------------------------------------------------
    def _on_close(self):
        """Window closed: finish any take, free the source and the models."""
        if not self.subjects_tab.confirm_discard():
            return
        self.closing = True
        self.close_source()         # also stops and saves a running capture
        self.replay.close()
        for model in self.models.values():
            model.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    PoseApp(root)
    root.mainloop()   # hands control to Tk until the window is closed
