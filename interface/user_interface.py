"""
interface/user_interface.py

A small Tkinter window for the pose sandbox: a bar with the Settings button and the pose
model, and below it eight tabs. Live:

    +-----------------------------------------------------------+
    |  [Settings]  [MediaPipe v]                                |  bar
    +---------------------------------------------------+-------------------+
    |                                                   | [Capture]         |  controls
    |                                                   | View              |
    |  live video, as large as the window lets it be    |  [x] Show skeleton|
    |                                                   |  [ ] Show correct.|
    |                                                   |  [Plots]          |
    |                                                   | Individual [P001v]|
    |                                                   | Predict   ...     |
    |                                                   | Reps      ...     |
    |                                                   | Overlay   ...     |
    +---------------------------------------------------+-------------------+
    |  fps, delay, inference time, recording time, file name                |  status
    +-----------------------------------------------------------------------+

Replay: plays a video file back and forth, see interface/tabs/replay_tab.py.
Population: plays a take as Replay does, and beside it a generated subject that makes the
same movement with other body lengths, see interface/tabs/population_tab.py.
Dataset: writes datasets of such generated subjects, the takes of each split (train,
validation, test) chosen in a tree of videos, see interface/tabs/dataset_tab.py.
Train: trains movement models on those datasets and shows their metrics, see
interface/tabs/train_tab.py.
Cut: breaks a long video down into takes, see interface/tabs/cut_tab.py.
Annotate: marks labelled segments (where each movement is) in a video, stored beside it, see
interface/tabs/annotate_tab.py.
Individuals: the people who are recorded, their data and their takes, see
interface/tabs/subjects_tab.py. Play there opens a take on the Replay tab, as its tree of videos does.
Import there makes a take of a video file (lib/recordings/importing.py), with constants.CALIB_MODEL
for a calibration and the selected model for a pose take. Export there writes copies
of takes' videos to constants.EXPORTS_DIR.
Leaving the Live tab releases the camera, returning opens it again; leaving the Replay,
Population, Cut or Annotate tab pauses it. The other tabs are locked during the Capture prompt, the countdown and the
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
                         same name. A pose take runs until Capture, then
                         reading Stop, is pressed again. A calibration take
                         runs for constants.CAPTURE_DURATION_S seconds and
                         cannot be stopped; its last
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
                         the drop-down selects the one model that gives the
                         joint locations for the skeleton, plots and CSV, on
                         all tabs. A model is loaded the first time it is
                         selected. Greyed out during the prompt, countdown
                         and take, and while the Settings window is open.
    Plots                opens the window with the plots, or brings it to the front.
    Show skeleton        show or hide the skeleton. The model keeps running
                         and recording either way.
    Show corrected       show or hide the skeleton corrected by the individual's
                         fitted body model (lib.modeling.kinematics.PoseSolver, with
                         inertia between frames), in
                         constants.COLOUR_CORRECTED, with thinner lines on top.
                         The pose is corrected whenever it can be, for the plots;
                         files keep the raw pose. The active individual's model
                         is used. Red and disabled without an accepted model,
                         grey with the 2D models; the status line says why.
    Kinematic / Physical which model corrects the pose (PoseSolver or
                         dynamics.PhysicalSolver): the Settings field "Physical
                         model", saved as it is. Locked during the countdown and
                         take, and while the Settings window is open.
    Individual          whose body model corrects the pose: the individual
                         selected on the Individuals tab, which this box
                         selects too; "(none)" for nobody. Greyed out with the
                         pose model's box.
    Predict              a trained movement model (Train tab) labels the
                         corrected poses while On is ticked, on every Nth frame
                         (Every), in a process of its own (interface/processes/
                         pipeline.py); the card is a PredictCard
                         (interface/components/predict_card.py), its values kept
                         in settings.json. On is greyed out without a corrected
                         pose, torch or a trained model. During a take the
                         labels of its frames are written beside it
                         (<stem> + constants.PREDICTED_SUFFIX), also when its
                         labels are not shown.
    Reps                 the repetitions counted, by the method chosen
                         (lib/learning/reps.py): Phases and Angle peaks while
                         Predict is On, per top-level movement of the model's
                         labels that has an Eccentric and a Concentric;
                         Autocorrelation and Signal peaks on every frame with a
                         corrected pose, without labels, in one row, with boxes
                         for when a set starts and ends and a readout of the
                         state, r and period. A RepsCard
                         (interface/components/reps_card.py), its method and
                         boxes kept in settings.json with the Predict card; the
                         boxes are shared with Replay's table of every method
                         (either sets both).
                         Reset, another method, other boxes or another model
                         count from 0; never saved.
    Overlay              what is written on the video: the predicted label per
                         level, the body angle, and the text height; the same
                         ticks as Replay's Overlay card
                         (interface/components/overlay_card.py).
    (video)              fills the room the window leaves it, scaled with the
                         aspect kept; text is written at the size it is shown.

Signals and plots
    A signal (lib/ui/signals.py) is a point's x, y, z or speed, the angle at a joint, or
    a joint angle of the body model. Each can be plotted as original (thick, lighter
    shade) and as corrected (thin, full colour, on top); the body model's joint angles
    only as corrected.
    With MediaPipe positions are world coordinates (metres, hips at the origin, y
    downwards). MoveNet and YOLO are 2D: x and y are image pixels, z is empty, and
    angle and speed (px/s) are those of the projection on the image. Corrected
    positions are in the body model's own metres, whose scale differs a little from
    MediaPipe's. Angles are unsigned, 180 deg = straight. Speed is the frame-to-frame
    speed, EMA-smoothed. Points below constants.SIGNAL_SCORE_THRESHOLD are a gap in
    the original's curve; the corrected one goes on.
    The plots are in a window of their own (interface/components/playback.py), where the user arranges
    them, over time or against a signal; the layouts are kept in plots.json. It
    shows what belongs to the tab: the live curves, or the take open on Replay; nothing on
    the other tabs. Live collects poses for it only while it is open.
    The signals of the trails and of the table of numbers, both on Replay, are ticked in
    another window (interface/components/signals_window.py) and kept in settings.json.
    The plots scroll live over the last constants.PLOT_WINDOW_S seconds. When a
    take starts they restart at t = 0 (the CSV's t_s); when it ends they freeze
    on the take until Capture is used again.

All the pose work lives in the lib/ folder, all fixed values in constants.py, the
Settings window in interface/components/settings_window.py, the Replay, Population, Dataset, Train,
Cut, Annotate and Individuals tabs in interface/tabs/replay_tab.py, interface/tabs/population_tab.py,
interface/tabs/dataset_tab.py, interface/tabs/train_tab.py, interface/tabs/cut_tab.py, interface/tabs/annotate_tab.py and
interface/tabs/subjects_tab.py; this file only builds the main
window and calls them.

How the work is shared out
    Tkinter must be driven from one thread, its "main loop", so that thread only shows
    things. The camera, the pose model, the body model's inverse kinematics and the
    recorder have a thread each (interface/processes/pipeline.py). _tick(), scheduled with root.after(),
    asks for their results, plots the new poses and shows the newest frame. Frames that
    the model cannot keep up with are dropped, except during a take, where all are kept;
    the picture may then lag. The plots are drawn in another process (PlotWindow), and so
    are long jobs of the other tabs done (lib/common/worker.py).
    The status line shows the camera's and the shown frame rate, the delay from reading
    a frame to showing it, and how many frames were dropped.
"""

import math                     # ceil for the countdown digit
import time                     # timestamps and fps measurement
import tkinter as tk            # the standard-library GUI toolkit
from pathlib import Path
from tkinter import messagebox, ttk     # error boxes; the tabs and the drop-down

import cv2                      # flipping, the countdown digit

import constants as C
import settings
from lib.modeling import kinematics
from lib.modeling.models import load_model
from lib.recordings import subjects
from lib.ui import layouts
from interface.processes.pipeline import Config, Pipeline, Prediction, Take
from lib.common.camera import open_camera
from lib.common.drawing import draw_floor, draw_poses, put_label
from lib.common.smoothing import Ema
from lib.common.worker import Worker
from lib.learning import train
from interface.tabs.annotate_tab import AnnotateTab
from interface.tabs.cut_tab import CutTab
from interface.tabs.dataset_tab import DatasetTab
from interface.components.overlay_card import OverlayCard, predicted_lines
from interface.components.playback import PlotWindow
from interface.components.predict_card import PredictCard
from interface.components.reps_card import RepsCard
from interface.tabs.population_tab import PopulationTab
from interface.tabs.replay_tab import ReplayTab
from interface.components.settings_window import SettingsWindow
from interface.tabs.subjects_tab import CapturePrompt, SubjectsTab
from interface.tabs.train_tab import TrainTab
from interface.components.widgets import ViewCard, fit_image, show_image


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
        self.pipeline = None        # threads of the open camera, None while it is off
        self.stuck = None           # Pipeline whose camera could not be released yet
        self.config = None          # what they run, see _configure
        self.dialog_open = False    # the Capture prompt is showing
        self.capture_prompt = None  # the CapturePrompt, once opened
        self.settings_open = False  # the Settings window is open
        self.closing = False        # the window is being closed
        self.tick_job = None        # id of the scheduled _tick, to cancel it
        self.t_app_start = time.perf_counter()  # base for MediaPipe timestamps
        self.t_prev = None          # time the previous frame was shown, for fps
        self.tick_count = 0         # poses plotted, paces the plot redraws

        # The take asked for, see interface/processes/pipeline.py; its state is None, "countdown",
        # "recording" or "saving" (no more frames, but not all are written).
        self.take = None
        self.take_state = None
        self.take_saved = None      # text about the saved files, once they are closed
        self.take_ended = False     # all its poses are plotted
        self.rec_subject = None     # Subject chosen in the Capture prompt
        self.rec_kind = next(iter(C.TAKE_KINDS))    # kind of take chosen there
        self.plot_take = None       # take the plots started anew for
        self.predict_note = ""      # what became of the take's labels file, until it is saved
        self.prediction = None      # Prediction of the Predict card, None: not On or wrong
        # perf_counter time the Fit floor countdown ends and the fit is asked, None: no countdown.
        self.floor_deadline = None

        # True after a take ends with the plots window open: it keeps showing that take
        # and takes no new samples until Capture is pressed again.
        self.plot_frozen = False

        self.current_tab = None     # id of the tab that shows

        # Why the ticked signals could not be saved, shown in the status line.
        self.save_note = ""

        self._load_layouts()

        # Smoothed readouts.
        self.shown_s, self.delay_ms = Ema(), Ema()
        self.infer_ms, self.ik_ms = Ema(), Ema()

        # Corrected pose, see _find_body_model.
        self.body_model = None      # kinematic_model block to use, or None
        self.body_hfov = None       # field of view to use with it
        self.body_reason = ""       # why there is no model to use
        self.corrected_with = None  # (body model, field of view) last corrected with

        # For long jobs of the other tabs; started now so that it is warm. Training has a
        # process of its own, so the other tabs can go on while a model trains.
        self.worker = Worker()
        self.worker.start()
        self.train_worker = Worker()

        # Tk needs a reference to the current image kept alive somewhere,
        # otherwise Python garbage-collects it and the label goes blank.
        self._photo = None

        self._build_widgets()
        self._prediction_changed(store=False)  # the Predict card as it was stored
        # Closing the window with the title-bar X goes through _on_close so the
        # camera is released and the CSV is flushed.
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.start_camera()
        note = "   ".join(filter(None, (self.layouts_note, self.save_note.strip())))
        if note:
            self.status_rec.config(text=note)

    # ------------------------------------------------------------------
    # Widget layout
    # ------------------------------------------------------------------
    def _build_widgets(self):
        pad = C.UI_PADDING

        # The settings and the model are of the whole program, so above the tabs.
        bar = tk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.btn_settings = tk.Button(bar, text="Settings", width=14,
                                      command=self.open_settings)
        self.btn_settings.pack(side=tk.LEFT, padx=pad)
        self.model_var = tk.StringVar(value=C.POSE_MODELS[self.model_key])  # its name
        self.model_box = ttk.Combobox(bar, textvariable=self.model_var, width=14,
                                      values=list(C.POSE_MODELS.values()), state="readonly")
        self.model_box.bind("<<ComboboxSelected>>", self._model_chosen)
        self.model_box.pack(side=tk.LEFT, padx=pad)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.live = tk.Frame(self.notebook)
        self.notebook.add(self.live, text="Live")

        # A column right of the video, whose 4:3 picture leaves room beside it: buttons
        # and cards, one below the other. Packed after the status lines.
        controls = tk.Frame(self.live)

        self.btn_capture = tk.Button(controls, text="Capture", width=14,
                                     command=self.toggle_capture)
        self.btn_capture.pack(side=tk.TOP, anchor="w", pady=(0, pad))
        # The floor under the person, for the forces: fitted while they stand still.
        self.btn_floor = tk.Button(controls, text="Fit floor", width=14, command=self.fit_floor)
        self.btn_floor.pack(side=tk.TOP, anchor="w", pady=(0, pad))

        self.plot = PlotWindow(self.root, self._feed_plots, self._plots_closed, self.layouts,
                               lambda value: self._layouts_changed(self.plot, value),
                               self._save_video)
        self.plot.notice = self.layouts_note
        # The generated subject's of the Population tab; the same layouts.
        self.plot_generated = PlotWindow(
            self.root, lambda: self.population.show_generated_plots(), lambda: None,
            self.layouts, lambda value: self._layouts_changed(self.plot_generated, value),
            lambda: self.population.save_generated_video())
        self.view = ViewCard(controls, self.plot.open, on_units=self._units_changed,
                             on_physical=self._physical_chosen)
        self.view.frame.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        self.grey = self.view.chk_corrected.cget("disabledforeground")
        person = tk.LabelFrame(controls, text="Individual", padx=pad, pady=pad)
        person.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        self.subject_box = ttk.Combobox(person, state="readonly", width=16)
        self.subject_box.bind("<<ComboboxSelected>>", self._subject_chosen)
        self.subject_box.pack(side=tk.TOP, anchor="w")
        self.predict_card = PredictCard(controls, live=True, start=settings.live_predict(),
                                        on_change=self._prediction_changed)
        self.predict_card.frame.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        self.reps_card = RepsCard(controls,
                                  settings.live_predict().get("reps_method", C.REPS_METHOD),
                                  self._reps_method_chosen, self._reps_reset,
                                  settings.live_predict().get("reps_periodic"),
                                  self._reps_periodic_entered)
        self.reps_card.frame.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        self.live_overlay = OverlayCard(controls, C.LIVE_OVERLAYS, settings.overlay(),
                                        self._save_overlay, self._save_correction,
                                        lambda text: self.status_rec.config(text=text),
                                        lambda: None)
        self.live_overlay.frame.pack(side=tk.TOP, fill=tk.X)

        # Bottom, packed before the video so that it keeps its room: two status lines,
        # performance and recording.
        self.status_rec = tk.Label(self.live, text="Not recording", anchor="w",
                                   font=("monospace", 10))
        self.status_rec.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(0, pad))
        self.status_perf = tk.Label(self.live, text="", anchor="w", font=("monospace", 10))
        self.status_perf.pack(side=tk.BOTTOM, fill=tk.X, padx=pad)
        controls.pack(side=tk.RIGHT, fill=tk.Y, padx=pad, pady=pad)

        # Middle: the live video, in all the room left. Its frame never takes the image's
        # size, so the window decides it; each frame is scaled to it (_show_frame).
        w, h = C.REPLAY_VIDEO_SIZE
        self.video_box = tk.Frame(self.live, bg="black", width=w, height=h)
        self.video_box.pack_propagate(False)
        self.video_box.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        # A Label can display an image; we replace its image on every frame.
        # Placeholder text shows while the camera is off.
        self.video = tk.Label(self.video_box, text="Camera off", bg="black", fg="white",
                              borderwidth=0, highlightthickness=0, padx=0, pady=0)
        self.video.pack(fill=tk.BOTH, expand=True)

        self.replay = ReplayTab(self.notebook, self._replay_context, self._signals_changed,
                                settings.plot_signals(), self.worker, self._save_correction,
                                self.plot, settings.overlay(), self._save_overlay,
                                self.reps_card.periodic_texts(), self._replay_reps_periodic)
        self.notebook.add(self.replay.frame, text="Replay")
        self.population = PopulationTab(self.notebook, self._replay_context,
                                        self._signals_changed, settings.plot_signals(),
                                        self.worker, self.plot, self.plot_generated)
        self.notebook.add(self.population.frame, text="Population")
        self.dataset = DatasetTab(self.notebook, self._body_model, self.worker)
        self.notebook.add(self.dataset.frame, text="Dataset")
        self.train = TrainTab(self.notebook, self.train_worker)
        self.notebook.add(self.train.frame, text="Train")

        self.subjects_tab = None     # not there yet when it first reports
        self.subjects_tab = SubjectsTab(self.notebook, self._active_changed, self._play_take,
                                        self.import_take, self.worker)
        self.notebook.add(self.subjects_tab.frame, text="Individuals")
        self.cut = CutTab(self.notebook, self.import_take, self._people_changed, self.worker)
        self.notebook.insert(self.subjects_tab.frame, self.cut.frame, text="Cut")
        self.annotate = AnnotateTab(self.notebook, self.worker)
        self.notebook.insert(self.subjects_tab.frame, self.annotate.frame, text="Annotate")
        self.current_tab = self.notebook.select()
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._active_changed()       # it first reported before the tab was there

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------
    def _sync_buttons(self):
        """Set the buttons from the current state, in one place."""
        capture, settings = tk.NORMAL, tk.NORMAL
        text, colour = "Capture", "black"
        if self.take_state == "recording" and self.take.limit_s is None:
            settings = tk.DISABLED          # Capture stops a take without a limit
            text, colour = "Stop", "orange"
        elif self.take_state in ("recording", "saving"):     # no early stop
            capture, settings = tk.DISABLED, tk.DISABLED
            text = self.take_state.capitalize()
        elif self.take_state == "countdown":     # Capture cancels the countdown
            settings = tk.DISABLED
            text, colour = "Cancel", "orange"
        if self.dialog_open or self.settings_open or self.floor_deadline is not None:
            capture, settings = tk.DISABLED, tk.DISABLED
        self.btn_capture.config(text=text, fg=colour, state=capture)
        counting = self.floor_deadline is not None      # Fit floor cancels its countdown
        self.btn_floor.config(text="Cancel" if counting else "Fit floor",
                              fg="orange" if counting else "black",
                              state=tk.NORMAL if self.pipeline is not None
                              and self.take_state is None else tk.DISABLED)
        self.btn_settings.config(state=settings)
        # Leaving the Live tab would release the camera.
        locked = self.take_state is not None or self.dialog_open or self.settings_open
        for tab in self.notebook.tabs():     # the one that shows stays usable
            off = locked and tab != self.notebook.select()
            self.notebook.tab(tab, state=tk.DISABLED if off else tk.NORMAL)
        self.replay.lock(self.settings_open)
        self.live_overlay.lock(self.settings_open)
        # A take holds one model, and one person.
        self.model_box.config(state=tk.DISABLED if locked else "readonly")
        for radio in self.view.physical_radios:      # one correction model per take
            radio.config(state=tk.DISABLED if locked else tk.NORMAL)
        self.subject_box.config(state=tk.DISABLED if locked else "readonly")
        self._find_body_model()
        # Red without a usable model, grey when only the pose model is in the way.
        self.view.chk_corrected.config(
            state=tk.NORMAL if self._can_correct else tk.DISABLED,
            disabledforeground=self.grey if self.body_model is not None else "red")
        usable = (not locked and self._can_correct and train.torch_found()
                  and self.predict_card.folder() is not None)
        self.predict_card.set_state(usable)
        self.reps_card.set_state(not locked and self._can_correct)    # some need no model
        self._push_prediction()

    def _load_layouts(self):
        """The layouts of the plots; at the first start there are none yet. A built-in layout
        added to the file at loading is saved at once."""
        first = not C.PLOTS_FILE.exists()
        self.layouts, problems = layouts.load(C.PLOTS_FILE)
        if first or self.layouts.new_built_in:
            problem = self._save_layouts(self.layouts)
            if problem:
                problems.append(problem)
            elif first:
                # The ticks were the plots' before; those of the Signals window start anew.
                self._keep_signals({})
        self.layouts_note = "   ".join(problems)

    def _layouts_changed(self, window, value) -> str:
        """A plots window changed the layouts: store them, and the other window takes them."""
        for other in (self.plot, self.plot_generated):
            if other is not window:
                other.use_layouts(value)
        return self._save_layouts(value)

    def _save_video(self):
        """Save video of the shared plots window: of the tab that shows a take."""
        if self.current_tab == str(self.population.frame):
            self.population.save_video()
        else:
            self.replay.save_video()

    @staticmethod
    def _save_layouts(value) -> str:
        """Store the layouts; a text if it cannot."""
        try:
            layouts.save(C.PLOTS_FILE, value)
        except (OSError, ValueError) as err:
            return f"Not saved: {err}"
        return ""

    def _signals_changed(self, selection):
        """Remember the ticked signals."""
        self._keep_signals(selection)
        if self.save_note:
            self.status_rec.config(text=self.save_note.strip())
            self.replay.say(self.save_note.strip())
            self.population.say(self.save_note.strip())

    def _save_overlay(self, ticks) -> str:
        """Store the ticks of an Overlay card, which both show; a text if that failed."""
        try:
            settings.save_overlay(ticks)
        except (OSError, ValueError) as err:
            return f"Could not save the overlay ticks: {err}"
        self._show_overlay()
        return ""

    def _show_overlay(self):
        """Both Overlay cards show the stored ticks and text height."""
        self.live_overlay.show(settings.overlay())
        self.replay.overlay.show(settings.overlay())
        self.replay.refresh()

    def _prediction_changed(self, store: bool = True):
        """The Predict card changed: store it, and give the threads what it asks for."""
        if store:
            try:
                self._store_live_predict()
            except (OSError, ValueError) as err:
                self.status_rec.config(text=f"Could not save the Predict card: {err}")
        card, self.prediction = self.predict_card, None
        if card.on.get() and card.folder() is not None:
            values = card.values(lambda text: self.status_rec.config(text=text))
            if values is not None:
                self.prediction = Prediction(card.folder(), values["threshold"],
                                             values["hold"], values["every"])
        self._sync_buttons()

    def _store_live_predict(self):
        """Keep the Predict card and the Reps card's method and boxes. OSError, ValueError."""
        settings.save_live_predict({**self.predict_card.state(),
                                    "reps_method": self.reps_card.method(),
                                    "reps_periodic": self.reps_card.periodic_texts()})

    def _set_reps(self, say):
        """The pipeline counts by the Reps card's method and boxes (if they are right; else
        say(why) and the boxes in use stay)."""
        if self.pipeline is not None:
            self.pipeline.set_reps(self.reps_card.method(), self.reps_card.periodic_values(say))

    def _keep_reps(self, say):
        """Store the Reps card, say(why) if it cannot."""
        try:
            self._store_live_predict()
        except (OSError, ValueError) as err:
            say(f"Could not save the Reps card: {err}")

    def _reps_method_chosen(self, method: str):
        """Another way to count the repetitions: kept, and counted from 0."""
        say = lambda text: self.status_rec.config(text=text)
        self._keep_reps(say)
        self._set_reps(say)

    def _reps_periodic_entered(self):
        """Other boxes of a set's start and end: kept, shown on Replay too (which counts its
        take again), and counted from 0."""
        say = lambda text: self.status_rec.config(text=text)
        if self.reps_card.periodic_values(say) is None:
            return
        self._keep_reps(say)
        self.replay.show_reps_periodic(self.reps_card.periodic_texts())
        self._set_reps(say)

    def _replay_reps_periodic(self, texts: dict):
        """Replay's Reps card has other right boxes: Live's card takes them, they are kept."""
        self.reps_card.set_periodic(texts)
        self._keep_reps(self.replay.say)
        self._set_reps(self.replay.say)

    def _reps_reset(self):
        if self.pipeline is not None:
            self.pipeline.reset_reps()

    def _push_prediction(self):
        """The threads label the movement only with a corrected pose."""
        if self.pipeline is not None:
            self.pipeline.set_prediction(self.prediction if self._can_correct else None)

    def _keep_signals(self, selection):
        try:
            settings.save_plot_signals(selection)
            self.save_note = ""
        except (OSError, ValueError) as err:
            self.save_note = f"   Could not save the ticked signals: {err}"

    @property
    def _on_live(self) -> bool:
        return self.current_tab == str(self.live)

    def _clear_plots(self, t_origin: float):
        """Start Live's curves anew; the plots window may be showing another tab's."""
        if self._on_live:
            self.plot.clear(t_origin, self.unit)

    def _feed_plots(self):
        """Show in the plots window what belongs to the tab: it has opened, or the tab changed."""
        self.plot_frozen = False
        if self._on_live:
            self.plot.clear(self.plot.t_origin, self.unit)
            self.plot.redraw()
        elif self.current_tab == str(self.replay.frame):
            self.replay.show_plots()
        elif self.current_tab == str(self.population.frame):
            self.population.show_plots()
        else:
            self.plot.show_text("The Live, Replay and Population tabs have plots")

    def _plots_closed(self):
        self.plot_frozen = False
        if not self.closing:
            self._sync_buttons()

    @property
    def _can_correct(self) -> bool:
        return self.body_model is not None and self.model_key == C.CALIB_MODEL

    def _find_body_model(self):
        """The body model for the camera. Read once here, not per frame."""
        self.body_model, self.body_hfov, self.body_reason = self._body_model(None)
        self._configure()

    def _configure(self):
        """Give the threads the selected model and the body model, if they changed."""
        old = self.config
        person = self.subjects_tab.active
        sex = (person.data.get("sex") if person is not None else None) or (
            self.body_model.get("sex") if self.body_model is not None else None)
        values = (self.model_key, self.model, self.body_model, self.body_hfov,
                  self.body_reason, kinematics.Correction.defaults())
        if old is not None and values == (old.model_key, old.model, old.body_model,
                                          old.hfov, old.reason, old.correction) and sex == old.sex:
            return
        self.config = Config(*values, generation=old.generation + 1 if old else 0, sex=sex)
        self._units_changed()
        self.infer_ms.value = self.ik_ms.value = None
        if self.pipeline is not None:
            self.pipeline.configure(self.config)
        if self.config.can_correct:
            key = (self.body_model, self.body_hfov)
            if self.corrected_with not in (None, key) and not self.plot_frozen:
                # No curve may join the poses of two body models.
                self._clear_plots(self.plot.t_origin)
            self.corrected_with = key

    def _units_changed(self):
        """Live's forces in N with the active person's mass, if ticked and known."""
        person = self.subjects_tab.active
        mass = person.data.get("mass_kg") if person is not None else None
        mass = mass if isinstance(mass, (int, float)) and mass > 0 else None
        self.view.chk_absolute.config(state=tk.NORMAL if mass else tk.DISABLED)
        self.plot.set_mass(mass if self.view.absolute.get() else None)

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

    @property
    def model(self):
        return self.models[self.model_key]

    def _model_chosen(self, _event=None):
        """A model was picked in the drop-down, which shows names."""
        self.select_model(list(C.POSE_MODELS)[self.model_box.current()])

    def select_model(self, key: str):
        """Make a model, a key of constants.POSE_MODELS, the one that runs."""
        if key == self.model_key:
            return
        try:
            if key not in self.models:
                self.models[key] = load_model(key)
        except Exception as err:     # missing or broken model file: keep the old model
            self.model_var.set(C.POSE_MODELS[self.model_key])
            text = f"Could not load {C.POSE_MODELS[key]}: {err}"
            self.status_rec.config(text=text)
            # The status line is on the Live tab only.
            messagebox.showerror("Pose model", text, parent=self.root)
            return
        self.model_key = key
        self.model_var.set(C.POSE_MODELS[key])
        self.unit = self.model.unit
        self._sync_buttons()
        if self.pipeline is not None and not self.plot_frozen:    # a frozen plot keeps its take
            self._clear_plots(time.perf_counter())

    def _active_changed(self):
        """The active individual, or the list of them, changed: the box shows it."""
        if self.subjects_tab is None:
            return
        people, active = self.subjects_tab.people, self.subjects_tab.active
        self.subject_box.config(values=[C.NO_SUBJECT_TEXT] + [p.label for p in people])
        self.subject_box.current(0 if active is None
                                 else 1 + [p.id for p in people].index(active.id))
        self._sync_buttons()

    def _subject_chosen(self, _event=None):
        """An individual was picked in the box: make it the active one."""
        index, people = self.subject_box.current(), self.subjects_tab.people
        self.subjects_tab.select(people[index - 1].id if index > 0 else None)

    def _play_take(self, path: Path):
        """Open a take on the Replay tab."""
        self.notebook.select(self.replay.frame)
        self.root.update_idletasks()
        self.replay.open(path)

    def import_take(self, person, path: Path, name: str, hfov_deg: float, clip=None):
        """Steps that make a take of a video file, see lib/recordings/importing.py."""
        return self.worker.run("lib.recordings.importing:import_take", person.folder, path, name,
                               hfov_deg, self.model_key, clip)

    def _people_changed(self):
        """Show the individuals there are now, on the Individuals and the Cut tab."""
        if self.subjects_tab.mode == "view":     # reloading would end the editing
            self.subjects_tab.reload()
        active = self.subjects_tab.active
        self.cut.reload(self.subjects_tab.people, active.id if active else None)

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
        elif old == str(self.population.frame):
            self.population.pause()
        elif old == str(self.cut.frame):
            self.cut.pause()
        elif old == str(self.annotate.frame):
            self.annotate.pause()
        self._feed_plots()
        if new == str(self.live):
            self.start_camera()
        elif new == str(self.replay.frame):
            self.replay.files.reload()
        elif new == str(self.population.frame):
            self.population.files.reload()
        elif new == str(self.dataset.frame):
            self.dataset.files.reload()
            self.dataset.reload()
        elif new == str(self.train.frame):
            self.train.files.reload()
            self.train.reload()
        elif new == str(self.subjects_tab.frame):
            self.subjects_tab.reload()
        elif new == str(self.cut.frame):
            self._people_changed()
        elif new == str(self.annotate.frame):
            self.annotate.files.reload()
            self.annotate.reload_labels()

    def start_camera(self) -> bool:
        """Open the webcam and start the threads. False if it cannot open."""
        self.close_source()
        if self.stuck is not None and self.stuck.camera_alive:
            self.status_perf.config(text="The camera still hangs in its last read")
            return False
        self.stuck = None
        try:
            # open_camera raises SystemExit when the device cannot be opened;
            # in a GUI we report it on screen and keep the window alive.
            cap = open_camera(C.CAMERA_INDEX, C.CAPTURE_WIDTH, C.CAPTURE_HEIGHT,
                              C.CAMERA_HOLD_FPS)
        except SystemExit as err:
            self.status_perf.config(text=str(err))
            return False
        if getattr(cap, "note", ""):
            self.status_rec.config(text=cap.note)
        self.t_prev = None
        self.shown_s.value = self.delay_ms.value = None
        self.pipeline = Pipeline(cap, self.config, self.t_app_start)
        self._set_reps(lambda text: self.status_rec.config(text=text))
        self._push_prediction()
        self.pipeline.start()
        self.plot_frozen = False
        self._clear_plots(time.perf_counter())
        self._sync_buttons()
        self._schedule_tick()
        return True

    def close_source(self):
        """Stop the threads and release the camera; a take under way is saved."""
        self.floor_deadline = None
        if self.take_state == "countdown" and self.pipeline.disarm():
            self._countdown_cancelled()
        if self.tick_job is not None:
            self.root.after_cancel(self.tick_job)
            self.tick_job = None
        pipeline, self.pipeline = self.pipeline, None
        if pipeline is not None:
            pipeline.stop()
            if pipeline.camera_alive:
                self.stuck = pipeline
            results, _ = pipeline.results()
            self._plot_results(results)
            self._handle_events(pipeline.events())
            if self.take is not None:      # it may not have come to its end
                self.take_ended = True
                self._finish_take(self.take_saved or "The take was not saved")
        self._sync_buttons()

    def toggle_capture(self):
        """Counting: cancel. Recording without a limit: stop. Otherwise ask whom and what to
        record, go live if needed, count."""
        if self.take_state == "countdown":
            if self.pipeline.disarm():       # else it has just started
                self._countdown_cancelled()
            return
        if self.take_state == "recording":
            self.pipeline.stop_take(self.take)
            self.take_state = "saving"
            self._sync_buttons()
            return

        self.subjects_tab.reload()
        active = self.subjects_tab.active
        # The frame loop keeps running beside the prompt, so lock the buttons.
        self.dialog_open = True
        self._sync_buttons()
        self.capture_prompt = CapturePrompt(self.root, self.subjects_tab.people,
                                            active.id if active else None, self._capture_chosen)

    def _capture_chosen(self, person):
        """The Capture prompt closed; person is None if it was cancelled."""
        prompt = self.capture_prompt
        self.dialog_open = False
        if self.closing:
            return
        self._sync_buttons()
        if person is None:
            return
        self.subjects_tab.reload()       # it may have been added in the prompt
        self.subjects_tab.select(person.id)
        self.rec_subject = person
        self.rec_kind = prompt.kind
        if self.rec_kind == "calib":
            self.select_model(C.CALIB_MODEL)
            if self.model_key != C.CALIB_MODEL:    # could not be loaded; the status says why
                return
        if self.pipeline is not None or self.start_camera():
            self.start_countdown()

    def open_settings(self):
        """Open the Settings window; the other buttons are locked meanwhile."""
        self.settings_open = True
        self._sync_buttons()
        SettingsWindow(self.root, self._settings_saved, self._settings_closed)

    def _settings_saved(self, waiting: int):
        self._people_changed()                   # the recordings folder may have changed
        self._settings_applied()
        self.replay.correction.reset()
        self.replay.files.reload()               # it shows that folder
        self.population.files.reload()
        self.dataset.files.reload()
        self.train.files.reload()
        self.annotate.files.reload()
        text = "Settings saved"
        if waiting:
            text += f"; {waiting} change{'s' if waiting > 1 else ''} at next launch"
        self.status_rec.config(text=text)

    def _save_correction(self, values: dict) -> str:
        """Store parameters of the correction, by field key; a text if it cannot."""
        try:
            settings.save({**settings.current(), **values})
        except OSError as err:
            return f"Could not save: {err}"
        self._settings_applied()
        return ""

    def _physical_chosen(self, physical: bool):
        """A radio of the View card: correct with the Physical or the Kinematic model, saved
        as the Settings field; the solver starts anew with it."""
        problem = self._save_correction({"PHYSICAL_MODEL": physical})
        self.status_rec.config(text=problem or f"Corrected by the "
                               f"{C.CORRECTION_MODELS[physical]} model")

    def _settings_applied(self):
        """Values that count at once have changed."""
        self.view.physical.set(C.PHYSICAL_MODEL)     # it may have changed on Replay
        self.replay.correction.vars["PHYSICAL_MODEL"].set(C.PHYSICAL_MODEL)   # or on Live
        self._show_overlay()                     # the text height may have
        self.plot.settings_changed()
        self.plot_generated.settings_changed()
        self._configure()

    def _settings_closed(self):
        self.settings_open = False
        self._sync_buttons()

    def fit_floor(self):
        """Count down C.COUNTDOWN_S, then fit the floor again, to the poses of seconds 1 to 3
        from the end of the count: stand still. During the count: cancel it."""
        if self.floor_deadline is not None:
            self.floor_deadline = None
            self.status_rec.config(text="Floor countdown cancelled")
        elif self.pipeline is not None:
            self.floor_deadline = time.perf_counter() + C.COUNTDOWN_S
        self._sync_buttons()

    def start_countdown(self):
        """Ask the threads for a take, which starts when the countdown is over."""
        self.take = Take(self.rec_subject.folder, self.rec_kind,
                         time.perf_counter() + C.COUNTDOWN_S)
        self.take_state, self.take_saved, self.take_ended = "countdown", None, False
        self.predict_note = ""
        # Back to the live rolling plot while counting down.
        if self.plot_frozen:
            self.plot_frozen = False
            self._clear_plots(time.perf_counter())
        self.pipeline.arm(self.take)
        self._sync_buttons()

    def _countdown_cancelled(self):
        self.take = self.take_state = None
        self._sync_buttons()
        self.status_rec.config(text="Countdown cancelled")

    def _finish_take(self, text: str, freeze: bool = True):
        """The take is over, and text says what became of it."""
        self.take = self.take_state = None
        self.status_rec.config(text=text)
        if freeze:
            # Freeze the plots on the finished take.
            self.plot.redraw()
            self.plot_frozen = self.plot.is_open
        self._sync_buttons()

    # ------------------------------------------------------------------
    # Showing what the threads did
    # ------------------------------------------------------------------
    def _schedule_tick(self):
        self.tick_job = self.root.after(C.UI_TICK_MS, self._tick)

    def _tick(self):
        """Plot the new poses, show the newest frame, update status, reschedule."""
        self.tick_job = None
        results, newest = self.pipeline.results()
        self._plot_results(results)
        failure = self._handle_events(self.pipeline.events())
        if failure:
            self.close_source()
            self.status_perf.config(text=failure)
            return
        now = time.perf_counter()
        if self.floor_deadline is not None and now >= self.floor_deadline:
            self.floor_deadline = None
            self.pipeline.fit_floor()
            self.status_rec.config(text="Fitting the floor: stand still")
            self._sync_buttons()
        if self.take_state == "recording" and self.take.over(now):
            self.take_state = "saving"
            self._sync_buttons()
        if self.take is not None and self.take_ended and self.take_saved is not None:
            self._finish_take(self.take_saved)
        if newest is not None:
            self._show_frame(*newest)
        self._schedule_tick()

    def _plot_results(self, results):
        """Add the poses to the plots; those of an older configuration are left out."""
        for result in results:
            if result.end:
                if result.take is self.take:
                    self.take_ended = True
                continue
            if result.config.generation != self.config.generation:
                continue
            if result.take is not None and result.take is not self.plot_take:
                # Plots restart at t = 0 so their time axis matches the CSV's t_s.
                self.plot_take = result.take
                self._clear_plots(result.take.t_start)
            # Of a take only its own frames, while it is not over.
            if self.plot_frozen or (result.take is None and self.take_ended
                                    and self.take is not None):
                continue
            # Rolling window except during a take, which is kept whole.
            self.plot.add(result.t, result.res, result.corrected,
                          rolling=result.take is None)
            self.tick_count += 1
            if self.tick_count % C.PLOT_REDRAW_EVERY == 0:
                self.plot.redraw()

    def _handle_events(self, events) -> str:
        """React to what the threads report; returns why they ended, if they did."""
        failure = ""
        for kind, *about in events:
            if kind == "started":
                self.take_state = "recording"
                self._sync_buttons()
            elif kind == "saved":
                take, error = about
                self.take_saved = self._saved_text(take, error)
                if take is self.take:
                    self.take_saved += self.predict_note
                if error:            # no more of it will come
                    self._finish_take(self.take_saved)
            elif kind == "saved_predicted":
                take, path, error = about
                note = (f" + {path.name}" if path is not None
                        else f"   labels not saved: {error}")
                if take is not self.take:            # its text is shown already
                    self.status_rec.config(text=self.status_rec.cget("text") + note)
                elif self.take_saved is None:
                    self.predict_note = note
                else:
                    self.take_saved += note
            elif kind == "failed_take":
                self._finish_take(about[1], freeze=False)
            else:
                failure = failure or about[0]
        return failure

    @staticmethod
    def _saved_text(take, error: str) -> str:
        video_note = (f" + {take.video_path.name}" if take.video_path is not None
                      else " (video could not be opened)")
        lost = f"   {take.lost} frames LOST, too many were waiting" if take.lost else ""
        return (f"Saved {take.frames} frames to {take.csv_path.name}{video_note}{lost}"
                + (f"   Stopped early: {error}" if error else ""))

    def _show_frame(self, image, result):
        """Compose and show a frame of the video, and the status lines."""
        config, res, take = result.config, result.res, self.take
        shown = self._compose(image, result)
        self.reps_card.show(result.reps)
        now = time.perf_counter()
        if self.take_state == "countdown":
            remaining = max(take.deadline - now, 0.0)
            if remaining > 0:
                self._draw_countdown(shown, math.ceil(remaining), C.COLOUR_TEXT)
            self.status_rec.config(text=f"Starting in {remaining:3.1f} s ...")
        elif self.floor_deadline is not None:
            remaining = max(self.floor_deadline - now, 0.0)
            if remaining > 0:
                self._draw_countdown(shown, math.ceil(remaining), C.COLOUR_TEXT)
            self.status_rec.config(text=f"Floor in {remaining:3.1f} s ...")
        elif self.take_state == "recording" and take.limit_s is not None:
            remaining = take.t_start + take.limit_s - now
            if 0 < remaining <= C.CAPTURE_HIGHLIGHT_S:
                self._draw_countdown(shown, math.ceil(remaining), C.COLOUR_HIGHLIGHT)
        self._photo = show_image(self.video, shown)

        # --- timing --------------------------------------------------------
        now = time.perf_counter()
        if self.t_prev is not None and now > self.t_prev:
            self.shown_s.update(now - self.t_prev)
        self.t_prev = now
        self.delay_ms.update((now - result.t) * 1000)
        if config.generation == self.config.generation:
            self.infer_ms.update(res.infer_ms)
            if result.corrected is not None:
                self.ik_ms.update(result.corrected.infer_ms)

        # --- status lines --------------------------------------------------
        shown_fps = 1.0 / self.shown_s.value if self.shown_s.value else 0.0
        ik_text = result.ik_text
        if result.corrected is not None and self.ik_ms.value is not None:
            ik_text = f"   IK {self.ik_ms.value:4.1f} ms"
        infer_ms = res.infer_ms if self.infer_ms.value is None else self.infer_ms.value
        self.status_perf.config(
            text=f"camera {self.pipeline.camera_fps:4.1f} fps   "
                 f"shown {shown_fps:4.1f} fps   "
                 f"delay {self.delay_ms.value:4.0f} ms   dropped {self.pipeline.skipped}   "
                 f"{C.POSE_MODELS[config.model_key]} {infer_ms:5.1f} ms"
                 f"{'' if res.found else ' (no pose)'}{ik_text}{result.floor_text}"
                 f"{result.predict_text}")
        if self.take_state in ("recording", "saving"):
            elapsed = now - take.t_start
            length = ""
            if take.limit_s is not None:
                elapsed = min(elapsed, take.limit_s)
                length = f" / {take.limit_s:.0f}"
            lost = f"   {take.lost} LOST" if take.lost else ""
            name = take.csv_path.name if take.csv_path is not None else ""
            self.status_rec.config(
                text=(f"{'REC' if self.take_state == 'recording' else 'Saving'} "
                      f"{C.TAKE_KINDS[take.kind]} {elapsed:5.1f}{length} s   "
                      f"{take.frames} frames{lost}   -> {name}{self.save_note}"))

    def _compose(self, frame, result):
        """The image to display, at the size of its room. Drawn on a copy: the original is
        recorded."""
        img = frame.copy()
        if self.live_overlay.on("floor") and result.corrected is not None:
            draw_floor(img, result.corrected.overlay)
        draw_poses(img, result.res, result.corrected, self.view.show_skeleton.get(),
                   self.view.show_corrected.get())
        # Mirror after drawing (skeleton stays on the body), before the text
        # (text stays readable).
        if C.UI_MIRROR:
            img = cv2.flip(img, 1)
        img = fit_image(img, self.video_box.winfo_width(), self.video_box.winfo_height())
        # Top left: the model's name, then the predicted labels below it.
        lines = [C.POSE_MODELS[result.config.model_key]] if self.view.show_skeleton.get() else []
        if self.live_overlay.on("model") and result.predict_text:    # a model is in use
            path = result.predicted or ()
            lines += predicted_lines(range(1, C.PREDICT_LANES + 1),
                                     {d: path[:d] for d in range(1, len(path) + 1)})
        put_label(img, lines)
        if self.live_overlay.on("orientation"):
            put_label(img, kinematics.yaw_lines(result.res, result.corrected), right=True)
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

    # ------------------------------------------------------------------
    # Shut-down
    # ------------------------------------------------------------------
    def _on_close(self):
        """Window closed: finish any take, free the source and the models."""
        if not (self.subjects_tab.confirm_discard() and self.cut.confirm_discard()
                and self.annotate.confirm_discard()):
            return
        self.closing = True
        self.close_source()         # also stops and saves a running capture
        self.replay.close()
        self.population.close()
        self.dataset.close()
        self.train.close()
        self.cut.close()
        self.annotate.close()
        self.subjects_tab.close()
        self.plot.close()
        self.plot_generated.close()
        self.worker.stop()
        self.train_worker.stop()
        for model in self.models.values():
            model.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    PoseApp(root)
    root.mainloop()   # hands control to Tk until the window is closed
