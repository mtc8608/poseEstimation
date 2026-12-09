"""
interface/tabs/replay_tab.py

The Replay tab of interface/user_interface.py:

    +-----------+-----------------------------------------------------------+
    |  tree of  |  ------------o------------------------------------------  |  timeline,
    |  folders  |  P ==lanes of predicted chunks=========================  |  full width
    |  and      |  A ==lanes of annotated segments=======================  |
    |  videos   |  [] legend: colour of each label                         |
    |           +--------------------+------------------+-------------------+
    |           |  video             | [Kin.][Phys.]    | Playback: |< < > |
    |           |                    |  3D bodies and   |  Loop, Speed      |
    +-----------+                    |  their controls  | View card         |
    | facts     |                    |                  | Predict card      |
    | [Refresh] |                    |                  | Reps card         |
    | [Other]   |                    |                  | Overlay card      |
    +-----------+--------------------+------------------+-------------------+

The tree (interface/components/file_tree.py) shows the recordings folder, and below it what the
selected video is; Other file opens a video that is not in it. The divider beside it can be dragged.
The tree and the Playback card are those of interface/tabs/video_tab.py; the View card, the plots,
the Signals window and the 3D bodies are a ViewArea (interface/components/view_area.py).

A video is opened whole before it can be played (lib.recordings.replay.open_take): its poses come
from its raw CSV, or else the model selected in the top bar is run on it, and they are
corrected together, which the Live tab cannot do. That is done in another process
(worker, a lib.common.worker.Worker). So the corrected curves of a take can
differ from those seen live. Opening and playing are those of interface/tabs/video_tab.py. The 3D bodies (interface/components/body_view.py) are the original and the corrected pose at
the frame shown, each seen from its own torso.

Plots opens the window with the plots of the whole take, with cursors at the frame shown
(interface/components/playback.py); it only follows this tab. Its Save video writes them, with
the video and the 3D bodies as they are seen here, to the exports folder
(interface/processes/plot_video.py). Signals opens the one in which the signals
of the 3D view's trails and of the table of numbers are ticked (interface/components/signals_window.py).

The "Kinematic model" and "Physical model" buttons above the 3D bodies open the two windows of
the Correction panel (interface/components/correction_panel.py), each with that model's
parameters of the correction; they block nothing and keep what was typed while closed; Reanalyze corrects the poses of the open take again with them. Opening a
take goes back to the saved ones.

The Predict card runs a trained movement model (Train tab, lib/learning/predict.py) on the
corrected poses of the open take, in the worker: its labels are chunks in the lanes under the
timeline (tag P), one lane per level (exercise, variant, phase); a click on one goes to its
first frame. Below them (tag A) the take's annotated segments (Annotate tab), one lane per
level. A label path has one colour in both, by the order its first chunk or segment begins
among those of its level; the legend under the lanes names them. The card is a PredictCard (interface/components/predict_card.py), shared
with Live; its values are not kept. Clear takes the chunks away, as opening another take or
correcting again does. In the tree, the videos of the takes of the dataset the chosen model was
trained on have the background of their split (constants.DATASET_SPLIT_TINTS), as on the Train
tab; none if that dataset is gone.

The Reps card (a RepsTable of interface/components/reps_card.py) shows the repetitions of the
whole take by every method at once, a row each, under the ground truth: the reps of the take's
annotated segments (reps.annotated), read when it is opened. Phases and Angle peaks count per top-level
movement of the model's labels that has phases, from the labels and joint angles of the last
Predict (lib.learning.reps.count), at once; Clear empties them. Autocorrelation and Signal
peaks need no labels: both count the take's corrected poses in one job of the worker
(reps.count_job), when the take is opened or corrected again and when their boxes change. The
boxes are in the window of its Boxes button, the ones Live keeps in settings.json.

The Overlay card's ticks (interface/components/overlay_card.py, shared with Live) choose what is written on the video at the frame shown: Predicted poses,
the predicted label of each level of the pose tree, its own part only (top left, below the model's name, "pose 2: ArmsCross");
Annotations, likewise per level, of the segments of the Annotate tab over that frame (bottom
left, "annotated 3: Eccentric / Concentric" where two differ; read when the take is opened); Orientation, the body angles (top right). Text (px) is the height of all text on the
videos, here and on Live: the Settings field "Overlay text height", saved as it is. They are kept in settings.json.
"""

import tkinter as tk

import constants as C
import settings
from lib.learning import features, reps, train
from lib.common.drawing import draw_floor, put_label
from lib.modeling import kinematics
from lib.recordings import annotations, dataset, subjects
from interface.components.correction_panel import CorrectionPanel
from interface.components.overlay_card import OverlayCard, predicted_lines
from interface.components.predict_card import PredictCard
from interface.components.reps_card import RepsTable
from interface.components.view_area import ViewArea
from interface.components.widgets import radio_row
from interface.tabs.video_tab import VideoTab


class ReplayTab(VideoTab):
    """
    context(path) gives (kinematic_model block or None, field of view, reason why none,
    key of the model to run) for a video. on_signals(selection) is called when the ticked
    signals change; selection holds the ones to start with. on_save(values)
    stores Settings fields (the correction's parameters, the text height), by field key, and
    returns a text if it cannot.
    plot: the PlotWindow, which is this tab's while it is selected. overlay: the ticks of the
    Overlay card to start with, key of C.REPLAY_OVERLAYS -> bool (missing: ticked);
    on_overlay(ticks) stores them and returns a text if it cannot. reps_periodic: the texts of
    the Reps card's boxes to start with; on_reps_periodic(texts) stores other ones that are
    right.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, on_save, plot,
                 overlay: dict, on_overlay, reps_periodic: dict, on_reps_periodic):
        super().__init__(parent, worker, on_pick=self.pick_chunk, tree=True, playback=True,
                         groups=(("P", C.PREDICT_LANES), ("A", C.ANNOTATE_LEVELS)),
                         legend=True)
        self.context, self.plot = context, plot
        self.locked = False       # the Settings window is open
        self.predicted = {}       # chunk key -> (first, last, label path)
        self.levels = []          # levels predicted, in order
        self.segments = []        # annotated segments of the open take
        self.reps_data = None     # what the last Predict gives reps.count, None: none
        self.on_reps_periodic = on_reps_periodic
        self.on_save = on_save

        pad = C.UI_PADDING
        middle = tk.Frame(self.main)
        self.area = ViewArea(self.playback.cards, middle, plot, selection, on_signals,
                             self.job, self.say, on_video=self.refresh)
        # The row of cards becomes the column right of the 3D bodies: Playback (without its
        # timeline, which is a strip of its own on top), View, Predict, Reps and Overlay.
        side = self.playback.cards
        for k, card in enumerate(side.winfo_children()):
            card.pack_configure(side=tk.TOP, fill=tk.X, padx=0, pady=(pad if k else 0, 0))
        self.predict_card = PredictCard(side, on_change=self._mark_dataset)
        self.btn_predict = tk.Button(self.predict_card.buttons, text="Predict", width=8,
                                     command=self.predict)
        self.btn_predict.pack(side=tk.LEFT)
        self.btn_clear = tk.Button(self.predict_card.buttons, text="Clear", width=8,
                                   command=self.clear_predicted)
        self.btn_clear.pack(side=tk.LEFT, padx=(pad, 0))
        self.predict_card.frame.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        self.reps_card = RepsTable(side, reps_periodic, self._reps_periodic_entered)
        self.reps_card.frame.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        self.overlay = OverlayCard(side, C.REPLAY_OVERLAYS, overlay, on_overlay,
                                   on_save, self.say, self.refresh)
        self.overlay.frame.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        side.pack_forget()
        self.timeline.canvas.pack(in_=self.main, side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        middle.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        self._video_label(middle, lambda: (self.area.body.min_width() + side.winfo_reqwidth()
                                           + 5 * pad)).pack(side=tk.LEFT, fill=tk.Y)
        self.area.body.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(pad, 0))
        side.pack(in_=middle, side=tk.LEFT, anchor="n", fill=tk.Y, padx=(3 * pad, pad))
        side.lift()      # made before middle, it would be drawn under it
        # The correction's parameters, a window per model opened from above the 3D bodies.
        top = tk.Frame(self.area.body.frame)
        top.pack(side=tk.TOP, fill=tk.X, pady=(0, pad), before=self.area.body.holder)
        self.correction = CorrectionPanel(self.frame, self.reanalyze, on_save,
                                          lambda: self.reanalyze(again=True))
        for tab in settings.CORRECTION_TABS:
            tk.Button(top, text=tab, command=lambda t=tab: self.correction.open(t)) \
                .pack(side=tk.LEFT, padx=(0, pad))
        # Kinematic or Physical model, as on Live's View card: saved, and the open take
        # corrected again with it.
        radio_row(top, C.CORRECTION_MODELS, self.correction.vars["PHYSICAL_MODEL"],
                  self._physical_chosen, padx=(pad, 0))
        self.area.show_floor = self._floor_ticked
        self._status_label()
        self.files.reload()          # what it reports needs the status line
        self._mark_dataset()
        self._sync()

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        super()._sync()
        self.area.sync()
        take = self.take
        can = (take is not None and take.corrected is not None
               and any(c is not None for c in take.corrected) and train.torch_found())
        self.btn_predict.config(state=tk.NORMAL if can and self.free else tk.DISABLED)
        self.btn_clear.config(state=tk.NORMAL if self.predicted else tk.DISABLED)
        self.correction.set_state(
            self.take is not None and self.take.body_model is not None and self.free,
            not self.locked)

    def _physical_chosen(self):
        """A radio beside the models' buttons: store the model, correct the open take with it."""
        problem = self.on_save({"PHYSICAL_MODEL": self.correction.vars["PHYSICAL_MODEL"].get()})
        if problem:
            self.say(problem)
        self.reanalyze()

    def lock(self, locked: bool):
        """The Settings window is open or not: both must not store the parameters."""
        self.locked = locked
        self.overlay.lock(locked)
        self._sync()

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def _arguments(self, path):
        self.correction.reset()      # what was tried counts for the take it was tried on
        body_model, hfov, reason, model_key = self.context(path)
        return model_key, body_model, hfov, reason

    def _opened(self):
        take = self.take
        self.predicted, self.levels = {}, []      # the timeline dropped its chunks
        self._set_reps(None)
        self._count_periodic()
        self.playback.reset_speed()
        self.files.select(take.path)
        self._show_poses()
        note = ""
        try:
            _frames, self.segments = annotations.load(take.path)
        except (OSError, ValueError) as err:
            self.segments = []
            note = f"   annotations not read: {err}"
        if self.segments:
            self.reps_card.show_counts(RepsTable.ANNOTATED, reps.annotated(self.segments))
        else:
            self.reps_card.show_counts(RepsTable.ANNOTATED, None,
                                       missing="not read" if note else "no annotations")
        self._show_lanes()
        self.say(f"{take.path.name}   {len(take.times)} frames   poses: {take.source}"
                 + (f"   corrected: {take.corrected_reason}" if take.corrected_reason else "")
                 + self._floor_note(take) + note)

    @staticmethod
    def _floor_note(take) -> str:
        """The status line's word on the take's floor, the dynamics' ground."""
        if take.body_model is None:
            return ""
        if take.floor is None:
            return "   NO FLOOR (no still poses in its first seconds): no forces"
        return f"   floor: tilt {take.floor.get('tilt_deg')}°"

    def reanalyze(self, again: bool = False):
        """Correct the poses of the open take again with the parameters of the panel; again:
        fit its floor again first."""
        take = self.take
        if take is None or take.body_model is None or not self._can_start():
            return
        correction = self.correction.correction()
        if correction is None:       # a value is wrong, and marked
            return
        self.pause()
        self._start("Fitting the floor" if again else "Correcting",
                    "lib.recordings.replay:correct_take",
                    (take.path, take.results, take.times, take.w, take.h, take.body_model,
                     take.hfov, correction, again),
                    lambda answer: self._corrected(take, answer, again))

    def _corrected(self, take, answer, again: bool = False):
        """Correcting has ended; answer (corrected, floor) is None if it failed or was cancelled."""
        if self.closed or self.take is not take:
            return
        if answer is None:
            self.say(f"Not corrected again   {self.worker.note}")
            return
        take.corrected, take.floor = answer
        self.clear_predicted()
        self._show_poses()
        self.say(f"{take.path.name}   corrected again" + self._floor_note(take))
        self.go(self.index)
        self._count_periodic()

    def _show_poses(self):
        """The poses of the open take, in the plots, the numbers and the 3D view."""
        take = self.take
        length = (kinematics.body_length(take.body_model) if take.body_model is not None
                  else None)
        folder = subjects.person_folder(take.path)
        mass = subjects.load(folder).data.get("mass_kg") if folder is not None else None
        self.area.set_poses(take, take.results, take.corrected, length, length,
                            take.corrected_reason, take.path.stem,
                            mass if isinstance(mass, (int, float)) and mass > 0 else None)
        self._sync()

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------
    def predict(self):
        """Run the model of the box on the corrected poses of the open take."""
        take = self.take
        if take is None or take.corrected is None or not self._can_start():
            return
        folder = self.predict_card.folder()
        if folder is None:
            self.say("Not predicted: no trained model (Train tab)")
            return
        values = self.predict_card.values(self.say)    # threshold None: Tuned
        if values is None:
            return
        self.pause()
        self._start(f"Predicting with {folder.name}", "lib.learning.predict:predict",
                    (folder, take.corrected, take.times, values["threshold"], values["hold"]),
                    lambda answer: self._predicted(take, folder, answer))

    def _predicted(self, take, folder, answer):
        """Predicting has ended; answer is None if it failed or was cancelled."""
        if self.closed or self.take is not take:
            return
        if answer is None:
            self.say(f"Not predicted   {self.worker.note}")
            self._sync()
            return
        levels, reps_data = answer
        self.predicted = {}
        self.levels = sorted(level for level in levels if level <= C.PREDICT_LANES)
        for level, chunks in levels.items():
            if level > C.PREDICT_LANES:
                continue
            for k, (first, last, label) in enumerate(chunks):
                self.predicted[(level, k)] = (first, last, label)
        self._show_lanes()
        self._set_reps(reps_data)
        self.say(f"{folder.name}: " + "   ".join(
            f"level {level} {len(chunks)} chunks" for level, chunks in levels.items()))
        self._sync()

    def _show_lanes(self):
        """The predicted chunks and the annotated segments in the timeline's lanes, a label
        path the same colour in both, and the legend of those colours."""
        spans = {}                # (lane, key) -> (first, last, level, label path)
        for (level, k), (first, last, label) in self.predicted.items():
            spans[(level - 1, (level, k))] = (first, last, level, tuple(label))
        for n, segment in enumerate(self.segments):
            for level in range(1, min(len(segment.labels), C.ANNOTATE_LEVELS) + 1):
                spans[(C.PREDICT_LANES + level - 1, ("annotated", level, n))] = (
                    segment.first, segment.last, level, tuple(segment.labels[:level]))
        order = {}                # level -> label paths, by the frame they first begin at
        for first, _last, level, path in sorted(spans.values()):
            order.setdefault(level, {}).setdefault(path, None)
        colours = {path: C.ANNOTATE_COLOURS[k % len(C.ANNOTATE_COLOURS)]
                   for paths in order.values() for k, path in enumerate(paths)}
        self.timeline.set_chunks({key: (first, last, colours[path], lane)
                                  for (lane, key), (first, last, _level, path) in spans.items()})
        self.timeline.set_legend({" > ".join(path): colours[path]
                                  for level in sorted(order) for path in order[level]})

    def _set_reps(self, data):
        """Keep what Predict gave (None: none), and count the take's reps from it by the
        methods that need labels."""
        self.reps_data = data
        for method in C.REPS_METHODS:
            if method in reps.PERIODIC:
                continue
            if data is None:
                self.reps_card.show_counts(method, None, missing="after Predict")
                continue
            counter = reps.count(method, data["nodes"], data["peaks"], data["paths"],
                                 data["state"], data["t"], data["valid"])
            self.reps_card.show_counts(method, dict(counter.counts), counter.problem)

    def _count_periodic(self):
        """Count the open take's corrected poses by the methods without labels, both in one
        job of the worker."""
        take = self.take
        for method in reps.PERIODIC:
            self.reps_card.show_counts(method, None)
        if take is None or take.corrected is None:
            return
        state, _world, times, valid = features.from_poses(take.corrected, take.times)
        if not valid.any():
            for method in reps.PERIODIC:
                self.reps_card.show_counts(method, None, missing="no corrected poses")
            return
        settings = self.reps_card.periodic_values(self.say)
        if settings is None:
            return
        if not self._can_start():
            for method in reps.PERIODIC:
                self.reps_card.show_counts(method, None, missing="not counted: busy")
            return

        def counted(result, note):
            if self.take is not take:
                return
            if result is None:
                self.say(f"Reps not counted   {note}")
                return
            for method, (counts, problem) in result.items():
                self.reps_card.show_counts(method, counts, problem)

        self.job("Counting reps", "lib.learning.reps:count_job", state, times, valid, settings,
                 then=counted)

    def show_reps_periodic(self, texts: dict):
        """Live's Reps card has other boxes: take them, and count the take again."""
        self.reps_card.set_periodic(texts)
        self._count_periodic()

    def _reps_periodic_entered(self):
        """Other boxes: kept if they are right, and the take counted again."""
        if self.reps_card.periodic_values(self.say) is None:
            return
        self.on_reps_periodic(self.reps_card.periodic_texts())
        self._count_periodic()

    def _mark_dataset(self):
        """Tint in the tree the takes of the dataset the chosen model was trained on."""
        folder = self.predict_card.folder()
        name = next((config.get("dataset") for p, config, _ in train.trained() if p == folder),
                    None)
        manifest = next((m for p, m in train.datasets() if p.name == name), None)
        self.files.mark(dataset.split_videos(manifest))

    def pick_chunk(self, key):
        """A predicted chunk was clicked: go to its first frame and say what it is."""
        if key not in self.predicted:
            return
        first, last, label = self.predicted[key]
        self.go(first)
        self.say(f"{' > '.join(label)}   frames {first} - {last}   "
                 f"{self.take.times[first]:.2f} - {self.take.times[last]:.2f} s")

    def clear_predicted(self):
        self.predicted, self.levels = {}, []
        self._set_reps(None)
        self._show_lanes()          # the annotated segments stay
        self._sync()

    def show_plots(self):
        """Fill the plots window, while this tab is selected."""
        self.area.show_plots()

    def save_video(self):
        """Write the plots shown, the video and the 3D bodies of the open take to a video."""
        self.area.save_video()

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def pause(self):
        self.area.pause()
        super().pause()

    def _floor_ticked(self) -> bool:
        return self.overlay.on("floor")

    def _draw(self, img, index):
        if self.overlay.on("floor") and self.take is not None and self.take.corrected:
            corrected = self.take.corrected[index]
            draw_floor(img, corrected.overlay if corrected is not None else None)
        self.area.draw(img, index)

    def _draw_text(self, img):
        self.area.draw_text(img, self.index, self.overlay.on("orientation"),
                            self._predicted_lines(self.index))
        put_label(img, self._annotated_lines(self.index), bottom=True)

    def _predicted_lines(self, index: int) -> list[str]:
        """The predicted labels at a frame, if the tick says so."""
        if not self.overlay.on("model"):
            return []
        found = {level: label for (level, _), (first, last, label) in self.predicted.items()
                 if first <= index <= last}
        return predicted_lines(self.levels, found)

    def _annotated_lines(self, index: int) -> list[str]:
        """The annotated segments at a frame, if the tick says so."""
        lines = []
        if self.overlay.on("annotations") and self.take is not None:
            over = [s.labels for s in self.segments if s.first <= index <= s.last]
            if not over:
                lines.append("annotated: -")
            for depth in range(1, max(map(len, over), default=0) + 1):
                names = dict.fromkeys(labels[depth - 1] for labels in over if len(labels) >= depth)
                lines.append(f"annotated {depth}: " + " / ".join(names))
        return lines

    def _shown(self, index):
        self.area.shown(index, self.playing)

    def close(self):
        super().close()
        self.area.close()
