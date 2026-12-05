"""
interface/tabs/replay_tab.py

The Replay tab of interface/user_interface.py:

    +-----------+-----------------------------------------------------------+
    |  tree of  |  [|<] [<] [Play] [>] [>|]   3.2 / 11 s | [x] Show skeleton  |  Playback
    |  folders  |  ------------o-----------------------  | [ ] Show corrected |  and View
    |  and      |  [x] Loop   Speed ----o----   1.0x     | [Plots]            |  cards
    |  videos   |                                        | [Signals]          |
    |           +--------------------+------------------+-------------------+
    +-----------+  video             |  3D bodies and   |  correction       |
    | facts     |                    |  their controls  |                   |
    | [Refresh] |                    |                  |                   |
    | [Other]   |                    |                  |                   |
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

The Correction panel (interface/components/correction_panel.py) holds the parameters of the
correction; Reanalyze corrects the poses of the open take again with them. Opening a
take goes back to the saved ones.

The Predict card runs a trained movement model (Train tab, lib/learning/predict.py) on the
corrected poses of the open take, in the worker: its labels are chunks in the lanes under the
timeline, one lane per level (exercise, variant, phase), coloured per label; a click on one
goes to its first frame. Threshold and Hold frames are those of the prediction; Clear takes the
chunks away, as opening another take or correcting again does.

The Overlay card's ticks choose what is written on the video at the frame shown: Model results,
the predicted label of each level, its own part only (bottom left, "model 2: ArmsCross");
Annotations, likewise per level, of the segments of the Annotate tab over that frame (below
them, "annotated 3: Eccentric / Concentric" where two differ; read when the take is opened); Orientation, the body angles (top right). Text (px) is the height of all text on the
videos, here and on Live: the Settings field "Overlay text height", saved as it is. They are kept in settings.json.
"""

import tkinter as tk
from tkinter import ttk

import constants as C
import settings
from lib.common.values import parse_number
from lib.learning import train
from lib.common.drawing import put_label
from lib.modeling import kinematics
from lib.recordings import annotations
from interface.components.correction_panel import CorrectionPanel
from interface.components.view_area import ViewArea
from interface.components.widgets import clear_marks, mark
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
    on_overlay(ticks) stores them and returns a text if it cannot.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, on_save, plot,
                 overlay: dict, on_overlay):
        super().__init__(parent, worker, on_pick=self.pick_chunk, tree=True, playback=True,
                         lanes=C.PREDICT_LANES)
        self.context, self.plot = context, plot
        self.locked = False       # the Settings window is open
        self.predicted = {}       # chunk key -> (first, last, label path)
        self.models = {}          # name shown -> folder of a trained model
        self.levels = []          # levels predicted, in order
        self.segments = []        # annotated segments of the open take
        self.on_overlay, self.on_save = on_overlay, on_save
        self.overlay = {key: tk.BooleanVar(value=overlay.get(key, True))
                        for key in C.REPLAY_OVERLAYS}

        pad = C.UI_PADDING
        middle = tk.Frame(self.main)
        self.area = ViewArea(self.playback.cards, middle, plot, selection, on_signals,
                             self.job, self.say, on_video=self.refresh)
        self._predict_card(self.playback.cards).pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))
        self._overlay_card(self.playback.cards).pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))
        middle.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        card = tk.LabelFrame(middle, text="Correction")
        self._video_label(middle, lambda: (self.area.body.min_width() + card.winfo_reqwidth()
                                           + 5 * pad)).pack(side=tk.LEFT, fill=tk.Y)
        self.area.body.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(pad, 0))
        card.pack(side=tk.LEFT, anchor="n", fill=tk.Y, padx=(3 * pad, pad))
        self.correction = CorrectionPanel(card, self.reanalyze, on_save)
        self.correction.frame.pack(fill=tk.BOTH, expand=True)
        self._status_label()
        self.files.reload()          # what it reports needs the status line
        self._sync()

    def _predict_card(self, parent):
        """Model box, Threshold, Hold frames, Predict and Clear."""
        pad = C.UI_PADDING
        card = tk.LabelFrame(parent, text="Predict", padx=pad, pady=pad)
        self.model_box = ttk.Combobox(card, state="readonly", width=22,
                                      postcommand=self._list_models)
        self.model_box.pack(side=tk.TOP, anchor="w")
        grid = tk.Frame(card)
        grid.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        self.predict_boxes = {}
        for row, (key, label, start) in enumerate((
                ("threshold", "Threshold", f"{C.TRAIN_THRESHOLD:g}"),
                ("hold", "Hold frames", str(C.PREDICT_HOLD_FRAMES)))):
            tk.Label(grid, text=label).grid(row=row, column=0, sticky="w")
            box = tk.Entry(grid, width=6)
            box.insert(0, start)
            box.grid(row=row, column=1, sticky="w", padx=pad)
            self.predict_boxes[key] = box
        buttons = tk.Frame(card)
        buttons.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        self.btn_predict = tk.Button(buttons, text="Predict", width=8, command=self.predict)
        self.btn_predict.pack(side=tk.LEFT)
        self.btn_clear = tk.Button(buttons, text="Clear", width=8, command=self.clear_predicted)
        self.btn_clear.pack(side=tk.LEFT, padx=(pad, 0))
        self._list_models()
        return card

    def _overlay_card(self, parent):
        """A tick per thing written on the video."""
        card = tk.LabelFrame(parent, text="Overlay", padx=C.UI_PADDING, pady=C.UI_PADDING)
        for key, text in C.REPLAY_OVERLAYS.items():
            tk.Checkbutton(card, text=text, variable=self.overlay[key],
                           command=self._overlay_changed).pack(side=tk.TOP, anchor="w")
        row = tk.Frame(card)
        row.pack(side=tk.TOP, anchor="w", pady=(C.UI_PADDING, 0))
        tk.Label(row, text="Text (px)").pack(side=tk.LEFT)
        self.font_box = tk.Entry(row, width=5)
        self.font_box.pack(side=tk.LEFT, padx=C.UI_PADDING)
        self.font_box.bind("<Return>", lambda _e: self._font_changed())
        self.font_box.bind("<FocusOut>", lambda _e: self._font_changed())
        self._show_font()
        return card

    def _show_font(self):
        self.font_box.delete(0, tk.END)
        self.font_box.insert(0, str(C.FONT_HEIGHT_PX))

    def _font_changed(self):
        """The text height was typed: check it, store it as the Settings field, draw again."""
        if self.locked or self.font_box.get().strip() == str(C.FONT_HEIGHT_PX):
            return
        field = next(f for f in settings.FIELDS if f.const == "FONT_HEIGHT_PX")
        clear_marks({"font": self.font_box})
        try:
            value = settings.parse(field, self.font_box.get())
        except ValueError as err:
            mark(self.font_box)
            self.say(f"Text (px): {err}")
            return
        problem = self.on_save({field.key: value})
        if problem:
            self.say(problem)
            return
        self.say(f"Text height {value} px")
        self.refresh()

    def _overlay_changed(self):
        """A tick changed: store the ticks and draw the frame again."""
        problem = self.on_overlay({key: var.get() for key, var in self.overlay.items()})
        if problem:
            self.say(problem)
        self.refresh()

    def _list_models(self):
        """The trained models in the box, read again each time it opens."""
        self.models = {p.name: p for p, _, _ in train.trained()}
        self.model_box.config(values=list(self.models))
        if self.model_box.get() not in self.models:
            self.model_box.set(next(iter(self.models), ""))

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        super()._sync()
        self.area.sync()
        take = self.take
        can = (take is not None and take.corrected is not None
               and any(c is not None for c in take.corrected) and train.torch_found())
        self.btn_predict.config(state=tk.NORMAL if can and self._steps is None else tk.DISABLED)
        self.btn_clear.config(state=tk.NORMAL if self.predicted else tk.DISABLED)
        self.correction.set_state(
            self.take is not None and self.take.body_model is not None, not self.locked)
        self.font_box.config(state=tk.DISABLED if self.locked else tk.NORMAL)

    def lock(self, locked: bool):
        """The Settings window is open or not: both must not store the parameters."""
        self.locked = locked
        if not locked:
            self._show_font()        # it may have changed there
            clear_marks({"font": self.font_box})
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
        self.playback.reset_speed()
        self.files.select(take.path)
        self._show_poses()
        note = ""
        try:
            _frames, self.segments = annotations.load(take.path)
        except (OSError, ValueError) as err:
            self.segments = []
            note = f"   annotations not read: {err}"
        self.say(f"{take.path.name}   {len(take.times)} frames   poses: {take.source}"
                 + (f"   corrected: {take.corrected_reason}" if take.corrected_reason else "")
                 + note)

    def reanalyze(self):
        """Correct the poses of the open take again with the parameters of the panel."""
        take = self.take
        if self._steps is not None or self.closed or take is None or take.body_model is None:
            return
        correction = self.correction.correction()
        if correction is None:       # a value is wrong, and marked
            return
        self.pause()
        corrected = self._run("Correcting", self.worker.run(
            "lib.recordings.replay:correct", take.results, take.times, take.w, take.h, take.body_model,
            take.hfov, correction))
        if self.closed:
            return
        if corrected is None:
            self.say(f"Not corrected again   {self.worker.note}")
            return
        take.corrected = corrected
        self.clear_predicted()
        self._show_poses()
        self.say(f"{take.path.name}   corrected again")
        self.go(self.index)

    def _show_poses(self):
        """The poses of the open take, in the plots, the numbers and the 3D view."""
        take = self.take
        length = (kinematics.body_length(take.body_model) if take.body_model is not None
                  else None)
        self.area.set_poses(take, take.results, take.corrected, length, length,
                            take.corrected_reason, take.path.stem)
        self._sync()

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------
    def predict(self):
        """Run the model of the box on the corrected poses of the open take."""
        take = self.take
        if self._steps is not None or self.closed or take is None or take.corrected is None:
            return
        folder = self.models.get(self.model_box.get())
        if folder is None:
            self.say("Not predicted: no trained model (Train tab)")
            return
        clear_marks(self.predict_boxes)
        values = {}
        for key, (lo, hi, whole) in {"threshold": (0, 1, False),
                                     "hold": (1, C.PREDICT_HOLD_MAX, True)}.items():
            try:
                values[key] = parse_number(self.predict_boxes[key].get(), lo, hi, whole)
            except ValueError as err:
                mark(self.predict_boxes[key])
                self.say(f"Not predicted: {key}: {err}")
                return
        self.pause()
        levels = self._run(f"Predicting with {folder.name}", self.worker.run(
            "lib.learning.predict:predict", folder, take.corrected, take.times,
            values["threshold"], values["hold"]))
        if self.closed or self.take is not take:
            return
        if levels is None:
            self.say(f"Not predicted   {self.worker.note}")
            self._sync()
            return
        self.predicted, blocks = {}, {}
        self.levels = sorted(level for level in levels if level <= C.PREDICT_LANES)
        for level, chunks in levels.items():
            if level > C.PREDICT_LANES:
                continue
            names = list(dict.fromkeys(label for _, _, label in chunks))
            for k, (first, last, label) in enumerate(chunks):
                key = (level, k)
                self.predicted[key] = (first, last, label)
                blocks[key] = (first, last, C.ANNOTATE_COLOURS[
                    names.index(label) % len(C.ANNOTATE_COLOURS)], level - 1)
        self.timeline.set_chunks(blocks)
        self.say(f"{folder.name}: " + "   ".join(
            f"level {level} {len(chunks)} chunks" for level, chunks in levels.items()))
        self._sync()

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
        self.timeline.set_chunks({})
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

    def _draw(self, img, index):
        self.area.draw(img, index)

    def _draw_text(self, img):
        self.area.draw_text(img, self.index, self.overlay["orientation"].get())
        put_label(img, self._overlay_lines(self.index), bottom=True)

    def _overlay_lines(self, index: int) -> list[str]:
        """The predicted labels and the annotated segments at a frame, as the ticks say."""
        lines = []
        if self.overlay["model"].get():
            found = {level: label for (level, _), (first, last, label) in self.predicted.items()
                     if first <= index <= last}
            lines += [f"model {level}: " + (found[level][-1] if level in found else "-")
                      for level in self.levels]
        if self.overlay["annotations"].get() and self.take is not None:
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
