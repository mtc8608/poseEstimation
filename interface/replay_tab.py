"""
interface/replay_tab.py

The Replay tab of interface/user_interface.py:

    +-----------+-----------------------------------------------------------+
    |  tree of  |  [|<] [<] [Play] [>] [>|]   3.2 / 11 s | [x] Show skeleton  |  Playback
    |  folders  |  ------------o-----------------------  | [ ] Show corrected |  and View
    |  and      |  [x] Loop   Speed ----o----   1.0x     | [Plots]            |  cards
    |  videos   +--------------------+------------------+-------------------+
    |           |  video             |  3D bodies and   |  signal picker or |
    +-----------+                    |  their controls  |  correction       |
    | facts     +--------------------+------------------+-------------------+
    | [Refresh] |  numbers of the ticked signals, original and corrected     |
    | [Other]   |                                                            |
    +-----------+-----------------------------------------------------------+

The tree (interface/file_tree.py) shows the recordings folder, and below it what the
selected video is; Other file opens a video that is not in it. The divider beside it can be dragged.

A video is opened whole before it can be played (lib.replay.open_take): its poses come
from its raw CSV, or else the model selected in the top bar is run on it, and they are
corrected together, which the Live tab cannot do. That is done in another process
(worker, a lib.worker.Worker). So the corrected curves of a take can
differ from those seen live. Opening and playing are those of interface/video_tab.py. The 3D bodies (interface/body_view.py) are the original and the corrected pose at
the frame shown, each seen from its own torso.

Plots opens the window with the curves of the ticked signals over the whole take, with a
cursor at the frame shown (interface/playback.py); it only follows this tab.

The Correction panel (interface/correction_panel.py) holds the parameters of the
correction; Reanalyze corrects the poses of the open take again with them. Opening a
take goes back to the saved ones.
"""

import time
import tkinter as tk
from tkinter import ttk

import numpy as np

import constants as C
from lib import kinematics, signals
from lib.utils import draw_poses, put_label
from interface.body_view import BodyView
from interface.correction_panel import CorrectionPanel
from interface.file_tree import FileTree
from interface.signal_picker import SignalPicker
from interface.video_tab import VideoTab
from interface.widgets import ViewCard


class ReplayTab(VideoTab):
    """
    context(path) gives (kinematic_model block or None, field of view, reason why none,
    key of the model to run) for a video. on_signals(selection) is called when the ticks
    of this tab's picker change; selection holds the ones to start with. on_save(values)
    stores parameters of the correction, by field key, and returns a text if it cannot.
    plot: the PlotWindow, which is this tab's while it is selected.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, on_save, plot):
        super().__init__(parent, worker)
        self.context, self.plot = context, plot
        self.history = signals.History()    # the poses of the open take
        self._cursor_at = 0.0     # perf_counter time the cursor was last moved
        self.locked = False       # the Settings window is open

        pad = C.UI_PADDING
        self.timeline.canvas.pack(in_=self.card, side=tk.TOP, fill=tk.X, padx=pad)
        row = tk.Frame(self.card)
        row.pack(side=tk.TOP, fill=tk.X)
        self.loop = tk.BooleanVar(self.frame, value=True)
        tk.Checkbutton(row, text="Loop", variable=self.loop).pack(side=tk.LEFT, padx=pad)
        self._speed_slider(row)
        self.view = ViewCard(self.cards, plot.open, self.refresh)
        self.view.frame.pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))

        middle = tk.Frame(self.main)
        middle.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self._video_label(middle).pack(side=tk.LEFT, anchor="n")
        self.body = BodyView(middle)
        self.body.frame.pack(side=tk.LEFT, anchor="n", padx=(pad, 0))
        self.body.show_reason("No video")
        tabs = ttk.Notebook(middle)
        tabs.pack(side=tk.LEFT, anchor="n", fill=tk.BOTH, expand=True, padx=(3 * pad, pad))
        self.picker = SignalPicker(tabs, selection, on_signals)
        tabs.add(self.picker.frame, text="Signals")
        self.correction = CorrectionPanel(tabs, self.reanalyze, on_save)
        tabs.add(self.correction.frame, text="Correction")

        self.numbers = tk.Text(self.main, height=C.REPLAY_NUMBERS_ROWS,
                               font=("monospace", 10), state=tk.DISABLED, wrap=tk.NONE)
        self.numbers.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self._status_label()
        self.files.reload()          # what it reports needs the status line
        self._sync()

    def _main_frame(self):
        """The right side of a divider; the tree is on its left."""
        panes = tk.PanedWindow(self.frame, orient=tk.HORIZONTAL, sashwidth=C.UI_PADDING)
        panes.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.files = FileTree(panes, self.open, self.load_file, self.say)
        main = tk.Frame(panes)
        panes.add(self.files.frame, width=C.REPLAY_TREE_WIDTH_PX, stretch="never")
        panes.add(main, stretch="always")
        return main

    def _controls_parent(self):
        """The Playback card, in a row of cards."""
        pad = C.UI_PADDING
        self.cards = tk.Frame(self.main)
        self.cards.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.card = tk.LabelFrame(self.cards, text="Playback")
        self.card.pack(side=tk.LEFT, fill=tk.Y)
        return self.card

    def _speed_slider(self, parent):
        """The speed of playing, with a mark at 1x; a double click goes back to that."""
        least, most, step = C.REPLAY_SPEED
        tk.Label(parent, text="Speed").pack(side=tk.LEFT, padx=(3 * C.UI_PADDING, 0))
        column = tk.Frame(parent)
        column.pack(side=tk.LEFT, padx=C.UI_PADDING)
        self.speed_scale = tk.Scale(column, orient=tk.HORIZONTAL, from_=least, to=most,
                                    resolution=step, showvalue=False,
                                    length=C.REPLAY_SPEED_SLIDER_PX, command=self._speed_moved)
        self.speed_scale.pack(side=tk.TOP)
        marks = tk.Canvas(column, width=C.REPLAY_SPEED_SLIDER_PX, highlightthickness=0)
        text = marks.create_text(0, 4, text="1x", anchor="n")
        line = marks.create_line(0, 0, 0, 4)
        marks.config(height=marks.bbox(text)[3])
        marks.pack(side=tk.TOP, fill=tk.X)

        def place(_event):      # the scale knows where its values are once it is shown
            x = self.speed_scale.coords(1.0)[0]
            marks.coords(text, x, 4)
            marks.coords(line, x, 0, x, 4)
        self.speed_scale.bind("<Configure>", place)
        self.speed_label = tk.Label(parent, width=5, font=("monospace", 10))
        self.speed_label.pack(side=tk.LEFT)
        self.speed_scale.bind("<Double-Button-1>", self._speed_reset)
        self._speed_reset()

    def _speed_moved(self, value):
        self.set_speed(float(value))
        self.speed_label.config(text=f"{self.speed:.1f}x")

    def _speed_reset(self, _event=None):
        self.speed_scale.set(1.0)
        self._speed_moved(1.0)
        return "break"          # the scale would also move by the click

    def _load_button(self):
        """The tree has it."""

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        super()._sync()
        has = self.take is not None and any(c is not None for c in self.take.corrected)
        self.view.chk_corrected.config(state=tk.NORMAL if has else tk.DISABLED)
        self.picker.set_available(has)
        self.correction.set_state(
            self.take is not None and self.take.body_model is not None, not self.locked)

    def lock(self, locked: bool):
        """The Settings window is open or not: both must not store the parameters."""
        self.locked = locked
        self._sync()

    def set_selection(self, selection: dict):
        """Show the signals ticked on either tab."""
        self.picker.set_selection(selection)
        self._mark()
        self._show_numbers()

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def _arguments(self, path):
        self.correction.reset()      # what was tried counts for the take it was tried on
        body_model, hfov, reason, model_key = self.context(path)
        return model_key, body_model, hfov, reason

    def _opened(self):
        take = self.take
        self._speed_reset()
        self.files.select(take.path)
        self._show_poses()
        self.say(f"{take.path.name}   {len(take.times)} frames   poses: {take.source}"
                 + (f"   corrected: {take.corrected_reason}" if take.corrected_reason else ""))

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
            "lib.replay:correct", take.results, take.times, take.w, take.h, take.body_model,
            take.hfov, correction))
        if self.closed:
            return
        if corrected is None:
            self.say(f"Not corrected again   {self.worker.note}")
            return
        take.corrected = corrected
        self._show_poses()
        self.say(f"{take.path.name}   corrected again")
        self.go(self.index)

    def _show_poses(self):
        """The poses of the open take, in the plots, the numbers and the 3D view."""
        take = self.take
        self.history = signals.History()
        for t, original, fixed in zip(take.times, take.results, take.corrected):
            self.history.append(t, original, fixed)
        self.show_plots()
        original, corrected = None, None
        if take.unit == "m":
            blank = np.full((len(C.POINT_NAMES), 3), np.nan)
            seen = np.array([r.pos if r.found else blank for r in take.results], float)
            length = (kinematics.body_length(take.body_model) if take.body_model is not None
                      else kinematics.seen_length(seen))
            original = self._relative(seen, length)
            if take.body_model is not None:
                fixed = np.array([blank if c is None else c.pos for c in take.corrected], float)
                corrected = self._relative(fixed, length)
        self.body.set_take(take.times, original, corrected, take.corrected_reason)
        self._mark()
        self._show_numbers()
        self._sync()

    def show_plots(self):
        """Fill the plots window, while this tab is selected."""
        if self.take is None:
            self.plot.show_text("No video")
        else:
            self.plot.show_take(self.history, self.take.unit, self.take.path.stem,
                                self.take.times[self.index])

    @staticmethod
    def _relative(positions, length):
        return np.array([kinematics.body_relative(p, length) if np.isfinite(p).all() else p
                         for p in positions])

    def _mark(self):
        """The points of the ticked signals, for the trails."""
        marked = {}
        for key, entry in self.picker.selection.items():
            name = key.rpartition(".")[0]
            if name in C.POINT_NAMES:
                marked.setdefault(C.POINT_NAMES.index(name), entry["colour"])
        self.body.set_marked(marked.items())

    def _show_numbers(self):
        """jitter, at rest and range of the ticked signals."""
        lines = []
        if self.take is not None and self.picker.selection:
            head = " | ".join(f"{n:^23}" for n in ("jitter", "at rest", "range"))
            lines.append(f"{'':26}{head}")
            lines.append(f"{'':26}" + " | ".join(f"{'original':>11} {'corrected':>11}"
                                                 for _ in range(3)))
            tracks = {v: self.history.track(v) for v in signals.History.VERSIONS}
            for key in self.picker.selection:
                values = {v: signals.summary(key, tracks[v], self.take.unit) for v in tracks}
                cells = []
                for name in ("jitter", "rest", "range"):
                    cells.append(" ".join(
                        f"{'-':>11}" if not np.isfinite(values[v][name])
                        else f"{values[v][name]:>11.4g}" for v in tracks))
                lines.append(f"{signals.SIGNALS[key].label:<26.26}" + " | ".join(cells))
        self.numbers.config(state=tk.NORMAL)
        self.numbers.delete("1.0", tk.END)
        self.numbers.insert("1.0", "\n".join(lines))
        self.numbers.config(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def pause(self):
        if self.take is not None:
            self.plot.set_cursor(self.take.times[self.index])
        super().pause()

    def _at_end(self, now):
        """With Loop, start again once the last frame was shown for a frame's time."""
        times = self.take.times
        if not self.loop.get() or len(times) < 2:
            super()._at_end(now)
        elif now - times[-1] >= np.median(np.diff(times)):
            self._start = time.perf_counter() - times[0] / self.speed
            self._show(0)

    def _draw(self, img, index):
        draw_poses(img, self.take.results[index], self.take.corrected[index],
                   self.view.show_skeleton.get(), self.view.show_corrected.get())

    def _draw_text(self, img):
        if self.view.show_skeleton.get():
            put_label(img, [C.POSE_MODELS[self.take.model_key]])

    def _shown(self, index):
        self.body.show_frame(index)
        now = time.perf_counter()
        if not self.playing or now - self._cursor_at >= 1 / C.PLOT_CURSOR_FPS:
            self._cursor_at = now
            self.plot.set_cursor(self.take.times[index])

    def close(self):
        super().close()
        self.body.close()
