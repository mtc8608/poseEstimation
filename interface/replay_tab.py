"""
interface/replay_tab.py

The Replay tab of interface/user_interface.py:

    +-----------------------------------------------------------+
    |  [Load]  [|<] [<] [Play] [>] [>|]  ----o------  3.2 / 11 s |  controls
    |  [x] Show skeleton   [ ] Show corrected                    |
    +--------------------+------------------+-------------------+
    |  video             |  3D bodies and   |  signal picker or |
    |                    |  their controls  |  correction       |
    +--------------------+------------------+-------------------+
    |  plots of the ticked signals over the whole take, with a   |  plots
    |  cursor at the frame shown                                 |
    +-----------------------------------------------------------+
    |  numbers of the ticked signals, original and corrected     |
    +-----------------------------------------------------------+

A video is opened whole before it can be played (lib.replay.open_take): its poses come
from its raw CSV, or else the model selected in the top bar is run on it, and they are
corrected together, which the Live tab cannot do. That is done in another process
(worker, a lib.worker.Worker). So the corrected curves of a take can
differ from those seen live. Opening and playing are those of interface/video_tab.py. The 3D bodies (interface/body_view.py) are the original and the corrected pose at
the frame shown, each seen from its own torso.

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
from interface.playback import SignalPlot
from interface.signal_picker import SignalPicker
from interface.video_tab import VideoTab


class ReplayTab(VideoTab):
    """
    context(path) gives (kinematic_model block or None, field of view, reason why none,
    key of the model to run) for a video. on_signals(selection) is called when the ticks
    of this tab's picker change; selection holds the ones to start with. on_save(values)
    stores parameters of the correction, by field key, and returns a text if it cannot.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, on_save):
        super().__init__(parent, worker)
        self.context = context
        self._cursor_at = 0.0     # perf_counter time the cursor was last moved
        self.locked = False       # the Settings window is open

        pad = C.UI_PADDING
        self.timeline.canvas.pack(in_=self.controls, side=tk.LEFT, fill=tk.X, expand=True,
                                  padx=pad)
        shows = tk.Frame(self.frame)
        shows.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.show_skeleton = tk.BooleanVar(self.frame, value=True)
        tk.Checkbutton(shows, text="Show skeleton", variable=self.show_skeleton,
                       command=self.refresh).pack(side=tk.LEFT, padx=pad)
        self.show_corrected = tk.BooleanVar(self.frame, value=False)
        self.chk_corrected = tk.Checkbutton(shows, text="Show corrected",
                                            variable=self.show_corrected, command=self.refresh)
        self.chk_corrected.pack(side=tk.LEFT, padx=pad)

        middle = tk.Frame(self.frame)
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

        self.plot = SignalPlot(self.frame)
        self.plot.set_selection(self.picker.selection)
        self.plot.widget.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.numbers = tk.Text(self.frame, height=C.REPLAY_NUMBERS_ROWS,
                               font=("monospace", 10), state=tk.DISABLED, wrap=tk.NONE)
        self.numbers.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self._status_label()
        self._sync()

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        super()._sync()
        has = self.take is not None and any(c is not None for c in self.take.corrected)
        self.chk_corrected.config(state=tk.NORMAL if has else tk.DISABLED)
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
        self.plot.set_selection(selection)
        self.plot.redraw()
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
        self.plot.show_take(take.times, take.results, take.corrected, take.unit)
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
            tracks = {v: self.plot.history.track(v) for v in signals.History.VERSIONS}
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

    def _draw(self, img, index):
        draw_poses(img, self.take.results[index], self.take.corrected[index],
                   self.show_skeleton.get(), self.show_corrected.get())

    def _draw_text(self, img):
        if self.show_skeleton.get():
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
