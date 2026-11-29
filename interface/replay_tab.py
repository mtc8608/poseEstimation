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
from its raw CSV, or else the model selected on the Live tab is run on it, and they are
corrected together, which the Live tab cannot do. That is done in another process
(worker, a lib.worker.Worker). So the corrected curves of a take can
differ from those seen live. Then any frame can be shown at once. Playing follows the
take's own time and skips frames when the display cannot keep up. The video is not
mirrored. The 3D bodies (interface/body_view.py) are the original and the corrected pose at
the frame shown, each seen from its own torso.

The Correction panel (interface/correction_panel.py) holds the parameters of the
correction; Reanalyze corrects the poses of the open take again with them. Opening a
take goes back to the saved ones.
"""

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import constants as C
from lib import kinematics, signals
from lib.utils import draw_skeleton, put_label
from interface.body_view import BodyView
from interface.correction_panel import CorrectionPanel
from interface.playback import SignalPlot
from interface.signal_picker import SignalPicker
from interface.subjects_tab import ProgressWindow


class ReplayTab:
    """
    context(path) gives (kinematic_model block or None, field of view, reason why none,
    key of the model to run) for a video. on_signals(selection) is called when the ticks
    of this tab's picker change; selection holds the ones to start with. on_save(values)
    stores parameters of the correction, by field key, and returns a text if it cannot.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, on_save):
        self.worker = worker      # lib.worker.Worker
        self.context = context
        self.take = None          # ReplayTake, or None before the first
        self.index = 0            # frame shown
        self.playing = False
        self.closed = False
        self._job = None          # scheduled _tick
        self._start = None        # perf_counter time of the take's t = 0 while playing
        self._cursor_at = 0.0     # perf_counter time the cursor was last moved
        self.locked = False       # the Settings window is open
        self._steps = None        # generator of a job that is running
        self._window = None       # and its ProgressWindow
        self._photo = None        # keeps the image shown alive

        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        controls = tk.Frame(self.frame)
        controls.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.btn_load = tk.Button(controls, text="Load", width=14, command=self.load_file)
        self.btn_load.pack(side=tk.LEFT, padx=pad)
        self.transport = []       # the buttons that need a take
        for text, command in (("|<", lambda: self.go(0)), ("<", lambda: self.step(-1)),
                              ("Play", self.toggle_play), (">", lambda: self.step(1)),
                              (">|", lambda: self.go(len(self.take.times) - 1))):
            button = tk.Button(controls, text=text, width=6 if text == "Play" else 3,
                               command=command)
            button.pack(side=tk.LEFT)
            self.transport.append(button)
            if text == "Play":
                self.btn_play = button
        self.time_label = tk.Label(controls, width=18, font=("monospace", 10))
        self.time_label.pack(side=tk.RIGHT, padx=pad)
        self.slider = tk.Scale(controls, orient=tk.HORIZONTAL, showvalue=False, from_=0, to=0,
                               command=self._slid)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=pad)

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
        self.video = tk.Label(middle, text="No video", bg="black", fg="white",
                              width=80, height=24)
        self.video.pack(side=tk.LEFT, anchor="n")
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
        self.status = tk.Label(self.frame, anchor="w", font=("monospace", 10))
        self.status.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(0, pad))
        self._sync()

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        for button in self.transport:
            button.config(state=tk.NORMAL if self.take else tk.DISABLED)
        self.slider.config(state=tk.NORMAL if self.take else tk.DISABLED)
        self.btn_play.config(text="Pause" if self.playing else "Play")
        has = self.take is not None and any(c is not None for c in self.take.corrected)
        self.chk_corrected.config(state=tk.NORMAL if has else tk.DISABLED)
        self.picker.set_available(has)
        self.correction.set_state(
            self.take is not None and self.take.body_model is not None, not self.locked)

    def lock(self, locked: bool):
        """The Settings window is open or not: both must not store the parameters."""
        self.locked = locked
        self._sync()

    def say(self, text: str):
        self.status.config(text=text)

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
    def load_file(self):
        """Pick a video and open it; cancelling the dialog changes nothing."""
        self.pause()
        path = filedialog.askopenfilename(
            parent=self.frame, title="Load video", initialdir=C.RECORDINGS_DIR,
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*")])
        if path:
            self.open(Path(path))

    def open(self, path: Path):
        """Open a video in a progress window; if it fails the old one stays."""
        if self._steps is not None or self.closed:
            return
        self.pause()
        self.correction.reset()      # what was tried counts for the take it was tried on
        body_model, hfov, reason, model_key = self.context(path)
        take = self._run(f"Opening {path.name}", "lib.replay:open_take",
                         path, model_key, body_model, hfov, reason)
        if take is None:
            if not self.closed:
                self.say(f"Not opened: {path.name}   {self.worker.note}")
            return
        if self.closed:
            take.close()
            return
        if self.take is not None:
            self.take.close()
        self.take, self.index = take, 0
        self.slider.config(to=len(take.times) - 1, state=tk.NORMAL)
        self._show_poses()
        self.say(f"{path.name}   {len(take.times)} frames   poses: {take.source}"
                 + (f"   corrected: {take.corrected_reason}" if take.corrected_reason else ""))
        self.go(0)

    def reanalyze(self):
        """Correct the poses of the open take again with the parameters of the panel."""
        take = self.take
        if self._steps is not None or self.closed or take is None or take.body_model is None:
            return
        correction = self.correction.correction()
        if correction is None:       # a value is wrong, and marked
            return
        self.pause()
        corrected = self._run("Correcting", "lib.replay:correct", take.results, take.times,
                              take.w, take.h, take.body_model, take.hfov, correction)
        if self.closed:
            return
        if corrected is None:
            self.say(f"Not corrected again   {self.worker.note}")
            return
        take.corrected = corrected
        self._show_poses()
        self.say(f"{take.path.name}   corrected again")
        self.go(self.index)

    def _run(self, title, target, *args):
        """The result of a job of the worker, None if it failed or was cancelled."""
        result = []

        def steps():
            result.append((yield from self.worker.run(target, *args)))
        self._steps, self._window = steps(), None
        try:
            ProgressWindow(self.frame, title, self._steps, self._set_window)
        except tk.TclError:
            if not self.closed:      # the program is not being closed
                raise
        finally:
            self._steps.close()
            self._steps = self._window = None
        return result[0] if result else None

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

    def _set_window(self, window):
        self._window = window

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.take is not None:
            if self.index >= len(self.take.times) - 1:
                self.go(0)
            self.playing = True
            self._start = time.perf_counter() - self.take.times[self.index]
            self._sync()
            self._tick()

    def pause(self):
        self.playing = False
        if self._job is not None:
            self.frame.after_cancel(self._job)
            self._job = None
        if self.take is not None:
            self.plot.set_cursor(self.take.times[self.index])
        self._sync()

    def _tick(self):
        """Show the frame that is due."""
        self._job = None
        times = self.take.times
        now = time.perf_counter() - self._start
        due = max(0, int(np.searchsorted(times, now, side="right")) - 1)
        if due != self.index:
            self._show(due)
        if self.playing and due >= len(times) - 1:
            self.pause()
        elif self.playing:       # _show pauses when a frame cannot be read
            self._job = self.frame.after(C.UI_TICK_MS, self._tick)

    def go(self, index: int):
        """Stop playing and show a frame, the nearest one there is."""
        if self.take is None:
            return
        self.pause()
        self._show(min(max(index, 0), len(self.take.times) - 1))

    def step(self, frames: int):
        self.go(self.index + frames)

    def _slid(self, value):
        # Also called when the slider is set from here.
        if self.take is not None and int(float(value)) != self.index:
            self.go(int(float(value)))

    def refresh(self):
        if self.take is not None:
            self._show(self.index)

    # ------------------------------------------------------------------
    # Showing
    # ------------------------------------------------------------------
    def _show(self, index: int):
        take = self.take
        try:
            img = take.reader.frame(index).copy()
        except ValueError as err:
            self.playing = False
            self._sync()
            self.say(str(err))
            return
        self.index = index
        if self.show_skeleton.get():
            draw_skeleton(img, take.results[index], C.POINT_NAMES, C.POINT_EDGES)
        corrected = take.corrected[index]
        if corrected is not None and self.show_corrected.get():
            draw_skeleton(img, corrected, C.POINT_NAMES, C.POINT_EDGES, C.COLOUR_CORRECTED,
                          C.CORRECTED_SCALE)
        scale = min(1.0, C.REPLAY_VIDEO_SIZE[0] / take.w, C.REPLAY_VIDEO_SIZE[1] / take.h)
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.show_skeleton.get():
            put_label(img, [C.POSE_MODELS[take.model_key]])
        self._photo = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.video.config(image=self._photo, text="", width=0, height=0)
        self.body.show_frame(index)
        self.slider.set(index)
        self.time_label.config(text=f"{take.times[index]:6.2f} / {take.times[-1]:.2f} s")
        now = time.perf_counter()
        if not self.playing or now - self._cursor_at >= 1 / C.PLOT_CURSOR_FPS:
            self._cursor_at = now
            self.plot.set_cursor(take.times[index])

    def close(self):
        """The program is being closed."""
        self.closed = True
        self.pause()
        if self._steps is not None:
            self._steps.close()
        self.body.close()
        if self.take is not None:
            self.take.close()
