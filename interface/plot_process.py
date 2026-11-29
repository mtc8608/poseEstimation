"""
interface/plot_process.py

The plots of the ticked signals, without a window:

    SignalFigure  the matplotlib figure, on the Live and the Replay tab
    Pose          what it needs of a PoseResult
    serve         draws the Live tab's figure in a process of its own

A full redraw takes 50 to 100 ms, which would hold up the Live tab. So serve() is run by
lib.worker.spawn, and interface/playback.py (LivePlot) talks to it. Nothing here may
import Tkinter or the pose models.
"""

from typing import NamedTuple

import numpy as np
# Figure and its canvas, without pyplot, so no global backend has to be selected.
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

import constants as C
import settings
from lib import signals


class Pose(NamedTuple):
    """The part of a PoseResult that is plotted; light enough to send for every frame."""

    pos: np.ndarray
    score: np.ndarray
    state: np.ndarray | None
    found: bool = True

    @classmethod
    def of(cls, res):
        """The Pose of a PoseResult, None without one."""
        if res is None or not res.found:
            return None
        return cls(res.pos, res.score, res.state)


class SignalFigure:
    """
    The ticked signals over time, one subplot per quantity that has any. The frames'
    poses are kept, and the curves are made of them in update(), so a signal that is
    ticked late also shows what went before.
    """

    def __init__(self):
        self.fig = Figure(figsize=C.PLOT_FIGSIZE_IN, dpi=C.PLOT_DPI)
        self.axes = {}        # quantity -> its subplot
        self.lines = {}       # (signal id, version) -> Line2D
        self.selection = {}   # as SignalPicker's
        self.span = None      # (first, last) time of a whole take, None: a rolling window
        self.clear(0.0, "m")

    def clear(self, t_origin: float, unit: str):
        """Drop all samples; times are shown relative to t_origin, positions in unit."""
        self.t_origin, self.unit = t_origin, unit
        self.span = None
        self.history = signals.History()
        for line in self.lines.values():
            line.set_data([], [])
        self._set_titles()

    def set_selection(self, selection: dict):
        """Make the subplots and lines of the ticked signals."""
        self.selection = selection
        ticked = {signals.SIGNALS[key].quantity for key in selection}
        quantities = [q for q in C.SIGNAL_QUANTITIES if q in ticked]
        if quantities != list(self.axes) or not quantities:
            self.fig.clear()
            self.axes = {}
            if quantities:
                axes = self.fig.subplots(1, len(quantities), squeeze=False)[0]
                self.axes = dict(zip(quantities, axes))
                self.fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, top=0.88,
                                         wspace=0.3)
            else:
                self.fig.text(0.5, 0.5, "Tick signals to plot them", ha="center",
                              va="center", fontsize=10)
        for ax in self.axes.values():
            ax.clear()
            ax.tick_params(labelsize=7)
            ax.set_xlabel("t (s)", fontsize=8)
            ax.grid(True, alpha=0.3)
        self.lines = {}
        for key, entry in selection.items():
            signal = signals.SIGNALS[key]
            full = np.array(to_rgb(entry["colour"]))
            tint = tuple(full + (1 - full) * C.PLOT_ORIGINAL_TINT)
            for version, colour, scale, z, note in (
                    ("original", tint, 1.0, 2, ""),
                    ("corrected", entry["colour"], C.CORRECTED_SCALE, 3, " corrected")):
                if entry[version] and (version == "corrected" or signal.has_original):
                    self.lines[key, version] = self.axes[signal.quantity].plot(
                        [], [], color=colour, lw=C.PLOT_LINE_WIDTH_PT * scale, zorder=z,
                        label=signal.label + note)[0]
        for ax in self.axes.values():
            if ax.get_lines():
                ax.legend(loc="upper left", fontsize=7, framealpha=0.5)
        self._set_titles()

    def _set_titles(self):
        unit, flat = self.unit, self.unit != "m"
        titles = {"x": f"x ({unit})", "y": f"y ({unit}, down)",
                  "z": "z (none in 2D)" if flat else "z (m)", "speed": f"speed ({unit}/s)",
                  "angle": "angle (°, 2D)" if flat else "angle (°)",
                  "state": "model joint angle (°)"}
        for quantity, ax in self.axes.items():
            ax.set_title(titles[quantity], fontsize=9)

    def add(self, t_now: float, original, corrected, rolling: bool):
        """Keep the poses of a frame (PoseResults; corrected may be None)."""
        self.history.append(t_now - self.t_origin, original, corrected)
        if rolling:
            # Drop frames older than the plot window needs.
            self.history.drop_before(t_now - self.t_origin - C.PLOT_WINDOW_S
                                     - signals.margin_s())

    @property
    def has_corrected(self) -> bool:
        return self.history.has_corrected

    def update(self):
        """Put the curves of the poses so far into the figure; it is not drawn yet."""
        times = self.history.t
        if not len(times):
            return
        if self.span is not None:
            x0, x1 = self.span
        else:
            # Fixed-width window; before it fills, the data starts at the left edge.
            x1 = max(times[-1], times[0] + C.PLOT_WINDOW_S)
            x0 = x1 - C.PLOT_WINDOW_S
        tracks = {v: self.history.track(v, x0 - signals.margin_s())
                  for v in signals.History.VERSIONS}
        for (key, version), line in self.lines.items():
            track = tracks[version]
            shown = track.t >= x0
            line.set_data(track.t[shown], signals.curve(key, track, self.unit)[shown])
        for ax in self.axes.values():
            ax.relim()
            ax.autoscale_view(scalex=False)
            ax.set_xlim(x0, max(x1, x0 + 1e-3))

    def resize(self, w: int, h: int):
        """In pixels."""
        self.fig.set_size_inches(w / self.fig.dpi, h / self.fig.dpi)


def serve(conn):
    """
    Draw the figure for the process at the other end. It sends lists of (method name,
    arguments), of a SignalFigure or "settings" with a settings.snapshot(), and gets
    back (width, height) and the image as RGB bytes, or a text: what went wrong.
    """
    figure = SignalFigure()
    canvas = FigureCanvasAgg(figure.fig)
    while True:
        commands = conn.recv()
        try:
            for name, args in commands:
                if name == "settings":
                    settings.apply(*args)
                else:
                    getattr(figure, name)(*args)
            figure.update()
            canvas.draw()
            image = np.asarray(canvas.buffer_rgba())[:, :, :3]
        except Exception as err:     # told, so that the window can show it
            conn.send(str(err) or type(err).__name__)
            return
        conn.send((image.shape[1], image.shape[0]))
        conn.send_bytes(image.tobytes())
