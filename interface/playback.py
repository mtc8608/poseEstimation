"""
interface/playback.py

SignalPlot: the plots of the ticked signals over time, on the Live and the Replay tab of
interface/user_interface.py. Live they scroll; a whole take has a cursor instead.
"""

import numpy as np
# Figure + FigureCanvasTkAgg embeds matplotlib in Tk without pyplot, so no
# global backend has to be selected.
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

import constants as C
from lib import signals


class SignalPlot:
    """
    The ticked signals over time, one subplot per quantity that has any. The frames'
    poses are kept, and the curves are made of them in redraw(), so a signal that is
    ticked late also shows what went before.
    """

    def __init__(self, parent):
        self.fig = Figure(figsize=C.PLOT_FIGSIZE_IN, dpi=C.PLOT_DPI)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.axes = {}        # quantity -> its subplot
        self.lines = {}       # (signal id, version) -> Line2D
        self.selection = {}   # as SignalPicker's
        self.cursors = []     # vertical lines at cursor_t, only with a whole take
        self.cursor_t = None
        self.span = None      # (first, last) time of a whole take, None: a rolling window
        self._background = None    # what is under the cursors, None before a full draw
        self.canvas.mpl_connect("draw_event", self._on_draw)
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
        self._make_cursors()
        self._set_titles()

    def show_take(self, times, results, corrected, unit: str):
        """Show a whole take: times in seconds, original and corrected poses."""
        self.clear(0.0, unit)
        for t, original, fixed in zip(times, results, corrected):
            self.history.append(t, original, fixed)
        self.span = (float(times[0]), float(times[-1]))
        self.cursor_t = self.span[0]
        self._make_cursors()
        self.redraw()

    def set_cursor(self, t: float):
        """Put the vertical line of a whole take at a time; the rest is not redrawn."""
        self.cursor_t = t
        for line in self.cursors:
            line.set_xdata([t, t])
        if self._background is not None:
            self.canvas.restore_region(self._background)
            self._draw_cursors()
            self.canvas.blit(self.fig.bbox)

    def _make_cursors(self):
        for line in self.cursors:
            if line.axes is not None:
                line.remove()
        self._background = None
        # animated: left out of a full draw, which makes the background.
        self.cursors = [ax.axvline(self.cursor_t, color=C.PLOT_CURSOR_COLOUR, lw=1,
                                   animated=True)
                        for ax in self.axes.values()] if self.span is not None else []

    def _draw_cursors(self):
        for line in self.cursors:
            line.axes.draw_artist(line)

    def _on_draw(self, _event):
        if self.span is not None:
            self._background = self.canvas.copy_from_bbox(self.fig.bbox)
            self._draw_cursors()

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

    def redraw(self):
        times = self.history.t
        if len(times):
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
                line.set_data(track.t[shown],
                              signals.curve(key, track, self.unit)[shown])
            for ax in self.axes.values():
                ax.relim()
                ax.autoscale_view(scalex=False)
                ax.set_xlim(x0, max(x1, x0 + 1e-3))
        self._background = None
        self.canvas.draw_idle()
