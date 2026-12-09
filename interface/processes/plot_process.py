"""
interface/processes/plot_process.py

The plots of a layout (lib/ui/layouts.py), without a window:

    SignalFigure  the matplotlib figure, for the Live and the Replay tab
    Pose          what it needs of a PoseResult
    cursor_at     where a cursor is at a time
    serve         draws it in a process of its own

A full redraw takes 50 to 100 ms, which would hold up the main window. So serve() is run
by lib.common.worker.spawn, and interface/components/playback.py (PlotWindow) talks to it. Nothing here may
import Tkinter or the pose models.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
# Figure and its canvas, without pyplot, so no global backend has to be selected.
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D

import constants as C
import settings
from lib.ui import layouts, plot_style, signals


class Pose(NamedTuple):
    """The part of a PoseResult that is plotted; light enough to send for every frame."""

    pos: np.ndarray
    score: np.ndarray
    state: np.ndarray | None
    found: bool = True
    dynamics: np.ndarray | None = None

    @classmethod
    def of(cls, res):
        """The Pose of a PoseResult, None without one."""
        if res is None or not res.found:
            return None
        return cls(res.pos, res.score, res.state, dynamics=res.dynamics)


class Drawn(NamedTuple):
    """A line of the figure."""

    curve: layouts.Curve
    version: str
    line: Line2D


@lru_cache
def usable_font(family: str) -> str:
    """The family, or the one at the start if it is not there or has no letters and numbers."""
    try:
        path = font_manager.findfont(family, fallback_to_default=False)
        font = FT2Font(path)
        for letter in "a0":
            if not font.get_char_index(ord(letter)):
                return C.PLOT_STYLE["family"]
            font.load_char(ord(letter))      # fails for fonts made of pictures
    except (ValueError, RuntimeError, OSError):
        return C.PLOT_STYLE["family"]
    return family


class SignalFigure:
    """
    The plots of a lib.ui.layouts.Layout. The frames' poses are kept, and the curves are made
    of them in update(), so a new curve also shows what went before.
    """

    def __init__(self):
        self.fig = Figure(figsize=C.PLOT_FIGSIZE_IN, dpi=C.PLOT_DPI)
        self.layout = layouts.Layout(1, 1, ())
        self.style = plot_style.Style()
        self.axes = []        # (Plot, {"left" or "right": its Axes}); the first holds x
        self.lines = []       # Drawn
        self.span = None      # (first, last) time of a whole take, None: a rolling window
        self.names = None     # version -> name in the legends, None: the usual ones
        self.mass = None      # Live: History.mass_kg of the poses kept
        self.clear(0.0, "m")

    def show_take(self, history, unit: str):
        """Show a whole take: its poses as a lib.ui.signals.History, from t = 0."""
        self.clear(0.0, unit)
        self.history = history
        self.span = (float(history.t[0]), float(history.t[-1]))

    def clear(self, t_origin: float, unit: str):
        """Drop all samples; times are shown relative to t_origin, positions in unit."""
        self.t_origin, self.unit = t_origin, unit
        self.span = None
        self.history = signals.History(self.mass)
        for drawn in self.lines:
            drawn.line.set_data([], [])
        self._set_labels()

    def set_mass(self, mass_kg: float | None):
        """Live: forces and torques with this mass, None: per kg."""
        self.mass = self.history.mass_kg = mass_kg
        self._set_labels()

    def set_names(self, names: dict | None):
        """The names of the versions in the legends; None: none for the original."""
        self.names = names
        self.set_layout(self.layout)

    def set_style(self, style: plot_style.Style):
        self.style = style
        self.set_layout(self.layout)

    def _pt(self, pixels: float) -> float:
        """Matplotlib's unit of text sizes."""
        return pixels * 72 / self.fig.dpi

    def set_layout(self, layout: layouts.Layout):
        """Make the subplots and lines of the plots."""
        self.layout = layout
        style = self.style
        font = usable_font(style.family)
        self.fig.clear()
        self.fig.set_facecolor(style.background)
        self.axes, self.lines = [], []
        for plot in layout.plots:
            base = self.fig.add_axes([0, 0, 1, 1], label=str(len(self.axes)))
            sides = {"left": base}
            used = {curve.axis for curve in plot.curves}
            if "right" in used:
                # Alone it needs no twin, only its labels on the other side.
                sides["right"] = base.twinx() if "left" in used else base
                if "left" not in used:
                    del sides["left"]
                    base.yaxis.tick_right()
                    base.yaxis.set_label_position("right")
            self.axes.append((plot, sides))
            base.set_title(plot.title, parse_math=False, color=style.text_colour, family=font,
                           weight="bold" if style.bold_titles else "normal")
            if style.grid:
                base.grid(True, alpha=style.grid_strength)
            else:
                base.grid(False)
            base.set_facecolor(style.background)
            for ax in sides.values():
                ax.tick_params(labelsize=self._pt(style.tick_px), labelfontfamily=font,
                               colors=style.text_colour)
                for label in (ax.xaxis.label, ax.yaxis.label):
                    label.set(color=style.text_colour, family=font)
                for spine in ax.spines.values():
                    spine.set(visible=style.frame, color=style.text_colour)
            for curve in plot.curves:
                self._add_lines(sides[curve.axis], curve)
            self._add_legend(plot, sides, font)
        self._set_labels()

    def _add_legend(self, plot, sides, font):
        style = self.style
        drawn = [d for d in self.lines if d.line.axes in sides.values()]
        if not plot.legend or not drawn:
            return
        if style.legend_per_curve:      # by the last of its lines, in the full colour
            handles = [d.line for d in {id(d.curve): d for d in drawn}.values()]
            names = [signals.SIGNALS[d.curve.y].label
                     for d in {id(d.curve): d for d in drawn}.values()]
        else:
            handles = [d.line for d in drawn]
            names = [line.get_label() for line in handles]
        # On the last axes, else their lines would cover it.
        list(sides.values())[-1].legend(
            handles, names, loc=style.legend_place, framealpha=style.legend_opacity,
            prop={"family": font, "size": self._pt(style.legend_px)},
            labelcolor=style.text_colour, facecolor=style.background,
            edgecolor=style.text_colour)

    def _add_lines(self, ax, curve):
        full, behind = (np.array(to_rgb(c)) for c in (curve.colour, self.style.background))
        tint = tuple(full + (behind - full) * C.PLOT_ORIGINAL_TINT)
        width = self.style.line_width
        looks = {"original": (tint, width, 2, ""),
                 "corrected": (curve.colour, width, 3, " corrected")}
        for version in layouts.versions(curve):
            colour, width, z, note = looks[version]
            if self.names is not None:
                note = f" {self.names[version]}"
            line = ax.plot([], [], color=colour, lw=width, zorder=z,
                           label=signals.SIGNALS[curve.y].label + note)[0]
            self.lines.append(Drawn(curve, version, line))

    def _set_labels(self):
        for plot, sides in self.axes:
            for side, ax in sides.items():
                ax.set_ylabel(signals.axis_label(
                    [c.y for c in plot.curves if c.axis == side], self.unit,
                    self.history.mass_kg is not None))
            x = list(dict.fromkeys(c.x for c in plot.curves))
            base = next(iter(sides.values()))
            if plot.over_time:
                base.set_xlabel("t (s)")
            else:
                # One signal by its name, of several what they are.
                text = signals.axis_label(x, self.unit, self.history.mass_kg is not None)
                if len(x) == 1:
                    text = f"{signals.SIGNALS[x[0]].label}: {text}"
                base.set_xlabel(text)
        self._arrange()      # what they need depends on their texts

    def add(self, t_now: float, original, corrected, rolling: bool):
        """Keep the poses of a frame (PoseResults; corrected may be None)."""
        self.history.append(t_now - self.t_origin, original, corrected)
        if rolling:
            # Drop frames older than the plot window needs.
            self.history.drop_before(t_now - self.t_origin - C.PLOT_WINDOW_S
                                     - signals.margin_s())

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
        values = {}      # several curves can be of one signal

        def value(key, version):
            if (key, version) not in values:
                track = tracks[version]
                whole = (track.t if key == layouts.TIME
                         else signals.curve(key, track, self.unit))
                values[key, version] = whole[track.t >= x0]
            return values[key, version]

        for drawn in self.lines:
            drawn.line.set_data(value(drawn.curve.x, drawn.version),
                                value(drawn.curve.y, drawn.version))
        for plot, sides in self.axes:
            for ax in sides.values():
                ax.relim()
                ax.autoscale_view(scalex=not plot.over_time)
            if plot.over_time:
                next(iter(sides.values())).set_xlim(x0, max(x1, x0 + 1e-3))

    def resize(self, w: int, h: int):
        """In pixels."""
        self.fig.set_size_inches(w / self.fig.dpi, h / self.fig.dpi)
        self._arrange()

    def _arrange(self):
        """Put the subplots in their cells, with margins for the texts, in pixels."""
        style, pad = self.style, C.PLOT_PAD_PX
        w, h = self.fig.get_size_inches() * self.fig.dpi
        wide, high = w / self.layout.columns, h / self.layout.rows      # of a cell
        # The same for all, so that plots below each other line up.
        beside = (C.PLOT_NUMBER_LETTERS * C.PLOT_LETTER_WIDTH * style.tick_px
                  + C.PLOT_LINE_HEIGHT * style.label_px + 2 * pad)
        sides_used = {side for _, sides in self.axes for side in sides}
        # Without an axis there, half of the last number of the x axis is.
        alone = C.PLOT_NUMBER_LETTERS / 2 * C.PLOT_LETTER_WIDTH * style.tick_px + pad
        left = beside if "left" in sides_used else alone
        right = beside if "right" in sides_used else alone
        below = C.PLOT_LINE_HEIGHT * (style.tick_px + style.label_px) + 2 * pad
        above = C.PLOT_BUTTONS_PX + C.PLOT_LINE_HEIGHT * style.title_px + pad
        for plot, sides in self.axes:
            bottom = h - (plot.row - 1 + plot.height) * high
            width = max(plot.width * wide - left - right, 10)
            height = max(plot.height * high - below - above, 10)
            for ax in sides.values():
                ax.set_position([((plot.column - 1) * wide + left) / w, (bottom + below) / h,
                                 width / w, height / h])
                # The label's inner edge, in a fixed place whatever the numbers are.
                away = (beside - pad - C.PLOT_LINE_HEIGHT * style.label_px) / width
                ax.yaxis.set_label_coords(1 + away if ax is sides.get("right") else -away, 0.5)
            base = next(iter(sides.values()))
            self._fit(base.title, style.title_px, plot.width * wide - 2 * pad)
            # The title is centred on its plot, not on the cell.
            base.title.set_x(((plot.width * wide) / 2 - left) / width)
            self._fit(base.xaxis.label, style.label_px,
                      min(width + 2 * min(left, right), plot.width * wide) - 2 * pad)
            room = 2 * min(height / 2 + below, height / 2 + above - C.PLOT_BUTTONS_PX) - 2 * pad
            for ax in sides.values():
                self._fit(ax.yaxis.label, style.label_px, room)

    def _fit(self, text, pixels: float, room: float):
        """Make a text as large as it should be, or as fits in the room."""
        letters = max(len(text.get_text()), 1)
        text.set_fontsize(self._pt(max(min(pixels, room / letters / C.PLOT_LETTER_WIDTH),
                                       C.PLOT_TEXT_MIN_PX)))

    def marks(self) -> list:
        """
        Where the cursors of a whole take go, in pixels of the last drawing:
        ("line", (left, top, right, bottom)) of every plot over time, and
        ("dot", (frames, 2) float32, NaN without a value, colour) of every other line.
        """
        if self.span is None:
            return []
        height = self.fig.bbox.height
        out = []
        for plot, sides in self.axes:
            if plot.over_time:
                b = next(iter(sides.values())).bbox
                out.append(("line", (b.x0, height - b.y1, b.x1, height - b.y0)))
        for drawn in self.lines:
            if drawn.curve.x != layouts.TIME:
                data = np.column_stack(drawn.line.get_data()).astype(float)
                data[~np.isfinite(data).all(axis=1)] = np.nan
                path = drawn.line.axes.transData.transform(data)
                path[:, 1] = height - path[:, 1]
                out.append(("dot", path.astype(np.float32), drawn.curve.colour))
        return out


def cursor_at(mark, times, t: float):
    """
    Where a cursor of SignalFigure.marks() is at time t, times being the frames': (x, top,
    bottom) of a line, (x, y) of a dot or None where there is no value.
    """
    kind, where, *_ = mark
    if kind == "line":
        first, last = float(times[0]), float(times[-1])
        left, top, right, bottom = where
        return left + (t - first) / max(last - first, 1e-3) * (right - left), top, bottom
    x, y = where[max(0, int(np.searchsorted(times, t, side="right")) - 1)].tolist()
    return (x, y) if x == x and y == y else None      # NaN is not itself


def serve(conn):
    """
    Draw the figure for the process at the other end. It sends lists of (method name,
    arguments), of a SignalFigure or "settings" with a settings.snapshot(), and gets
    back (width, height), SignalFigure.marks() and the times of a whole take's frames (None
    otherwise), and then the image as RGB bytes; or a text: what went wrong.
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
            times = None if figure.span is None else figure.history.t.copy()
            reply = (image.shape[1], image.shape[0]), figure.marks(), times
        except Exception as err:     # told, so that the window can show it
            conn.send(str(err) or type(err).__name__)
            return
        conn.send(reply)
        conn.send_bytes(image.tobytes())
