"""
interface/playback.py

The plots of the ticked signals (SignalFigure of interface/plot_process.py) on the tabs of
interface/user_interface.py:

    SignalPlot  on Replay: a whole take with a cursor, drawn in this process
    LivePlot    on Live: scrolls, drawn in a process of its own
"""

import tkinter as tk

# FigureCanvasTkAgg embeds matplotlib in Tk without pyplot, so no global backend has to
# be selected.
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

import constants as C
import settings
from lib import worker
from interface.plot_process import Pose, SignalFigure


class SignalPlot(SignalFigure):
    """The plots of a whole take, with a cursor."""

    def __init__(self, parent):
        self.cursors = []     # vertical lines at cursor_t, only with a whole take
        self.cursor_t = None
        self._background = None    # what is under the cursors, None before a full draw
        super().__init__()
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.canvas.mpl_connect("draw_event", self._on_draw)

    def set_selection(self, selection: dict):
        super().set_selection(selection)
        self._make_cursors()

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

    def redraw(self):
        self.update()
        self._background = None
        self.canvas.draw_idle()


class LivePlot:
    """
    The scrolling plots. The figure is in another process, so nothing here waits for a
    drawing: what is to be done is collected, and sent when the one before is drawn. If
    that process ends, the plot says why and the next clear() starts another.
    """

    def __init__(self, parent):
        w, h = (round(inches * C.PLOT_DPI) for inches in C.PLOT_FIGSIZE_IN)
        # Of a fixed height, whatever is in it; the width follows the window.
        self.widget = tk.Frame(parent, width=w, height=h)
        self.widget.pack_propagate(False)
        self.label = tk.Label(self.widget, bd=0, bg="white", wraplength=w - 20)
        self.label.pack(fill=tk.BOTH, expand=True)
        self.widget.bind("<Configure>", self._resized)

        self.process = self._conn = None
        self.image = None          # last one drawn
        self.reason = ""           # why there are no plots
        self.selection = {}
        self.has_corrected = False
        self._photo = None
        self._size = (w, h)
        self._commands = []        # not sent yet
        self._wanted = False       # a drawing is asked for
        self._busy = False         # one is being made
        self._job = None           # scheduled _poll
        self.clear(0.0, "m")

    @property
    def idle(self) -> bool:
        return not self._wanted and not self._busy

    # ------------------------------------------------------------------
    # What is shown
    # ------------------------------------------------------------------
    def clear(self, t_origin: float, unit: str):
        """As SignalFigure.clear; also makes a fresh start after a failure."""
        self.t_origin, self.unit = t_origin, unit
        self.has_corrected = False
        if self.process is None:
            try:
                self.process, self._conn = worker.spawn("interface.plot_process:serve")
            except OSError as err:
                self._failed(str(err))
                return
            self.reason = ""
            self.label.config(text="")
            self._commands = [("set_selection", (self.selection,)),
                              ("resize", self._size)]
        self._command("clear", t_origin, unit)

    def set_selection(self, selection: dict):
        self.selection = selection
        self._command("set_selection", selection)

    def add(self, t_now: float, original, corrected, rolling: bool):
        """Keep the poses of a frame (PoseResults; corrected may be None)."""
        original, corrected = Pose.of(original), Pose.of(corrected)
        self.has_corrected = self.has_corrected or corrected is not None
        self._command("add", t_now, original, corrected, rolling)

    def settings_changed(self):
        self._command("settings", settings.snapshot())

    def redraw(self):
        """Show what there is, as soon as it can be drawn."""
        if self.process is not None:
            self._wanted = True
            self._poll()

    def _resized(self, event):
        self._size = (max(event.width, 1), max(event.height, 1))
        self.label.config(wraplength=max(event.width - 20, 1))
        self._command("resize", *self._size)
        if self.image is not None and self.image.size != self._size:
            self.redraw()

    # ------------------------------------------------------------------
    # The other process
    # ------------------------------------------------------------------
    def _command(self, name, *args):
        if self.process is not None:
            self._commands.append((name, args))

    def _poll(self):
        """Take the drawing if it is there, and ask for the next if one is wanted."""
        if self._job is not None:
            self.widget.after_cancel(self._job)
            self._job = None
        try:
            if self._busy and self._conn.poll():
                reply = self._conn.recv()
                if isinstance(reply, str):
                    self._failed(reply)
                    return
                self._show(Image.frombytes("RGB", reply, self._conn.recv_bytes()))
                self._busy = False
            if self._wanted and not self._busy:
                self._conn.send(self._commands)
                self._commands = []
                self._wanted, self._busy = False, True
        except (EOFError, OSError):
            self._failed("the process that draws them ended")
            return
        if self._busy:
            self._job = self.widget.after(C.UI_TICK_MS, self._poll)

    def _show(self, image):
        self.image = image
        self._photo = ImageTk.PhotoImage(image)
        self.label.config(image=self._photo)

    def _failed(self, reason: str):
        self._drop()
        self.reason = f"No plots: {reason}"
        self.image = self._photo = None
        self.label.config(image="", text=self.reason)

    def _drop(self):
        """End the other process."""
        process, conn = self.process, self._conn
        self.process = self._conn = None
        self._commands, self._wanted, self._busy = [], False, False
        if self._job is not None:
            self.widget.after_cancel(self._job)
            self._job = None
        if process is not None:
            conn.close()         # it ends when it notices
            process.join(C.PLOT_STOP_S)
            if process.is_alive():
                process.terminate()
                process.join()

    def close(self):
        """The program is being closed."""
        self._drop()
