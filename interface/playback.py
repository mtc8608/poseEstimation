"""
interface/playback.py

PlotWindow: the window with the plots of the ticked signals (SignalFigure of
interface/plot_process.py), one for the Live and the Replay tab of
interface/user_interface.py. Live's curves scroll; a take on Replay is shown whole, with a
cursor at the frame shown. It only shows what it is given: nothing in it changes the tabs.
"""

import tkinter as tk

from PIL import Image, ImageTk

import constants as C
import settings
from lib import worker
from interface.plot_process import Pose


class PlotWindow:
    """
    An ordinary window, so the main one stays usable. on_opened() is called when it has
    opened, to fill it, and on_closed() when it has closed. While it is closed, only the
    selection, and where Live's times count from, are kept.

    The figure is in another process, which runs while the window is open, so nothing here
    waits for a drawing: what is to be done is collected, and sent when the one before is
    drawn. The cursor is not in the picture. If that process ends, the window says why and
    the next clear() or show_take() starts another.
    """

    def __init__(self, parent, on_opened, on_closed):
        self.parent, self.on_opened, self.on_closed = parent, on_opened, on_closed
        self.win = self.canvas = None
        self.process = self._conn = None
        self.image = None          # last one drawn
        self.text = ""             # shown instead of the plots
        self.selection = {}
        self.t_origin, self.unit = 0.0, "m"
        self.cursor_t = 0.0
        self.has_corrected = False
        self._photo = None
        self._boxes, self._span = [], None    # see plot_process.serve
        self._lines = []           # canvas items of the cursor, one per box
        self._size = tuple(round(inches * C.PLOT_DPI) for inches in C.PLOT_FIGSIZE_IN)
        self._commands = []        # not sent yet
        self._wanted = False       # a drawing is asked for
        self._busy = False         # one is being made
        self._job = None           # scheduled _poll

    @property
    def is_open(self) -> bool:
        return self.win is not None

    @property
    def idle(self) -> bool:
        return not self._wanted and not self._busy

    # ------------------------------------------------------------------
    # The window
    # ------------------------------------------------------------------
    def open(self):
        """Open it, or bring it to the front."""
        if self.is_open:
            self.win.deiconify()
            self.win.lift()
            self.win.focus_set()
            return
        self.win = tk.Toplevel(self.parent)
        self.win.title("Plots")
        self.win.geometry("{}x{}".format(*self._size))
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(self.win, bg="white", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._picture = self.canvas.create_image(0, 0, anchor="nw")
        self._message = self.canvas.create_text(0, 0, justify=tk.CENTER)
        self.canvas.bind("<Configure>", self._resized)
        self._set_text("")
        self.on_opened()

    def close(self):
        if not self.is_open:
            return
        self._drop()
        self.win.destroy()
        self.win = self.canvas = None
        self.image = self._photo = None
        self._boxes, self._span, self._lines = [], None, []
        self.has_corrected = False
        self.on_closed()

    def _resized(self, event):
        self._size = (max(event.width, 1), max(event.height, 1))
        self.canvas.coords(self._message, event.width / 2, event.height / 2)
        self.canvas.itemconfig(self._message, width=max(event.width - 20, 1))
        self._command("resize", *self._size)
        if not self.text and (self.image is None or self.image.size != self._size):
            self.redraw()

    def _set_text(self, text: str):
        """Show a text instead of the plots; blank: the plots again."""
        self.text = text
        self.canvas.itemconfig(self._message, text=text)
        if text:
            self.image = self._photo = None
            self.canvas.itemconfig(self._picture, image="")
            self._set_cursors([], None)

    # ------------------------------------------------------------------
    # What is shown
    # ------------------------------------------------------------------
    def show_text(self, text: str):
        if self.is_open:
            self.win.title("Plots")
            self._set_text(text)

    def clear(self, t_origin: float, unit: str):
        """Live's plots, empty; times are shown relative to t_origin, positions in unit."""
        self.t_origin, self.unit = t_origin, unit
        self.has_corrected = False
        if self._plots("Plots: Live"):
            self._command("clear", t_origin, unit)

    def add(self, t_now: float, original, corrected, rolling: bool):
        """Keep the poses of a frame (PoseResults; corrected may be None)."""
        if self.process is None:
            return
        original, corrected = Pose.of(original), Pose.of(corrected)
        self.has_corrected = self.has_corrected or corrected is not None
        self._command("add", t_now, original, corrected, rolling)

    def show_take(self, history, unit: str, name: str, t: float):
        """A whole take, its poses as a lib.signals.History, with the cursor at t."""
        self.cursor_t = t
        if self._plots(f"Plots: {name}"):
            self._command("show_take", history, unit)
            self.redraw()

    def set_cursor(self, t: float):
        """Put the vertical line of a whole take at a time."""
        self.cursor_t = t
        if self._span is None:
            return
        first, last = self._span
        share = (t - first) / max(last - first, 1e-3)
        for item, (left, top, right, bottom) in zip(self._lines, self._boxes):
            x = left + share * (right - left)
            self.canvas.coords(item, x, top, x, bottom)

    def _set_cursors(self, boxes, span):
        self.canvas.delete(*self._lines)
        self._boxes, self._span = boxes, span
        self._lines = [self.canvas.create_line(0, 0, 0, 0, fill=C.PLOT_CURSOR_COLOUR)
                       for _ in boxes]
        self.set_cursor(self.cursor_t)

    def set_selection(self, selection: dict):
        self.selection = selection
        self._command("set_selection", selection)

    def settings_changed(self):
        self._command("settings", settings.snapshot())

    def redraw(self):
        """Show what there is, as soon as it can be drawn."""
        if self.process is not None and not self.text:
            self._wanted = True
            self._poll()

    # ------------------------------------------------------------------
    # The other process
    # ------------------------------------------------------------------
    def _plots(self, title: str) -> bool:
        """Get ready to show plots; False if the window is closed or they cannot be drawn."""
        if not self.is_open:
            return False
        self.win.title(title)
        if self.process is None:
            try:
                self.process, self._conn = worker.spawn("interface.plot_process:serve")
            except OSError as err:
                self._failed(str(err))
                return False
            # A first, small drawing: what follows is not sent before the process reads.
            self._commands = [("resize", self._size), ("set_selection", (self.selection,))]
            self._set_text("")
            self._wanted = True
            self._poll()
            if self.process is None:      # it ended at once
                return False
        self._set_text("")
        return True

    def _command(self, name, *args):
        if self.process is not None:
            self._commands.append((name, args))

    def _poll(self):
        """Take the drawing if it is there, and ask for the next if one is wanted."""
        if self._job is not None:
            self.win.after_cancel(self._job)
            self._job = None
        try:
            if self._busy and self._conn.poll():
                reply = self._conn.recv()
                if isinstance(reply, str):
                    self._failed(reply)
                    return
                size, boxes, span = reply
                data = self._conn.recv_bytes()
                self._busy = False
                if not self.text:
                    self._show(Image.frombytes("RGB", size, data), boxes, span)
            if self._wanted and not self._busy:
                self._conn.send(self._commands)
                self._commands = []
                self._wanted, self._busy = False, True
        except (EOFError, OSError):
            self._failed("the process that draws them ended")
            return
        if self._busy:
            self._job = self.win.after(C.UI_TICK_MS, self._poll)

    def _show(self, image, boxes, span):
        self.image = image
        self._photo = ImageTk.PhotoImage(image)
        self.canvas.itemconfig(self._picture, image=self._photo)
        self._set_cursors(boxes, span)

    def _failed(self, reason: str):
        self._drop()
        self._set_text(f"No plots: {reason}")

    def _drop(self):
        """End the other process."""
        process, conn = self.process, self._conn
        self.process = self._conn = None
        self._commands, self._wanted, self._busy = [], False, False
        if self._job is not None:
            self.win.after_cancel(self._job)
            self._job = None
        if process is not None:
            conn.close()         # it ends when it notices
            process.join(C.PLOT_STOP_S)
            if process.is_alive():
                process.terminate()
                process.join()
