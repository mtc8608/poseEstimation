"""
interface/components/playback.py

PlotWindow: the window with the plots (SignalFigure of interface/processes/plot_process.py), one shared by
the Live, Replay and Population tabs of interface/user_interface.py, and one more for the
Population tab's generated subject; both show the same layouts:

    +---------------------------------------------------------------+
    | Layout [Squat v] [New] [Rename] [Copy] [Delete]               |
    | Rows [-] [+]  Columns [-] [+]  [Style] [Save video]           |
    +-------------------------------+-------------------------------+
    |        [Legend] [Edit] [x]    |                               |
    |          Knee angles          |         [+ Add plot]          |
    +-------------------------------+-------------------------------+

The layouts (lib/ui/layouts.py) are arranged here; a plot's own pop-up is in
interface/components/plot_editor.py, and that of how all of them look in interface/components/style_window.py.
Live's curves scroll; a take on Replay is shown whole, with the
frame shown marked by a line on the plots over time and by dots on the others. Nothing in
it changes the tabs. Save video is for a whole take; the Replay tab does it.
"""

import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageTk

import constants as C
import settings
from lib.common import worker
from lib.ui.layouts import Layout
from interface.components.plot_editor import PlotEditor
from interface.processes.plot_process import Pose, cursor_at
from interface.components.style_window import StyleWindow
from interface.components.widgets import raise_open


class PlotWindow:
    """
    An ordinary window, so the main one stays usable. on_opened() is called when it has
    opened, to fill it, and on_closed() when it has closed. While it is closed, only the
    layouts, and where Live's times count from, are kept. on_layouts(layouts) is called
    after every change of them, and gives a text if they could not be saved.
    on_save_video() is called by its button.

    The figure is in another process, which runs while the window is open, so nothing here
    waits for a drawing: what is to be done is collected, and sent when the one before is
    drawn. The cursor is not in the picture. If that process ends, the window says why and
    the next clear() or show_take() starts another.
    """

    def __init__(self, parent, on_opened, on_closed, layouts, on_layouts, on_save_video):
        self.parent, self.on_opened, self.on_closed = parent, on_opened, on_closed
        self.on_save_video = on_save_video
        self.layouts, self.on_layouts = layouts, on_layouts
        self.win = self.canvas = self.style_window = None
        self.process = self._conn = None
        self.image = None          # last one drawn
        self.notice = ""           # what was wrong with the stored layouts
        self.text = ""             # shown instead of the plots
        self.whole_take = False    # a take is shown, not Live
        self.t_origin, self.unit = 0.0, "m"
        self.cursor_t = 0.0
        self._photo = None
        self._marks, self._times = [], None    # of the image, see plot_process.serve
        self._items = []           # canvas items of the cursor, one per mark
        self._buttons = []         # of the cells
        self._size = tuple(round(inches * C.PLOT_DPI) for inches in C.PLOT_FIGSIZE_IN)
        self._commands = []        # not sent yet
        self._wanted = False       # a drawing is asked for
        self._busy = False         # one is being made
        self._job = None           # scheduled _poll
        self.names = None          # version -> name in the legends, None: the usual ones
        self.mass = None           # Live: forces and torques with this mass, None: per kg
        self.editor = None         # the PlotEditor, once opened; it closes with the window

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
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self._toolbar()
        self.canvas = tk.Canvas(self.win, highlightthickness=0,
                                width=self._size[0], height=self._size[1])
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._picture = self.canvas.create_image(0, 0, anchor="nw")
        self._message = self.canvas.create_text(0, 0, justify=tk.CENTER)
        self.canvas.bind("<Configure>", self._resized)
        self._set_text("")
        self._sync()
        self._set_colours()
        self.style_window = StyleWindow(self.win, self._style_changed)
        self.on_opened()

    def _toolbar(self):
        pad = C.UI_PADDING
        row = tk.Frame(self.win)
        row.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.btn = {}

        def button(key, text, command, width=None):
            self.btn[key] = tk.Button(row, text=text, width=width, command=command)
            self.btn[key].pack(side=tk.LEFT)
        tk.Label(row, text="Layout").pack(side=tk.LEFT)
        self.choice = ttk.Combobox(row, width=20, state="readonly")
        self.choice.bind("<<ComboboxSelected>>", self._chosen)
        self.choice.pack(side=tk.LEFT, padx=pad)
        for text, command in (("New", self._new), ("Rename", self._rename),
                              ("Copy", self._copy), ("Delete", self._delete)):
            button(text, text, command)
        for text, key, rows, columns in (("Rows", "row", 1, 0), ("Columns", "col", 0, 1)):
            tk.Label(row, text=text).pack(side=tk.LEFT, padx=(3 * pad, 0))
            for sign, step in (("-", -1), ("+", 1)):
                button(key + sign, sign, width=2, command=lambda r=step * rows,
                       c=step * columns: self._resize_grid(r, c))
        button("Style", "Style", lambda: self.style_window.open(self.layouts.style))
        self.btn["Style"].pack(padx=(3 * pad, 0))
        button("Save video", "Save video", self.on_save_video)
        # A long text must not widen the window.
        self.note = tk.Label(self.win, fg="red", anchor="w", width=1, text=self.notice)
        self.note.pack(side=tk.TOP, fill=tk.X, padx=pad)

    def close(self):
        if not self.is_open:
            return
        self._drop()
        self.style_window.close()
        self.win.destroy()
        self.win = self.canvas = None
        self.image = self._photo = None
        self._marks, self._times, self._items, self._buttons = [], None, [], []
        self.on_closed()

    def _resized(self, event):
        self._size = (max(event.width, 1), max(event.height, 1))
        self.canvas.coords(self._message, event.width / 2, event.height / 2)
        self.canvas.itemconfig(self._message, width=max(event.width - 20, 1))
        self._command("resize", *self._size)
        self._place_buttons()
        if not self.text and (self.image is None or self.image.size != self._size):
            self.redraw()

    def _set_text(self, text: str):
        """Show a text instead of the plots; blank: the plots again."""
        self.text = text
        self.canvas.itemconfig(self._message, text=text)
        self._sync_save()
        if text:
            self.image = self._photo = None
            self.canvas.itemconfig(self._picture, image="")
            self._set_cursors([], None)
        self._place_buttons()

    # ------------------------------------------------------------------
    # The layouts
    # ------------------------------------------------------------------
    def _sync(self):
        """Set the toolbar and the cells' buttons from the layouts."""
        shown = self.layouts.shown
        self.choice.config(values=list(self.layouts.layouts))
        self.choice.set(self.layouts.current)
        for key, on in (("Delete", len(self.layouts.layouts) > 1), ("row-", shown.rows > 1),
                        ("col-", shown.columns > 1)):
            self.btn[key].config(state=tk.NORMAL if on else tk.DISABLED)
        self._sync_save()
        self._place_buttons()

    def _sync_save(self):
        """Set the button that saves a video: there must be plots of a whole take."""
        on = self.whole_take and not self.text and bool(self.layouts.shown.plots)
        self.btn["Save video"].config(state=tk.NORMAL if on else tk.DISABLED)

    def _place_buttons(self):
        """Legend, Edit and x on every plot, Add plot in every free cell; none beside a text."""
        for button in self._buttons:
            button.destroy()
        self.canvas.delete("button")
        self._buttons = []
        if self.text:
            return
        layout = self.layouts.shown
        wide, high = self._size[0] / layout.columns, self._size[1] / layout.rows

        def put(text, command, x, y, anchor):
            button = tk.Button(self.canvas, text=text, command=command, padx=4, pady=0,
                               font=("TkDefaultFont", 8))
            self.canvas.create_window(x, y, window=button, anchor=anchor, tags="button")
            self._buttons.append(button)
            return button
        for plot in layout.plots:
            x, y = (plot.column - 1 + plot.width) * wide - 4, (plot.row - 1) * high + 2
            remove = put("x", lambda p=plot: self._remove(p), x, y, "ne")
            x -= remove.winfo_reqwidth() + 2
            edit = put("Edit", lambda p=plot: self._edit(p, p.row, p.column), x, y, "ne")
            legend = put("Legend", lambda p=plot: self._toggle_legend(p),
                         x - edit.winfo_reqwidth() - 2, y, "ne")
            legend.config(relief=tk.SUNKEN if plot.legend else tk.RAISED)
        for row, column in layout.free_cells():
            put("+ Add plot", lambda r=row, c=column: self._edit(None, r, c),
                (column - 0.5) * wide, (row - 0.5) * high, "center")

    def _change(self, change):
        """Use and save what change() gives; a ValueError is shown and changes nothing."""
        if not self.is_open:         # a dialog outlived it
            return
        try:
            layouts = change()
        except ValueError as err:
            self.note.config(text=str(err))
            return
        self.layouts, self.notice = layouts, ""
        self.note.config(text=self.on_layouts(layouts))
        self._sync()
        self._command("set_layout", layouts.shown)
        self.redraw()

    def _ask_name(self, title, start=""):
        return simpledialog.askstring(title, "Name of the layout", initialvalue=start,
                                      parent=self.win)

    def _chosen(self, _event):
        self.choice.selection_clear()
        self._change(lambda: self.layouts.choose(self.choice.get()))

    def _new(self):
        name = self._ask_name("New layout")
        if name is not None:
            self._change(lambda: self.layouts.added(name, Layout(*C.LAYOUT_NEW_SIZE, ())))

    def _rename(self):
        name = self._ask_name("Rename layout", self.layouts.current)
        if name is not None:
            self._change(lambda: self.layouts.renamed(self.layouts.current, name))

    def _copy(self):
        name = self._ask_name("Copy layout", self.layouts.current)
        if name is not None:
            # What cannot be used stays with the one it came from.
            shown = self.layouts.shown
            self._change(lambda: self.layouts.added(
                name, Layout(shown.rows, shown.columns, shown.plots)))

    def _delete(self):
        name = self.layouts.current
        if messagebox.askyesno("Delete layout", f"Delete the layout {name}?",
                               parent=self.win):
            self._change(lambda: self.layouts.removed(name))

    def _resize_grid(self, rows: int, columns: int):
        """Add rows or columns, or take them off."""
        shown = self.layouts.shown
        size = shown.rows + rows, shown.columns + columns
        lost = shown.lost(*size)
        if lost:
            names = ", ".join(plot.title or "without a title" for plot in lost)
            if not messagebox.askyesno("Plots", f"This also removes these plots: {names}. "
                                       "Continue?", parent=self.win):
                return
        self._change(lambda: self.layouts.changed(shown.resized(*size)))

    def _edit(self, plot, row: int, column: int):
        """Change a plot, or add one (None) in a cell; one editor at a time."""
        if raise_open(self.editor):
            self.note.config(text="Finish the open plot editor first")
            return
        shown = self.layouts.shown

        def done(new):
            # The editor is not modal: only into the layout it was opened on, if unchanged.
            if new is not None and self.layouts.shown is shown:
                self._change(lambda: self.layouts.changed(shown.put(new, plot)))
            elif new is not None:
                self.note.config(text="Not changed: the layout changed while it was edited")
        self.editor = PlotEditor(self.win, shown, plot, row, column, done)

    def _toggle_legend(self, plot):
        self._change(lambda: self.layouts.changed(
            self.layouts.shown.put(replace(plot, legend=not plot.legend), plot)))

    def set_names(self, names: dict | None):
        """The names of the versions in the legends; None: the usual ones."""
        self.names = names
        self._command("set_names", names)
        self.redraw()

    def set_mass(self, mass_kg: float | None):
        """Live's forces and torques with this mass (N, N·m), None: per kg."""
        self.mass = mass_kg
        self._command("set_mass", mass_kg)
        self.redraw()

    def use_layouts(self, layouts):
        """Layouts that were changed elsewhere, already stored: another window's."""
        self.layouts = layouts
        if not self.is_open:
            return
        self._sync()
        self._set_colours()
        self._set_cursors(self._marks, self._times)
        self._command("set_style", layouts.style)
        self._command("set_layout", layouts.shown)
        self.redraw()

    def _style_changed(self, style):
        self.layouts = replace(self.layouts, style=style)
        self.notice = ""
        self.note.config(text=self.on_layouts(self.layouts))
        self._set_colours()
        self._set_cursors(self._marks, self._times)
        self._command("set_style", style)
        self.redraw()

    def _set_colours(self):
        """Of what is not in the picture."""
        style = self.layouts.style
        self.canvas.config(bg=style.background)
        self.canvas.itemconfig(self._message, fill=style.text_colour)

    def _remove(self, plot):
        if messagebox.askyesno("Remove plot", f"Remove {plot.title or 'the plot'}?",
                               parent=self.win):
            self._change(lambda: self.layouts.changed(self.layouts.shown.without(plot)))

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
        self.whole_take = False
        if self._plots("Plots: Live"):
            self._command("clear", t_origin, unit)

    def add(self, t_now: float, original, corrected, rolling: bool):
        """Keep the poses of a frame (PoseResults; corrected may be None)."""
        if self.process is None:
            return
        self._command("add", t_now, Pose.of(original), Pose.of(corrected), rolling)

    def show_take(self, history, unit: str, name: str, t: float):
        """A whole take, its poses as a lib.ui.signals.History, with the cursor at t."""
        self.cursor_t = t
        self.whole_take = True
        if self._plots(f"Plots: {name}"):
            self._command("show_take", history, unit)
            self.redraw()

    def set_cursor(self, t: float):
        """Mark a time of a whole take: lines over time, dots on the other plots."""
        self.cursor_t = t
        if self._times is None:
            return
        for item, mark in zip(self._items, self._marks):
            at = cursor_at(mark, self._times, t)
            if mark[0] == "line":
                x, top, bottom = at
                self.canvas.coords(item, x, top, x, bottom)
                continue
            if at is not None:
                (x, y), r = at, self.layouts.style.dot_px
                self.canvas.coords(item, x - r, y - r, x + r, y + r)
            self.canvas.itemconfig(item, state=tk.NORMAL if at is not None else tk.HIDDEN)

    def _set_cursors(self, marks, times):
        self.canvas.delete(*self._items)
        self._marks, self._times = marks, times
        colour = self.layouts.style.cursor_colour
        self._items = [
            self.canvas.create_line(0, 0, 0, 0, fill=colour) if mark[0] == "line"
            else self.canvas.create_oval(0, 0, 0, 0, fill=mark[2], outline=colour)
            for mark in marks]
        self.set_cursor(self.cursor_t)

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
                self.process, self._conn = worker.spawn("interface.processes.plot_process:serve")
            except OSError as err:
                self._failed(str(err))
                return False
            # A first, small drawing: what follows is not sent before the process reads.
            self._commands = [("resize", self._size), ("set_names", (self.names,)),
                              ("set_mass", (self.mass,)),
                              ("set_style", (self.layouts.style,)),
                              ("set_layout", (self.layouts.shown,))]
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
                size, marks, times = reply
                data = self._conn.recv_bytes()
                self._busy = False
                if not self.text:
                    self._show(Image.frombytes("RGB", size, data), marks, times)
            if self._wanted and not self._busy:
                self._conn.send(self._commands)
                self._commands = []
                self._wanted, self._busy = False, True
        except (EOFError, OSError):
            self._failed("the process that draws them ended")
            return
        if self._busy:
            self._job = self.win.after(C.UI_TICK_MS, self._poll)

    def _show(self, image, marks, times):
        self.image = image
        self._photo = ImageTk.PhotoImage(image)
        self.canvas.itemconfig(self._picture, image=self._photo)
        self._set_cursors(marks, times)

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
