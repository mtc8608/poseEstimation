"""
interface/components/plot_editor.py

PlotEditor: the pop-up of a plot of the plots window (interface/components/playback.py), to add one or
to change it: title, cells, legend, and a row per curve, with what is drawn (y) against what
(x, time at first), as original, corrected or both, on which y axis and in which colour.
Typing in a signal's box offers the signals that have the typed text in their name.
"""

import tkinter as tk
from tkinter import colorchooser, ttk

import constants as C
from lib.common.values import parse_number
from lib.ui.layouts import AXES, TIME, VERSIONS, Curve, Layout, Plot
from lib.ui.signals import SIGNALS
from interface.components.widgets import Modal, ScrollArea, free_colour

NAMES = {TIME: "Time", **{key: signal.label for key, signal in SIGNALS.items()}}
IDS = {name.lower(): key for key, name in NAMES.items()}


class CurveRow:
    """The widgets of a curve."""

    def __init__(self, editor, curve: Curve):
        self.editor = editor
        parent = editor.area.inside
        self.x_var, self.y_var = tk.StringVar(parent), tk.StringVar(parent)
        self.version_var, self.axis_var = tk.StringVar(parent), tk.StringVar(parent)
        self.x_box = self._signal_box(parent, self.x_var, list(NAMES.values()))
        self.y_box = self._signal_box(parent, self.y_var,
                                      [n for key, n in NAMES.items() if key != TIME])
        version = ttk.Combobox(parent, textvariable=self.version_var, values=VERSIONS,
                               state="readonly", width=9)
        axis = ttk.Combobox(parent, textvariable=self.axis_var, values=AXES,
                            state="readonly", width=5)
        self.swatch = tk.Button(parent, width=2, pady=0, command=self._pick_colour)
        remove = tk.Button(parent, text="x", pady=0, command=self.remove)
        self.widgets = (self.x_box, self.y_box, version, axis, self.swatch, remove)
        self.x_var.set(NAMES[curve.x])
        self.y_var.set(NAMES.get(curve.y, ""))
        self.version_var.set(curve.version)
        self.axis_var.set(curve.axis)
        self.set_colour(curve.colour)

    @staticmethod
    def _signal_box(parent, variable, names):
        box = ttk.Combobox(parent, textvariable=variable, values=names, width=24, height=20)

        def typed(_event):
            text = variable.get().strip().lower()
            box.config(values=[n for n in names if text in n.lower()])

        def opened():       # a whole name does not narrow the list
            if variable.get().strip().lower() in IDS:
                box.config(values=names)
        box.bind("<KeyRelease>", typed)
        box.config(postcommand=opened)
        return box

    def place(self, row: int):
        for column, widget in enumerate(self.widgets):
            widget.grid(row=row, column=column, sticky="we", padx=(0, C.UI_PADDING))

    def set_colour(self, colour: str):
        self.colour = colour
        self.swatch.config(bg=colour, activebackground=colour)

    def _pick_colour(self):
        _, colour = colorchooser.askcolor(self.colour, parent=self.editor.win,
                                          title=self.y_var.get())
        if colour:
            self.set_colour(colour)

    def remove(self):
        for widget in self.widgets:
            widget.destroy()
        self.editor.rows.remove(self)

    def curve(self) -> Curve:
        """ValueError if a signal is not known."""
        keys = []
        for what, variable in (("x", self.x_var), ("y", self.y_var)):
            name = variable.get().strip()
            key = IDS.get(name.lower())
            if key is None or (what == "y" and key == TIME):
                raise ValueError(f"{what}: there is no signal {name}" if name
                                 else f"{what}: choose a signal")
            keys.append(key)
        return Curve(*keys, self.version_var.get(), self.axis_var.get(), self.colour)


class PlotEditor(Modal):
    """
    For a plot of a layout, or for a new one (None) in a cell; blocks until it closes.
    result: the Plot, None if it was cancelled.
    """

    def __init__(self, parent, layout: Layout, plot: Plot | None, row: int, column: int):
        super().__init__(parent, "Edit plot" if plot else "Add plot")
        self.layout, self.plot = layout, plot
        self.row, self.column = row, column
        self.result = None
        self.rows = []
        pad = C.UI_PADDING
        head = tk.Frame(self.win)
        head.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.title_var = tk.StringVar(head, value=plot.title if plot else "")
        self.width_var = tk.StringVar(head, value=plot.width if plot else 1)
        self.height_var = tk.StringVar(head, value=plot.height if plot else 1)
        self.legend_var = tk.BooleanVar(head, value=plot.legend if plot else False)
        for text, variable, width in (("Title", self.title_var, 36),
                                      ("Width (columns)", self.width_var, 4),
                                      ("Height (rows)", self.height_var, 4)):
            tk.Label(head, text=text).pack(side=tk.LEFT)
            tk.Entry(head, textvariable=variable, width=width).pack(side=tk.LEFT, padx=pad)
        tk.Checkbutton(head, text="Legend", variable=self.legend_var).pack(side=tk.LEFT)

        body = tk.Frame(self.win)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad)
        self.area = ScrollArea(body, C.PLOT_EDITOR_HEIGHT_PX)
        for k, text in enumerate(("X", "Y", "Version", "Y axis", "Colour", "")):
            tk.Label(self.area.inside, text=text, anchor="w").grid(row=0, column=k, sticky="w")
        self.area.inside.columnconfigure(1, weight=1)
        foot = tk.Frame(self.win)
        foot.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        tk.Button(foot, text="+ Curve", command=self.add_curve).pack(side=tk.LEFT)
        self.error = self.error_label()
        self.buttons("OK", self.ok)
        for curve in plot.curves if plot else ():
            self._add_row(curve)
        if plot is None:
            self.add_curve()
        self.win.update_idletasks()      # the area asks for no width itself
        self.area.canvas.config(width=self.area.inside.winfo_reqwidth())
        self.show()

    def _add_row(self, curve):
        self.rows.append(CurveRow(self, curve))
        self.rows[-1].place(self.area.inside.grid_size()[1])

    def add_curve(self):
        """A curve over time, or against what the one before is against."""
        x = IDS.get(self.rows[-1].x_var.get().strip().lower(), TIME) if self.rows else TIME
        self._add_row(Curve(x, "", "both", "left",
                            free_colour(row.colour for row in self.rows)))

    def ok(self):
        try:
            # The layout says what does not fit; this only has to be a number.
            size = []
            for text, variable in (("Width", self.width_var), ("Height", self.height_var)):
                try:
                    size.append(parse_number(variable.get(), 1, C.LAYOUT_CELLS_MAX, whole=True))
                except ValueError as err:
                    raise ValueError(f"{text} {err}") from None
            plot = Plot(self.row, self.column, *size, self.title_var.get().strip(),
                        self.legend_var.get(), tuple(row.curve() for row in self.rows))
            self.layout.put(plot, self.plot)
        except ValueError as err:
            self.error.config(text=str(err))
            return
        self.result = plot
        self.close()
