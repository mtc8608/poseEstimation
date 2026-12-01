"""
interface/components/style_window.py

StyleWindow: how the plots look (lib/ui/plot_style.py), opened by the Style button of the plots
window (interface/components/playback.py). Every change counts at once; a field with a wrong value is
marked and not used. All text sets the sizes of all texts together.
"""

import tkinter as tk
from dataclasses import replace
from tkinter import colorchooser, ttk

import constants as C
from lib.common.values import parse_number
from lib.ui import plot_style
from interface.components.widgets import check_form


class StyleWindow:
    """An ordinary window. on_change(style) is called after every change."""

    def __init__(self, parent, on_change):
        self.parent, self.on_change = parent, on_change
        self.win = None

    @property
    def is_open(self) -> bool:
        return self.win is not None

    def open(self, style: plot_style.Style):
        """Open it with a style, or bring it to the front."""
        if self.is_open:
            self.win.deiconify()
            self.win.lift()
            self.win.focus_set()
            return
        # Only now: looking up the fonts takes a moment.
        from matplotlib.font_manager import get_font_names
        pad = C.UI_PADDING
        self.style = style
        self.win = tk.Toplevel(self.parent)
        self.win.title("Style of the plots")
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        row = tk.Frame(self.win)
        row.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        tk.Label(row, text="All text (px)").pack(side=tk.LEFT)
        self.all_var = tk.StringVar(row, value=style.label_px)
        entry = tk.Entry(row, textvariable=self.all_var, width=6)
        entry.pack(side=tk.LEFT, padx=pad)
        entry.bind("<Return>", lambda _e: self.set_all())
        tk.Button(row, text="Set", command=self.set_all).pack(side=tk.LEFT)
        self.vars, self.boxes, self._groups = {}, {}, {}
        for spec in plot_style.FIELDS:
            self._add(spec, get_font_names)
        self.error = tk.Label(self.win, fg="red", anchor="w", justify=tk.LEFT,
                              wraplength=C.STYLE_WRAP_PX)
        self.error.pack(side=tk.TOP, fill=tk.X, padx=pad)
        row = tk.Frame(self.win)
        row.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        tk.Button(row, text="Reset", width=10, command=self.reset).pack(side=tk.LEFT)
        tk.Button(row, text="Close", width=10, command=self.close).pack(side=tk.RIGHT)
        self._filling = False
        for var in self.vars.values():
            var.trace_add("write", self._edited)
        self._fill(style)

    def _add(self, spec, font_names):
        if spec.group not in self._groups:
            card = tk.LabelFrame(self.win, text=spec.group, padx=C.UI_PADDING)
            card.pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING, pady=(0, C.UI_PADDING))
            card.columnconfigure(0, weight=1)
            self._groups[spec.group] = card
        card = self._groups[spec.group]
        row = card.grid_size()[1]
        tk.Label(card, text=spec.label, anchor="w").grid(row=row, column=0, sticky="we")
        var = (tk.BooleanVar if spec.kind == "bool" else tk.StringVar)(card)
        if spec.kind == "bool":
            box = tk.Checkbutton(card, variable=var)
        elif spec.kind in ("choice", "font"):
            values = spec.choices or sorted(set(font_names()), key=str.lower)
            box = ttk.Combobox(card, textvariable=var, values=values, state="readonly",
                               width=24)
        elif spec.kind == "colour":
            box = tk.Button(card, width=2, pady=0, command=lambda: self._pick(spec))
        else:
            box = tk.Entry(card, textvariable=var, width=8)
        box.grid(row=row, column=1, sticky="w")
        self.vars[spec.key], self.boxes[spec.key] = var, box

    def _fill(self, style):
        """Put a style in the form."""
        self._filling = True
        for spec in plot_style.FIELDS:
            value = getattr(style, spec.key)
            self.vars[spec.key].set(f"{value:g}" if spec.kind in ("int", "float") else value)
        self._filling = False
        self._show_colours(style)
        self._check()

    def _show_colours(self, style):
        for spec in plot_style.FIELDS:
            if spec.kind == "colour":
                colour = getattr(style, spec.key)
                self.boxes[spec.key].config(bg=colour, activebackground=colour)

    def _pick(self, spec):
        _, colour = colorchooser.askcolor(getattr(self.style, spec.key), parent=self.win,
                                          title=spec.label)
        if colour and self.is_open:
            self.vars[spec.key].set(colour)

    def _check(self) -> dict:
        """The right values of the form; the others are marked."""
        values, _, text = check_form(
            plot_style.FIELDS, plot_style.parse,
            {key: var.get() for key, var in self.vars.items()}, self.boxes)
        self.error.config(text=text)
        return values

    def _edited(self, *_):
        if not self._filling:
            self._use(replace(self.style, **self._check()))

    def _use(self, style):
        self._show_colours(style)
        if style != self.style:
            self.style = style
            self.on_change(style)

    def set_all(self):
        spec = next(s for s in plot_style.FIELDS if s.key == "label_px")
        try:
            size = parse_number(self.all_var.get(), spec.lo, spec.hi, whole=True)
        except ValueError as err:
            self.error.config(text=f"All text: {err}")
            return
        style = plot_style.scaled(self.style, size)
        self._fill(style)
        self._use(style)

    def reset(self):
        style = plot_style.Style()
        self.all_var.set(style.label_px)
        self._fill(style)
        self._use(style)

    def close(self):
        if self.is_open:
            self.win.destroy()
            self.win = None
