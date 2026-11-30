"""
interface/signal_picker.py

The picker of the Live and the Replay tab of interface/user_interface.py: which signals are plotted,
as original, corrected or both, and in which colour. One tab per body region
(constants.SIGNAL_REGIONS), in it a section per category. The signals themselves are
in lib/signals.py.

A signal only the body model has shows "-" instead of the original's box. The
corrected boxes are greyed, with their ticks kept, while there is nothing to correct
with. Clicking a colour changes it; the original's curve has a lighter shade of it.
"""

import tkinter as tk
from tkinter import colorchooser, ttk

import constants as C
from lib.signals import SIGNALS
from interface.widgets import ScrollArea


class SignalRow:
    """The widgets of one signal; original is None if it has no original."""

    def __init__(self, picker, parent, row, signal):
        self.signal = signal
        self.label = tk.Label(parent, text=signal.label, anchor="w")
        self.label.grid(row=row, column=0, sticky="we")
        self.original_var, self.corrected_var = tk.BooleanVar(parent), tk.BooleanVar(parent)
        command = lambda: picker.changed(signal.id)
        self.original = None
        if signal.has_original:
            self.original = tk.Checkbutton(parent, variable=self.original_var, command=command)
            self.original.grid(row=row, column=1)
        else:
            tk.Label(parent, text="-").grid(row=row, column=1)
        self.corrected = tk.Checkbutton(parent, variable=self.corrected_var, command=command)
        self.corrected.grid(row=row, column=2)
        self.swatch = tk.Button(parent, width=2, pady=0,
                                command=lambda: picker.pick_colour(signal.id))
        self.swatch.grid(row=row, column=3, padx=(C.UI_PADDING, 0))
        self.plain = self.swatch.cget("bg")

    def show(self, entry):
        """entry: the signal's entry of the selection, or None."""
        self.original_var.set(bool(entry and entry["original"]))
        self.corrected_var.set(bool(entry and entry["corrected"]))
        colour = entry["colour"] if entry else self.plain
        self.swatch.config(bg=colour, activebackground=colour,
                           state=tk.NORMAL if entry else tk.DISABLED)


class SignalPicker:
    """
    selection: signal id -> {"original": bool, "corrected": bool, "colour": "#rrggbb"},
    only signals with a tick; ids that do not exist are dropped. on_change(selection)
    is called with a copy after every change.
    """

    def __init__(self, parent, selection: dict, on_change):
        self.on_change = on_change
        self.selection = {}
        for key, entry in selection.items():
            if key in SIGNALS:
                original = entry["original"] and SIGNALS[key].has_original
                if original or entry["corrected"]:
                    self.selection[key] = {**entry, "original": original}
        self.frame = tk.Frame(parent)
        self.notebook = ttk.Notebook(self.frame)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.rows = {}     # signal id -> SignalRow
        for region, name in C.SIGNAL_REGIONS.items():
            self._add_region(region, name)
        for key, row in self.rows.items():
            row.show(self.selection.get(key))

    def _add_region(self, region, name):
        tab = tk.Frame(self.notebook)
        self.notebook.add(tab, text=name)
        area = ScrollArea(tab, C.PICKER_HEIGHT_PX, padx=C.UI_PADDING)
        inside = area.inside
        bold = ("TkDefaultFont", 10, "bold")
        row = 0
        for category, title in C.SIGNAL_CATEGORIES.items():
            signals = [s for s in SIGNALS.values()
                       if s.region == region and s.category == category]
            if not signals:
                continue
            for column, text in enumerate((title, "original", "corrected", "colour")):
                tk.Label(inside, text=text, anchor="w", font=bold if column == 0 else None) \
                    .grid(row=row, column=column, sticky="w", pady=(C.UI_PADDING, 0))
            row += 1
            for signal in signals:
                self.rows[signal.id] = SignalRow(self, inside, row, signal)
                row += 1
        area.add_wheel(*inside.winfo_children())

    def set_selection(self, selection: dict):
        """Show a selection made elsewhere; on_change is not called."""
        self.selection = {k: dict(v) for k, v in selection.items()}
        for key, row in self.rows.items():
            row.show(self.selection.get(key))

    def _copy(self):
        return {k: dict(v) for k, v in self.selection.items()}

    def _free_colour(self) -> str:
        """The first palette colour that is least used."""
        used = [entry["colour"] for entry in self.selection.values()]
        return min(C.PLOT_PALETTE, key=used.count)

    def changed(self, key):
        """A box of the signal was clicked."""
        row = self.rows[key]
        original, corrected = row.original_var.get(), row.corrected_var.get()
        if original or corrected:
            entry = self.selection.get(key) or {"colour": self._free_colour()}
            self.selection[key] = {"original": original, "corrected": corrected,
                                   "colour": entry["colour"]}
        else:
            self.selection.pop(key, None)
        row.show(self.selection.get(key))
        self.on_change(self._copy())

    def pick_colour(self, key):
        _, colour = colorchooser.askcolor(self.selection[key]["colour"], parent=self.frame,
                                          title=SIGNALS[key].label)
        if colour and key in self.selection:
            self.set_colour(key, colour)

    def set_colour(self, key, colour: str):
        self.selection[key]["colour"] = colour
        self.rows[key].show(self.selection[key])
        self.on_change(self._copy())

    def set_available(self, corrected: bool):
        """Whether there is a body model to correct with."""
        for row in self.rows.values():
            row.corrected.config(state=tk.NORMAL if corrected else tk.DISABLED)
