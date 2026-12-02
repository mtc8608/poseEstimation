"""
interface/components/signals_window.py

SignalsWindow: the window of the Replay tab (interface/tabs/replay_tab.py) with the signal picker
(interface/components/signal_picker.py) and, below it, the numbers of the ticked signals over the whole
take (lib.ui.signals.summary), so that the original and the corrected ones can be compared.
The ticks are also those of the 3D view's trails; the plots have their own signals.
"""

import math
import tkinter as tk

import constants as C
from lib.ui.signals import History
from interface.components.signal_picker import SignalPicker, clean


class SignalsWindow:
    """
    An ordinary window, so the main one stays usable. selection: as the picker's, kept while
    the window is closed. on_change(selection) is called after a tick or a colour,
    on_opened() when the window has opened, to fill it.
    """

    def __init__(self, parent, selection: dict, on_change, on_opened, names=None):
        """names: version -> what it is called here, None: the version's own name."""
        self.parent, self.on_change, self.on_opened = parent, on_change, on_opened
        self.names = {v: (names or {}).get(v, v) for v in History.VERSIONS}
        self.selection = clean(selection)
        self.available = False      # there is a body model to correct with
        self.win = self.picker = self.table = None

    @property
    def is_open(self) -> bool:
        return self.win is not None

    def open(self):
        """Open it, or bring it to the front."""
        if self.is_open:
            self.win.deiconify()
            self.win.lift()
            self.win.focus_set()
            return
        pad = C.UI_PADDING
        self.win = tk.Toplevel(self.parent)
        self.win.title("Signals")
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.picker = SignalPicker(self.win, self.selection, self._changed, self.names)
        self.picker.frame.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.picker.set_available(self.available)
        below = tk.Frame(self.win)
        below.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=(0, pad))
        self.table = tk.Text(below, height=C.SIGNALS_TABLE_ROWS, font=("monospace", 10),
                             state=tk.DISABLED, wrap=tk.NONE, width=C.SIGNALS_TABLE_COLUMNS)
        down = tk.Scrollbar(below, command=self.table.yview)
        across = tk.Scrollbar(below, orient=tk.HORIZONTAL, command=self.table.xview)
        self.table.config(yscrollcommand=down.set, xscrollcommand=across.set)
        down.pack(side=tk.RIGHT, fill=tk.Y)
        across.pack(side=tk.BOTTOM, fill=tk.X)
        self.table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.on_opened()

    def close(self):
        if self.is_open:
            self.win.destroy()
            self.win = self.picker = self.table = None

    def _changed(self, selection):
        self.selection = selection
        self.on_change(selection)

    def set_available(self, corrected: bool):
        self.available = corrected
        if self.is_open:
            self.picker.set_available(corrected)

    def show_numbers(self, rows):
        """
        rows: (label, {version: lib.ui.signals.summary or None}) of each signal, None for a
        version that is not wanted.
        """
        if not self.is_open:
            return
        names = ("jitter", "rest", "range")
        wide = C.SIGNALS_LABEL_WIDTH
        lines = []
        if rows:
            head = " | ".join(f"{n:^23}" for n in ("jitter", "at rest", "range"))
            lines = [f"{'':{wide}}{head}", f"{'':{wide}}" + " | ".join(
                f"{self.names['original'][:11]:>11} {self.names['corrected'][:11]:>11}"
                for _ in names)]
        for label, values in rows:
            cells = []
            for name in names:
                cells.append(" ".join(
                    f"{'-':>11}" if values[v] is None or not math.isfinite(values[v][name])
                    else f"{values[v][name]:>11.4g}" for v in History.VERSIONS))
            lines.append(f"{label:<{wide}}" + " | ".join(cells))
        place = self.table.yview()[0]
        self.table.config(state=tk.NORMAL)
        self.table.delete("1.0", tk.END)
        self.table.insert("1.0", "\n".join(lines))
        self.table.config(state=tk.DISABLED)
        self.table.yview_moveto(place)      # ticking must not scroll it back
