"""
interface/components/reps_card.py

The Reps card of the Live and the Replay tab: the repetitions counted (lib/learning/reps.py),
per top-level movement of the model's labels that has phases. Live counts while Predict is On
(the pipeline); Replay counts the whole take once Predict has run (reps.count).

    +- Reps -------------------------+
    | [Phases              v] [Reset]|   Reset: Live only
    | Movement          | Reps       |
    | Squat             |   12       |
    | Lunge             |    0       |
    | (why it counts nothing)        |
    +--------------------------------+

The method (C.REPS_METHODS) is one at a time; choosing another, Reset, or another model starts
the counts at 0 (on Replay: counts the take again). The counts are not saved. Both tabs store
one method, which both cards show.
"""

import tkinter as tk
from tkinter import ttk

import constants as C


class RepsCard:
    """
    start: the method's key to start with; on_method(key) when another is chosen, on_reset()
    when Reset is pressed; no Reset button without on_reset.
    """

    def __init__(self, parent, start: str, on_method, on_reset=None):
        self.on_method = on_method
        pad = C.UI_PADDING
        self.frame = tk.LabelFrame(parent, text="Reps", padx=pad, pady=pad)
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X)
        self._keys = {name: key for key, name in C.REPS_METHODS.items()}
        self.method_box = ttk.Combobox(row, state="readonly", width=16,
                                       values=list(C.REPS_METHODS.values()))
        self.method_box.set(C.REPS_METHODS.get(start, C.REPS_METHODS[C.REPS_METHOD]))
        self.method_box.bind("<<ComboboxSelected>>", lambda _e: self.on_method(self.method()))
        self.method_box.pack(side=tk.LEFT)
        self.btn_reset = None
        if on_reset is not None:
            self.btn_reset = tk.Button(row, text="Reset", command=on_reset)
            self.btn_reset.pack(side=tk.LEFT, padx=(pad, 0))
        self.table = ttk.Treeview(self.frame, columns=("reps",), height=5, selectmode="none")
        self.table.heading("#0", text="Movement", anchor="w")
        self.table.heading("reps", text="Reps", anchor="e")
        self.table.column("#0", width=120, stretch=True)
        self.table.column("reps", width=50, anchor="e", stretch=False)
        self.table.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        self.note = tk.Label(self.frame, text="", anchor="w", justify=tk.LEFT, wraplength=180)
        self.note.pack(side=tk.TOP, fill=tk.X)
        self._shown = None        # what the table shows, to change it only when it changes

    def method(self) -> str:
        """The key of the chosen method."""
        return self._keys.get(self.method_box.get(), C.REPS_METHOD)

    def set_method(self, key: str):
        """Show another method (the other tab's choice), without calling on_method."""
        self.method_box.set(C.REPS_METHODS.get(key, C.REPS_METHODS[C.REPS_METHOD]))

    def show(self, reps):
        """The counts of a Result: (method, {movement: reps}, problem), None for none."""
        counts, problem = ({}, "") if reps is None else (reps[1], reps[2])
        shown = (tuple(counts.items()), problem)
        if shown == self._shown:
            return
        if self._shown is None or [k for k, _ in self._shown[0]] != list(counts):
            self.table.delete(*self.table.get_children())
            for name in counts:
                self.table.insert("", tk.END, iid=name, text=name, values=(0,))
        for name, value in counts.items():
            self.table.set(name, "reps", value)
        self.note.config(text=problem)
        self._shown = shown

    def set_state(self, usable: bool):
        """Whether the method can be changed and the counts reset."""
        state = tk.NORMAL if usable else tk.DISABLED
        self.method_box.config(state="readonly" if usable else tk.DISABLED)
        if self.btn_reset is not None:
            self.btn_reset.config(state=state)
