"""
interface/components/reps_card.py

The repetitions counted (lib/learning/reps.py), on the Live and the Replay tab. Phases and
Angle peaks count per top-level movement of the model's labels that has phases; Autocorrelation
and Signal peaks (reps.PERIODIC) need no labels and count in one row, C.REPS_ROW.

RepsCard, Live's: one method at a time, counted frame by frame by the pipeline (the first two
while Predict is On, the other two on every frame with a corrected pose).

    +- Reps ---------------------------+
    | [Autocorrelation       v] [Reset]|
    | Windows s [8]                    |   the boxes: Autocorrelation
    | Start r [0.5]  Stop r [0.3]      |   and Signal peaks only
    | Confirm s [3]  Reset s [4]       |
    | Movement            | Reps       |
    | Repetitions         |   12       |
    | Counting  r 0.72  period 2.45 s  |   the readout
    | (why it counts nothing)          |
    +----------------------------------+

RepsTable, Replay's: every method at once, over the whole take; the boxes are in a pop-up
(PeriodicWindow), opened by its Boxes button.

    +- Reps ----------------------------------+
    | [Boxes]                                 |
    | Method          | Reps | Detail         |
    | Annotated       |   36 | Squat 36       |   the ground truth (reps.annotated)
    | Phases          |   30 | Squat 30       |
    | Angle peaks     |   34 | Squat 33, Row 1|
    | Autocorrelation |   45 |                |
    | Signal peaks    |   36 |                |
    +-----------------------------------------+

The boxes (PeriodicBoxes) say when a set starts and ends (reps.Periodic): the windows compared,
the autocorrelation peak r that starts a candidate set and the lower one below which a set is
ending, the seconds a candidate must hold before it counts and the seconds below Stop r before
the set ends. A box is taken on Return or when it loses the focus. The counts are not saved.
Live keeps its method and both tabs keep one set of boxes, in settings.json.
"""

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import constants as C
from lib.learning import reps
from interface.components.widgets import Popup, clear_marks, mark, raise_open


class PeriodicBoxes:
    """
    The five boxes of a set's start and end, in frame (packed by the caller). texts: those to
    start with (missing: the defaults); on_entered() when one was entered and they changed.
    """

    def __init__(self, parent, texts: dict | None, on_entered):
        self.on_entered = on_entered
        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        texts = {**reps.periodic_texts(), **(texts or {})}
        self.boxes = {}
        places = {"windows_s": (0, 0), "start_r": (1, 0), "stop_r": (1, 2),
                  "confirm_s": (2, 0), "reset_s": (2, 2)}
        for key, (label, _lo, _hi) in reps.PERIODIC_BOXES.items():
            r, c = places[key]
            tk.Label(self.frame, text=label).grid(row=r, column=c, sticky="w")
            box = tk.Entry(self.frame, width=10 if key == "windows_s" else 5)
            box.insert(0, texts[key])
            box.grid(row=r, column=c + 1, columnspan=3 if key == "windows_s" else 1,
                     sticky="w", padx=(0, pad))
            box.bind("<Return>", lambda _e: self._entered_box())
            box.bind("<FocusOut>", lambda _e: self._entered_box())
            self.boxes[key] = box
        self._entered = self.texts()

    def texts(self) -> dict:
        """{field: text} of the boxes, to store and to start with again."""
        return {key: box.get() for key, box in self.boxes.items()}

    def set_texts(self, texts: dict):
        """Show other texts, without calling on_entered."""
        clear_marks(self.boxes)
        for key, box in self.boxes.items():
            if key in texts:
                box.delete(0, tk.END)
                box.insert(0, texts[key])
        self._entered = self.texts()

    def values(self, say=None):
        """The boxes as a reps.Periodic; None, with the wrong box marked and say(text) told
        why, if one is wrong."""
        clear_marks(self.boxes)
        settings, key, why = reps.parse_periodic(self.texts())
        if settings is None:
            mark(self.boxes[key])
            if say is not None:
                say(f"Reps: {reps.PERIODIC_BOXES[key][0]}: {why}")
        return settings

    def _entered_box(self):
        texts = self.texts()
        if texts != self._entered:
            self._entered = texts
            self.on_entered()


class RepsCard:
    """
    Live's card. start: the method's key to start with; periodic: the texts of the boxes to
    start with (reps.periodic_texts; missing: the defaults); on_method(key) when another method
    is chosen, on_periodic() when a box is entered, on_reset() when Reset is pressed.
    """

    def __init__(self, parent, start: str, on_method, on_reset, periodic: dict | None = None,
                 on_periodic=None):
        self.on_method, self.on_periodic = on_method, on_periodic
        pad = C.UI_PADDING
        self.frame = tk.LabelFrame(parent, text="Reps", padx=pad, pady=pad)
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X)
        self._keys = {name: key for key, name in C.REPS_METHODS.items()}
        self.method_box = ttk.Combobox(row, state="readonly", width=16,
                                       values=list(C.REPS_METHODS.values()))
        self.method_box.set(C.REPS_METHODS.get(start, C.REPS_METHODS[C.REPS_METHOD]))
        self.method_box.bind("<<ComboboxSelected>>", lambda _e: self._method_chosen())
        self.method_box.pack(side=tk.LEFT)
        self.btn_reset = tk.Button(row, text="Reset", command=on_reset)
        self.btn_reset.pack(side=tk.LEFT, padx=(pad, 0))
        # Shown for the PERIODIC methods only.
        self.periodic = PeriodicBoxes(self.frame, periodic, self._periodic_entered)

        self.table = ttk.Treeview(self.frame, columns=("reps",), height=5, selectmode="none")
        self.table.heading("#0", text="Movement", anchor="w")
        self.table.heading("reps", text="Reps", anchor="e")
        self.table.column("#0", width=120, stretch=True)
        self.table.column("reps", width=50, anchor="e", stretch=False)
        self.table.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        self.readout = tk.Label(self.frame, text="", anchor="w", justify=tk.LEFT)
        self.note = tk.Label(self.frame, text="", anchor="w", justify=tk.LEFT, wraplength=180)
        self.note.pack(side=tk.TOP, fill=tk.X)
        self._shown = None        # what the table shows, to change it only when it changes
        self._show_periodic()

    def method(self) -> str:
        """The key of the chosen method."""
        return self._keys.get(self.method_box.get(), C.REPS_METHOD)

    def _method_chosen(self):
        self._show_periodic()
        self.on_method(self.method())

    def _show_periodic(self):
        """The boxes and the readout only for a PERIODIC method."""
        self.periodic.frame.pack_forget()
        self.readout.pack_forget()
        if self.method() in reps.PERIODIC:
            self.periodic.frame.pack(side=tk.TOP, anchor="w", pady=(C.UI_PADDING, 0),
                                     before=self.table)
            self.readout.pack(side=tk.TOP, fill=tk.X, before=self.note)

    def periodic_texts(self) -> dict:
        return self.periodic.texts()

    def set_periodic(self, texts: dict):
        """Show Replay's boxes, without calling on_periodic."""
        self.periodic.set_texts(texts)

    def periodic_values(self, say=None):
        return self.periodic.values(say)

    def _periodic_entered(self):
        if self.on_periodic is not None:
            self.on_periodic()

    def show(self, reps_shown):
        """The counts of a Result: (method, {movement: reps}, problem[, readout]), None for
        none."""
        if reps_shown is None:
            counts, problem, status = {}, "", ""
        else:
            counts, problem = reps_shown[1], reps_shown[2]
            status = reps_shown[3] if len(reps_shown) > 3 else ""
        if self.readout.cget("text") != status:
            self.readout.config(text=status)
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
        self.method_box.config(state="readonly" if usable else tk.DISABLED)
        self.btn_reset.config(state=tk.NORMAL if usable else tk.DISABLED)


class PeriodicWindow(Popup):
    """The boxes of Replay's table, in a window that blocks nothing; on_entered() when one
    changed. Closing it keeps them."""

    def __init__(self, parent, texts: dict, on_entered):
        super().__init__(parent, "Reps without labels")
        pad = C.UI_PADDING
        tk.Label(self.win, text="When a set starts and ends, for Autocorrelation and Signal "
                 "peaks.\nShared with Live; a box is taken on Return.", anchor="w",
                 justify=tk.LEFT).pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.periodic = PeriodicBoxes(self.win, texts, on_entered)
        self.periodic.frame.pack(side=tk.TOP, anchor="w", padx=pad, pady=pad)
        row = tk.Frame(self.win)
        row.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(0, pad))
        tk.Button(row, text="Close", width=10, command=self.close).pack(side=tk.RIGHT)

    def close(self):
        self.periodic._entered_box()          # the box being edited counts too
        super().close()


class RepsTable:
    """
    Replay's card: the annotated reps (row ANNOTATED, the ground truth) and the counts of every
    method (C.REPS_METHODS) over the whole take, one row each, and the Boxes button. periodic:
    the texts of the boxes to start with; on_periodic() when a box was entered and they changed.
    """

    ANNOTATED = "annotated"       # the key of the annotated row, beside those of C.REPS_METHODS

    def __init__(self, parent, periodic: dict | None, on_periodic):
        self.on_periodic = on_periodic
        self._texts = {**reps.periodic_texts(), **(periodic or {})}
        self.window = None        # PeriodicWindow, while open
        self._names = {self.ANNOTATED: C.REPS_ANNOTATED_ROW, **C.REPS_METHODS}
        pad = C.UI_PADDING
        self.frame = tk.LabelFrame(parent, text="Reps", padx=pad, pady=pad)
        self.btn_boxes = tk.Button(self.frame, text="Boxes", command=self.open_boxes)
        self.btn_boxes.pack(side=tk.TOP, anchor="w", pady=(0, pad))
        self.table = ttk.Treeview(self.frame, columns=("method", "reps", "detail"),
                                  show="headings", height=len(self._names),
                                  selectmode="none")
        # Widths from the text they hold, so that they fit at any font size.
        measure = tkfont.nametofont("TkDefaultFont").measure
        room = 4 * pad
        widths = {"method": max(measure(n) for n in self._names.values()) + room,
                  "reps": measure("Reps") + room,
                  "detail": measure("0" * C.REPS_TABLE_DETAIL_CHARS) + room}
        for column, title, anchor in (("method", "Method", "w"), ("reps", "Reps", "e"),
                                      ("detail", "Detail", "w")):
            self.table.heading(column, text=title, anchor=anchor)
            self.table.column(column, width=widths[column], anchor=anchor,
                              stretch=column == "detail")
        for key, name in self._names.items():
            self.table.insert("", tk.END, iid=key, values=(name, "-", ""))
        self.table.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def show(self, method: str, reps_text, detail: str = ""):
        """One method's row (or ANNOTATED): its reps (a number or a mark) and a few words."""
        self.table.item(method, values=(self._names[method], reps_text, detail))

    def show_counts(self, method: str, counts: dict | None, problem: str = "",
                    missing: str = ""):
        """A method's row from its counts ({row: reps}); None: none, with missing as detail."""
        if counts is None:
            self.show(method, "-", missing)
            return
        parts = [f"{name} {n}" for name, n in counts.items() if name != C.REPS_ROW and n]
        self.show(method, sum(counts.values()), problem or ", ".join(parts))

    # ------------------------------------------------------------------
    # The boxes, in their window
    # ------------------------------------------------------------------
    def open_boxes(self):
        if raise_open(self.window):
            return
        self.window = PeriodicWindow(self.frame, self._texts, self._entered)

    def _entered(self):
        self._texts = self.window.periodic.texts()
        self.on_periodic()

    def periodic_texts(self) -> dict:
        return dict(self._texts)

    def set_periodic(self, texts: dict):
        """Take Live's boxes, without calling on_periodic."""
        self._texts = {**self._texts, **texts}
        if self.window is not None and self.window.is_open:
            self.window.periodic.set_texts(self._texts)

    def periodic_values(self, say=None):
        """The boxes as a reps.Periodic; None, with say(why) told (and the box marked, if its
        window is open), if one is wrong."""
        if self.window is not None and self.window.is_open:
            return self.window.periodic.values(say)
        settings, key, why = reps.parse_periodic(self._texts)
        if settings is None and say is not None:
            say(f"Reps: {reps.PERIODIC_BOXES[key][0]}: {why}")
        return settings
