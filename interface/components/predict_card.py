"""
interface/components/predict_card.py

The Predict card of the Replay and the Live tab: which trained movement model (Train tab,
lib/learning/predict.py) labels the poses, and how.

    +- Predict ----------------------+
    | [model_006           v]        |
    | Threshold [0.5 ]  [x] Tuned    |
    | Hold frames [5   ]             |
    | Every [1   ]  [ ] On           |   Live only
    | [Predict] [Clear]              |   Replay only, the tab's buttons
    +--------------------------------+

Tuned (on at the start) uses the model's own threshold per label, tuned on Validation when it
was trained; untick it to give one fixed Threshold for all. Hold frames: the least frames a
label is kept before another may follow. Every: the model runs on every Nth frame, the label
held between. On: Live predicts while it is ticked. The models are read again each time the box
opens. Each card has its own values; the tab stores them if it keeps them.
"""

import tkinter as tk
from tkinter import ttk

import constants as C
from lib.common.values import parse_number
from lib.learning import train
from interface.components.widgets import clear_marks, mark


class PredictCard:
    """
    live: with Every and On (Live), else with a row for the tab's buttons (self.buttons).
    start: the values to start with, as state() gives them (missing: the defaults).
    on_change() is called when the model, Tuned or On changes, or a number is entered.
    """

    def __init__(self, parent, live: bool = False, start: dict | None = None, on_change=None):
        start = start or {}
        self.live, self.on_change = live, on_change
        self.models = {}          # name shown -> folder of a trained model
        pad = C.UI_PADDING
        self.frame = tk.LabelFrame(parent, text="Predict", padx=pad, pady=pad)
        self.model_box = ttk.Combobox(self.frame, state="readonly", width=22,
                                      postcommand=self._list_models)
        self.model_box.bind("<<ComboboxSelected>>", lambda _e: self._changed())
        self.model_box.pack(side=tk.TOP, anchor="w")
        grid = tk.Frame(self.frame)
        grid.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        rows = [("threshold", "Threshold", f"{C.TRAIN_THRESHOLD:g}"),
                ("hold", "Hold frames", str(C.PREDICT_HOLD_FRAMES))]
        if live:
            rows.append(("every", "Every", str(C.PREDICT_EVERY_FRAMES)))
        self.boxes = {}
        for row, (key, label, default) in enumerate(rows):
            tk.Label(grid, text=label).grid(row=row, column=0, sticky="w")
            box = tk.Entry(grid, width=6)
            box.insert(0, str(start.get(key, default)))
            box.grid(row=row, column=1, sticky="w", padx=pad)
            if live:
                box.bind("<Return>", lambda _e: self._changed())
                box.bind("<FocusOut>", lambda _e: self._changed())
            self.boxes[key] = box
        self.tuned = tk.BooleanVar(value=bool(start.get("tuned", True)))
        tk.Checkbutton(grid, text="Tuned", variable=self.tuned, command=self._tuned).grid(
            row=0, column=2, sticky="w")
        self.on = tk.BooleanVar(value=bool(start.get("on", False)) if live else False)
        self.chk_on = None
        self.buttons = None
        if live:
            self.chk_on = tk.Checkbutton(grid, text="On", variable=self.on,
                                         command=self._changed)
            self.chk_on.grid(row=2, column=2, sticky="w")
        else:
            self.buttons = tk.Frame(self.frame)
            self.buttons.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        self._list_models()
        if start.get("model") in self.models:
            self.model_box.set(start["model"])
        self._tuned_boxes()

    def _list_models(self):
        """The trained models in the box, read again each time it opens."""
        self.models = {p.name: p for p, _, _ in train.trained()}
        self.model_box.config(values=list(self.models))
        if self.model_box.get() not in self.models:
            self.model_box.set(next(iter(self.models), ""))

    def _tuned_boxes(self):
        self.boxes["threshold"].config(state=tk.DISABLED if self.tuned.get() else tk.NORMAL)

    def _tuned(self):
        self._tuned_boxes()
        self._changed()

    def _changed(self):
        if self.on_change is not None:
            self.on_change()

    def folder(self):
        """The folder of the chosen model, None if there is none."""
        return self.models.get(self.model_box.get())

    def values(self, say) -> dict | None:
        """
        {"threshold": None (Tuned) or a number, "hold": frames, "every": frames (1 on
        Replay)}; None, with the wrong box marked and say(text) told why, if one is wrong.
        """
        clear_marks(self.boxes)
        values = {"threshold": None, "every": 1}
        checks = {"hold": (1, C.PREDICT_HOLD_MAX, True)}
        if self.live:
            checks["every"] = (1, C.PREDICT_EVERY_MAX, True)
        if not self.tuned.get():
            checks["threshold"] = (0, 1, False)
        for key, (lo, hi, whole) in checks.items():
            try:
                values[key] = parse_number(self.boxes[key].get(), lo, hi, whole)
            except ValueError as err:
                mark(self.boxes[key])
                say(f"Not predicted: {key}: {err}")
                return None
        return values

    def state(self) -> dict:
        """What is in the card, to store and to start with again."""
        out = {"model": self.model_box.get(), "tuned": self.tuned.get(),
               **{key: box.get() for key, box in self.boxes.items()}}
        if self.live:
            out["on"] = self.on.get()
        return out

    def set_state(self, usable: bool):
        """Live: whether On can be ticked (it stays as it is, but greyed out)."""
        if self.chk_on is not None:
            self.chk_on.config(state=tk.NORMAL if usable else tk.DISABLED)
