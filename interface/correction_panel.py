"""
interface/correction_panel.py

The Correction panel of the Replay tab: the parameters of correcting poses
(lib.kinematics.Correction). They are the Settings fields of the tab "Correction", so
settings.py checks and stores them. What is typed here counts for the open take only,
until Save as default.
"""

import tkinter as tk

import constants as C
import settings
from interface.settings_window import ERROR_BG
from lib.kinematics import Correction

FIELDS = [f for f in settings.FIELDS if f.tab == "Correction"]


class CorrectionPanel:
    """on_reanalyze() and on_save(values) are called by the buttons, values by field key."""

    def __init__(self, parent, on_reanalyze, on_save):
        self.on_save = on_save
        pad = C.UI_PADDING
        self.frame = tk.Frame(parent, padx=pad, pady=pad)
        form = tk.Frame(self.frame)
        form.pack(side=tk.TOP, fill=tk.X)
        form.columnconfigure(0, weight=1)
        self.vars, self.entries = {}, {}
        for row, field in enumerate(FIELDS):
            tk.Label(form, text=field.label, anchor="w").grid(row=row, column=0, sticky="we")
            if field.kind == "bool":
                var = tk.BooleanVar(form)
                tk.Checkbutton(form, variable=var).grid(row=row, column=1, sticky="w")
            else:
                var = tk.StringVar(form)
                entry = tk.Entry(form, textvariable=var, width=9)
                entry.grid(row=row, column=1, sticky="w")
                self.entries[field.key] = entry
                self.plain = entry.cget("bg")
            self.vars[field.key] = var
        self.error = tk.Label(self.frame, fg="red", anchor="w", justify=tk.LEFT, wraplength=330)
        self.error.pack(side=tk.TOP, fill=tk.X)
        buttons = tk.Frame(self.frame)
        buttons.pack(side=tk.TOP, fill=tk.X)
        self.btn_run = tk.Button(buttons, text="Reanalyze", command=on_reanalyze)
        self.btn_reset = tk.Button(buttons, text="Reset", command=self.reset)
        self.btn_smoother = tk.Button(buttons, text="Smoother", command=self.smoother)
        self.btn_save = tk.Button(buttons, text="Save as default", command=self._save)
        for button in (self.btn_run, self.btn_reset, self.btn_smoother, self.btn_save):
            button.pack(side=tk.LEFT, padx=(0, pad))
        self.reset()

    def set_state(self, can_run: bool, can_save: bool):
        self.btn_run.config(state=tk.NORMAL if can_run else tk.DISABLED)
        self.btn_save.config(state=tk.NORMAL if can_save else tk.DISABLED)

    def fill(self, values: dict):
        """Put values in the form, by field key."""
        for field in FIELDS:
            value = values[field.key]
            self.vars[field.key].set(value if field.kind == "bool" else f"{value:g}")
        self._clear()

    def reset(self):
        """The saved values."""
        self.fill(settings.current())

    def smoother(self):
        """The suggested smoother values; nothing is calculated yet."""
        self.fill({**settings.current(), **C.CORRECTION_SMOOTHER})

    def _clear(self):
        self.error.config(text="")
        for entry in self.entries.values():
            entry.config(bg=self.plain)

    def values(self) -> dict | None:
        """The checked values by field key, None if one is wrong, which is then marked."""
        self._clear()
        out = {}
        for field in FIELDS:
            try:
                out[field.key] = settings.parse(field, self.vars[field.key].get())
            except ValueError as err:
                self.entries[field.key].config(bg=ERROR_BG)
                self.error.config(text=f"{field.label}: {err}")
                return None
        return out

    def correction(self) -> Correction | None:
        values = self.values()
        return None if values is None else Correction.of(values)

    def _save(self):
        values = self.values()
        if values is not None:
            problem = self.on_save(values)
            self.error.config(text=problem or "")
