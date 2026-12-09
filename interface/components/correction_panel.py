"""
interface/components/correction_panel.py

The Correction panel of the Replay tab: the parameters of correcting poses
(lib.modeling.kinematics.Correction), in two CorrectionWindows, one per model, opened by the
tab's "Kinematic model" and "Physical model" buttons. They are the Settings fields of the tabs
settings.CORRECTION_TABS, so settings.py checks and stores them. Both windows edit one set of
values: Reset, Reanalyze and Save as default take those of both. What is typed here counts
for the open take only, until Save as default.
"""

import tkinter as tk

import constants as C
import settings
from interface.components.widgets import Popup, check_form, clear_marks, raise_open
from lib.modeling.kinematics import Correction

FIELDS = [f for f in settings.FIELDS if f.tab in settings.CORRECTION_TABS]


class CorrectionPanel:
    """on_reanalyze(), on_save(values) and on_floor() (fit the take's floor again) are called
    by the buttons, values by field key. vars holds every field's variable, by key."""

    def __init__(self, parent, on_reanalyze, on_save, on_floor):
        self.on_save = on_save
        self.vars, self.entries = {}, {}
        for field in FIELDS:     # those not shown are set by the tab's radios
            self.vars[field.key] = (tk.BooleanVar(parent) if field.kind == "bool"
                                    else tk.StringVar(parent))
        self.windows = {tab: CorrectionWindow(parent, tab, self, on_reanalyze, on_floor)
                        for tab in settings.CORRECTION_TABS}
        self.reset()

    def open(self, tab: str):
        """Show the window of one model's parameters."""
        raise_open(self.windows[tab])

    def set_state(self, can_run: bool, can_save: bool):
        for window in self.windows.values():
            window.set_state(can_run, can_save)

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

    def _error(self, text: str):
        """Say text in both windows: a wrong value may be in the other one."""
        for window in self.windows.values():
            window.error.config(text=text)

    def _clear(self):
        self._error("")
        clear_marks(self.entries)

    def values(self) -> dict | None:
        """The checked values by field key, None if any is wrong; those are marked."""
        self._clear()
        values, errors, text = check_form(
            FIELDS, settings.parse, {key: var.get() for key, var in self.vars.items()},
            self.entries)
        self._error(text)
        return None if errors else values

    def correction(self) -> Correction | None:
        values = self.values()
        return None if values is None else Correction.of(values)

    def save(self):
        values = self.values()
        if values is not None:
            problem = self.on_save(values)
            self._error(problem or "")


class CorrectionWindow(Popup):
    """
    The fields of one tab of settings.CORRECTION_TABS, in a window that blocks nothing, with
    the panel's buttons; Smoother only in the first (kinematic) one, whose values it sets. It is
    made once and only hidden when closed, so what was typed stays for the open take.
    """

    def __init__(self, parent, tab, panel, on_reanalyze, on_floor):
        super().__init__(parent, tab)
        pad = C.UI_PADDING
        frame = tk.Frame(self.win, padx=pad, pady=pad)
        frame.pack(fill=tk.BOTH, expand=True)
        form = tk.Frame(frame)
        form.pack(side=tk.TOP, fill=tk.X)
        form.columnconfigure(0, weight=1)
        for row, field in enumerate(f for f in FIELDS if f.tab == tab and f.shown):
            tk.Label(form, text=field.label, anchor="w").grid(row=row, column=0, sticky="we")
            var = panel.vars[field.key]
            if field.kind == "bool":
                tk.Checkbutton(form, variable=var).grid(row=row, column=1, sticky="w")
            else:
                entry = tk.Entry(form, textvariable=var, width=9)
                entry.grid(row=row, column=1, sticky="w")
                panel.entries[field.key] = entry
        self.error = tk.Label(frame, fg="red", anchor="w", justify=tk.LEFT, wraplength=330)
        self.error.pack(side=tk.TOP, fill=tk.X)
        buttons = tk.Frame(frame)
        buttons.pack(side=tk.TOP, fill=tk.X)
        self.btn_run = tk.Button(buttons, text="Reanalyze", command=on_reanalyze)
        row = [self.btn_run, tk.Button(buttons, text="Reset", command=panel.reset)]
        if tab == settings.CORRECTION_TABS[0]:
            row.append(tk.Button(buttons, text="Smoother", command=panel.smoother))
        self.btn_save = tk.Button(buttons, text="Save as default", command=panel.save)
        for button in (*row, self.btn_save):
            button.pack(side=tk.LEFT, padx=(0, pad))
        self.btn_floor = tk.Button(frame, text="Recompute floor", command=on_floor)
        self.btn_floor.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        self.win.withdraw()

    def set_state(self, can_run: bool, can_save: bool):
        self.btn_run.config(state=tk.NORMAL if can_run else tk.DISABLED)
        self.btn_floor.config(state=tk.NORMAL if can_run else tk.DISABLED)
        self.btn_save.config(state=tk.NORMAL if can_save else tk.DISABLED)

    def close(self):
        self.win.withdraw()
