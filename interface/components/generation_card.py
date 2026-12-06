"""
interface/components/generation_card.py

The card of how generated subjects are made, on the Population and Dataset tabs
(interface/tabs/population_tab.py, interface/tabs/dataset_tab.py):

    +- Generate ------------------------------------------+
    |  Sex [male v]                                        |
    |  [buttons of the tab, if any]                        |
    |  Amplitude ±  [0.05] fraction, 1 = 100%  each joint  |
    |  ...          a box per C.GENERATED_VARIATIONS        |
    |  0 = off                                             |
    +------------------------------------------------------+

The sex is that of kinematics.draw_subject; the boxes are the limits of the movement's noise,
kinematics.Variation (vary_movement draws within them). Nothing is generated here.
"""

import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

import constants as C
from lib.common.values import parse_number
from lib.modeling import kinematics
from interface.components.widgets import check_form


class GenerationCard:
    """
    sex_choices: those of the Sex box, the first one to start with. buttons: (text, command)
    pairs, placed under it; self.buttons holds them by their text.
    """

    def __init__(self, parent, title="Generate", sex_choices=C.GENERATED_SEX_CHOICES,
                 buttons=()):
        pad = C.UI_PADDING
        self.sex_choices = tuple(sex_choices)
        self.frame = tk.LabelFrame(parent, text=title, padx=pad, pady=pad)
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, anchor="w")
        tk.Label(row, text="Sex").pack(side=tk.LEFT)
        self.sex = tk.StringVar(self.frame, value=self.sex_choices[0])
        ttk.Combobox(row, textvariable=self.sex, values=self.sex_choices, width=8,
                     state="readonly").pack(side=tk.LEFT, padx=pad)
        self.buttons = {}
        for k, (text, command) in enumerate(buttons):
            button = tk.Button(self.frame, text=text, width=10, command=command)
            button.pack(side=tk.TOP, anchor="w", pady=(pad, 0) if k == 0 else 0)
            self.buttons[text] = button
        grid = tk.Frame(self.frame)
        grid.pack(side=tk.TOP, anchor="w")
        self.fields = [SimpleNamespace(key=key, label=label, lo=lo, hi=hi)
                       for key, (label, _, lo, hi, *_) in C.GENERATED_VARIATIONS.items()]
        self.boxes = {}
        grey = ("TkDefaultFont", 8)
        for row, (key, (label, start, _, _, unit, text)) in enumerate(
                C.GENERATED_VARIATIONS.items()):
            tk.Label(grid, text=label).grid(row=row, column=0, sticky="w")
            box = tk.Entry(grid, width=5)
            box.insert(0, f"{start:g}")
            box.grid(row=row, column=1, sticky="w", padx=pad)
            self.boxes[key] = box
            tk.Label(grid, text=unit).grid(row=row, column=2, sticky="w")
            tk.Label(grid, text=text, font=grey, fg="grey30").grid(
                row=row, column=3, sticky="w", padx=(pad, 0))
        tk.Label(self.frame, text="0 = off", font=grey, fg="grey30") \
            .pack(side=tk.TOP, anchor="w")

    def set_sex(self, sex):
        """Choose a sex; one that is not among the choices picks the first."""
        self.sex.set(sex if sex in self.sex_choices else self.sex_choices[0])

    def set_variation(self, values: dict):
        """Put noise limits (fields of kinematics.Variation -> number) in their boxes."""
        for key, value in values.items():
            if key in self.boxes:
                self.boxes[key].delete(0, tk.END)
                self.boxes[key].insert(0, f"{value:g}")

    def variation(self) -> tuple[kinematics.Variation | None, str]:
        """(the noise the boxes say, ""), or (None, what is wrong); bad boxes are marked."""
        values, _, text = check_form(
            self.fields, lambda f, raw: parse_number(raw, f.lo, f.hi),
            {key: box.get() for key, box in self.boxes.items()}, self.boxes)
        return (None, text) if text else (kinematics.Variation(**values), "")
