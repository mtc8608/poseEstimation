"""
interface/components/overlay_card.py

The Overlay card of the Replay and the Live tab: what is written on the video.

    +- Overlay ----------+
    | [x] Predicted poses|
    | [x] Annotations    |   only the ticks of the keys asked for
    | [x] Orientation    |
    | Text (px) [ 18 ]   |
    +--------------------+

A tick per key of C.REPLAY_OVERLAYS asked for; the ticks are one set, kept in settings.json, so
every card shows the same ones. Text (px) is the height of all text on the videos: the Settings
field "Overlay text height", saved as it is.

    OverlayCard      the card
    predicted_lines  the "pose 2: ArmsCross" lines of the labels at a frame
"""

import tkinter as tk

import constants as C
import settings
from interface.components.widgets import clear_marks, mark


def predicted_lines(levels, found: dict) -> list[str]:
    """A line per level predicted, its own part of the label found there (level -> label
    path), "-" where none was."""
    return [f"pose {level}: " + (found[level][-1] if found.get(level) else "-")
            for level in levels]


class OverlayCard:
    """
    keys: those of C.REPLAY_OVERLAYS to show. ticks: key -> bool to start with (missing:
    ticked). on_overlay(ticks) stores the ticks (all of them), on_save(values) Settings fields by
    key; both return a text if they cannot. say(text) shows a text, refresh() draws again.
    """

    def __init__(self, parent, keys, ticks: dict, on_overlay, on_save, say, refresh):
        self.on_overlay, self.on_save, self.say, self.refresh = on_overlay, on_save, say, refresh
        self.locked = False       # the Settings window is open
        self.ticks = {key: tk.BooleanVar(value=ticks.get(key, True)) for key in C.REPLAY_OVERLAYS}
        pad = C.UI_PADDING
        self.frame = tk.LabelFrame(parent, text="Overlay", padx=pad, pady=pad)
        for key in keys:
            tk.Checkbutton(self.frame, text=C.REPLAY_OVERLAYS[key], variable=self.ticks[key],
                           command=self._changed).pack(side=tk.TOP, anchor="w")
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        tk.Label(row, text="Text (px)").pack(side=tk.LEFT)
        self.font_box = tk.Entry(row, width=5)
        self.font_box.pack(side=tk.LEFT, padx=pad)
        self.font_box.bind("<Return>", lambda _e: self._font_changed())
        self.font_box.bind("<FocusOut>", lambda _e: self._font_changed())
        self._show_font()

    def on(self, key: str) -> bool:
        return self.ticks[key].get()

    def show(self, ticks: dict):
        """Take the ticks another card stored, and the text height."""
        for key, var in self.ticks.items():
            var.set(ticks.get(key, True))
        self._show_font()

    def _show_font(self):
        self.font_box.delete(0, tk.END)
        self.font_box.insert(0, str(C.FONT_HEIGHT_PX))

    def _font_changed(self):
        """The text height was typed: check it, store it as the Settings field, draw again."""
        if self.locked or self.font_box.get().strip() == str(C.FONT_HEIGHT_PX):
            return
        field = next(f for f in settings.FIELDS if f.const == "FONT_HEIGHT_PX")
        clear_marks({"font": self.font_box})
        try:
            value = settings.parse(field, self.font_box.get())
        except ValueError as err:
            mark(self.font_box)
            self.say(f"Text (px): {err}")
            return
        problem = self.on_save({field.key: value})
        if problem:
            self.say(problem)
            return
        self.say(f"Text height {value} px")
        self.refresh()

    def _changed(self):
        """A tick changed: store the ticks and draw the frame again."""
        problem = self.on_overlay({key: var.get() for key, var in self.ticks.items()})
        if problem:
            self.say(problem)
        self.refresh()

    def lock(self, locked: bool):
        """The Settings window is open or not: both must not store the text height."""
        self.locked = locked
        if not locked:
            self._show_font()        # it may have changed there
            clear_marks({"font": self.font_box})
        self.font_box.config(state=tk.DISABLED if locked else tk.NORMAL)
