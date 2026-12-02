"""
interface/components/playback_card.py

PlaybackCard: the Playback card of the tabs that play a take whole (interface/tabs/replay_tab.py
and interface/tabs/population_tab.py), in a row of cards:

    +- Playback -----------------------------------------+
    |  [|<] [<] [Play] [>] [>|]               3.2 / 11 s  |   the tab's own buttons
    |  ------------o-----------------------               |   its Timeline
    |  [x] Loop   Speed ----o----   1.0x                  |
    +-----------------------------------------------------+

The speed has a mark at 1x; a double click on it goes back to that.
"""

import tkinter as tk

import constants as C


class PlaybackCard:
    """
    cards: the row of cards it is the first of. on_speed(speed) is called when the speed
    changes. The tab puts its buttons in frame, then calls finish with its timeline.
    """

    def __init__(self, parent, on_speed):
        pad = C.UI_PADDING
        self.on_speed = on_speed
        self.cards = tk.Frame(parent)
        self.cards.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.frame = tk.LabelFrame(self.cards, text="Playback")
        self.frame.pack(side=tk.LEFT, fill=tk.Y)
        self.loop = tk.BooleanVar(self.frame, value=True)

    def finish(self, timeline):
        """Below the buttons: the timeline, Loop and the speed."""
        pad = C.UI_PADDING
        timeline.canvas.pack(in_=self.frame, side=tk.TOP, fill=tk.X, padx=pad)
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X)
        tk.Checkbutton(row, text="Loop", variable=self.loop).pack(side=tk.LEFT, padx=pad)
        self._speed_slider(row)

    def _speed_slider(self, parent):
        least, most, step = C.REPLAY_SPEED
        tk.Label(parent, text="Speed").pack(side=tk.LEFT, padx=(3 * C.UI_PADDING, 0))
        column = tk.Frame(parent)
        column.pack(side=tk.LEFT, padx=C.UI_PADDING)
        self.speed_scale = tk.Scale(column, orient=tk.HORIZONTAL, from_=least, to=most,
                                    resolution=step, showvalue=False,
                                    length=C.REPLAY_SPEED_SLIDER_PX, command=self._moved)
        self.speed_scale.pack(side=tk.TOP)
        marks = tk.Canvas(column, width=C.REPLAY_SPEED_SLIDER_PX, highlightthickness=0)
        text = marks.create_text(0, 4, text="1x", anchor="n")
        line = marks.create_line(0, 0, 0, 4)
        marks.config(height=marks.bbox(text)[3])
        marks.pack(side=tk.TOP, fill=tk.X)

        def place(_event):      # the scale knows where its values are once it is shown
            x = self.speed_scale.coords(1.0)[0]
            marks.coords(text, x, 4)
            marks.coords(line, x, 0, x, 4)
        self.speed_scale.bind("<Configure>", place)
        self.speed_label = tk.Label(parent, width=5, font=("monospace", 10))
        self.speed_label.pack(side=tk.LEFT)
        self.speed_scale.bind("<Double-Button-1>", self.reset_speed)
        self.reset_speed()

    def _moved(self, value):
        speed = float(value)
        self.on_speed(speed)
        self.speed_label.config(text=f"{speed:.1f}x")

    def reset_speed(self, _event=None):
        """Back to 1x."""
        self.speed_scale.set(1.0)
        self._moved(1.0)
        return "break"          # the scale would also move by the click
