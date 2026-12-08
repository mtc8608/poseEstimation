"""
interface/components/epoch_plot.py

The curves of a training over its epochs, drawn by Tk on a canvas that fills its room and
follows its size: three panels, the train and validation loss and their parts (dashed); the
validation macro F1, AUROC and AUPRC; the validation AUPRC of each level-1 label, with the
macro AUPRC of each level bold. The kept epoch so far is a dotted line. A row is an epoch dict
of lib.learning.train. Used by the Train tab's TrainWindow and by the trial window of a
search (interface/components/search_window.py).
"""

import tkinter as tk
from tkinter import font as tkfont

import constants as C

FONT = ("TkDefaultFont", C.TRAIN_PLOT_FONT_PT)


class EpochPlot:
    """canvas: the Tk canvas, to be packed by the owner; show(rows) draws them."""

    def __init__(self, parent, size=C.TRAIN_PLOT_PX):
        self.size = size
        self.rows = []
        self.canvas = tk.Canvas(parent, width=size[0], height=size[1], bg="white",
                                highlightthickness=0)
        self.canvas.bind("<Configure>", self._resized)

    def show(self, rows):
        self.rows = rows
        self.draw()

    def _resized(self, event):
        self.size = (max(event.width, 1), max(event.height, 1))
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        if not self.rows:
            return
        _, h = self.size
        third = h / 3
        losses = []
        for split, colour in C.TRAIN_PLOT_COLOURS.items():
            for part, dash in C.TRAIN_PLOT_DASHES.items():
                losses.append((split + part, colour, dash, 3 if not part else 2,
                               split if not part else ""))
        self._panel(0, third, "Loss: total solid; label, smoothing, progress dashed", losses)
        scores = [(f"validation_{key}", colour, None, 3, name)
                  for key, (name, colour) in C.TRAIN_PLOT_SCORES.items()]
        self._panel(third, 2 * third, "Validation, macro", scores, (0.0, 1.0))
        level1 = sorted({k for r in self.rows for k in r
                         if k.startswith("validation_auprc:") and " > " not in k})
        labels = [(k, C.PLOT_PALETTE[i % len(C.PLOT_PALETTE)], None, 2, "")
                  for i, k in enumerate(level1)]
        levels = [(f"validation_level{d}_macro_auprc", colour, None, 4, f"level {d}")
                  for d, colour in enumerate(C.TRAIN_PLOT_LEVEL_COLOURS, start=1)]
        self._panel(2 * third, h, "Validation AUPRC, level-1 labels (thin), levels (bold)",
                    labels + levels, (0.0, 1.0))

    def _panel(self, top, bottom, title, series, fixed=None):
        """Lines of series, (key, colour, dash, width, legend), between top and bottom."""
        c, (w, _) = self.canvas, self.size
        font = tkfont.Font(font=FONT)         # its size on this screen
        line = font.metrics("linespace")
        points = {key: [(r["epoch"], r[key]) for r in self.rows
                        if isinstance(r.get(key), (int, float))] for key, *_ in series}
        values = [v for p in points.values() for _, v in p]
        lo, hi = fixed if fixed else (min(values, default=0.0), max(values, default=1.0))
        hi = hi if hi > lo else lo + 1
        m = max(font.measure(f"{v:.3g}") for v in (lo, hi)) + 8
        y0, y1 = top + line + 6, bottom - line - 2
        c.create_text(m, top + 2, text=title, anchor="nw", font=FONT)
        if not values:
            return
        last = max(r["epoch"] for r in self.rows)

        def at(epoch, value):
            return (m + (w - m - 8) * ((epoch - 1) / max(last - 1, 1)),
                    y1 - (value - lo) / (hi - lo) * (y1 - y0))
        c.create_line(m, y1, w - 8, y1)
        c.create_line(m, y0, m, y1)
        c.create_text(m - 4, y0, text=f"{hi:.3g}", anchor="e", font=FONT)
        c.create_text(m - 4, y1, text=f"{lo:.3g}", anchor="e", font=FONT)
        c.create_text(w - 8, y1 + 2, text=f"epoch {last}", anchor="ne", font=FONT)
        legend = 0
        for key, colour, dash, width, name in series:
            xy = [p for e, v in points[key] for p in at(e, v)]
            if len(xy) > 2:
                c.create_line(*xy, fill=colour, width=width, dash=dash or ())
            elif xy:
                c.create_oval(xy[0] - 3, xy[1] - 3, xy[0] + 3, xy[1] + 3, fill=colour,
                              outline=colour)
            if name and points[key]:
                c.create_text(w - 8, y0 + line * legend, text=name, fill=colour, anchor="ne",
                              font=FONT)
                legend += 1
        best = next((r for r in reversed(self.rows) if r.get("best")), None)
        if best is not None:                 # the epoch kept so far
            x, _ = at(best["epoch"], lo)
            c.create_line(x, y0, x, y1, dash=(2, 3), fill="grey50")
