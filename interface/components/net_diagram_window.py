"""
interface/components/net_diagram_window.py

The diagram of the network set on the Train tab (interface/tabs/train_tab.py), in a window
of its own that stays open beside the tab and is drawn again on every change of the settings:

    +--------------------------------------------------------------------------------+
    |  TCN                                                                           |
    |            +            +                                                      |
    |  [Input]->[Input 1x1]->[Block 1]->[Block 2]-> ... ->[Heads]                    |
    |  params    params       params     params            params                    |
    |  [scroll bar]                                                                  |
    |  Total 52,366 parameters. The convolutions see 31 frames, this one included    |
    +--------------------------------------------------------------------------------+

Left to right; the two-stream GCN has a row per stream, joined at Fusion. An arc over a box
is its residual or skip. The boxes and counts are lib/learning/net_diagram.py's.
"""

import tkinter as tk
from tkinter import font as tkfont

import constants as C

PAD = 8              # inside a box, px
ARC = 14             # height of an arc over a box, px
INSET = 0.4          # an arc leaves and joins the arrows this fraction of the gap from the box


class NetDiagramWindow:
    """One per Train tab; show() draws a Diagram, or says why there is none."""

    def __init__(self, parent):
        self.win = tk.Toplevel(parent)
        self.win.title("Network diagram")
        w, h = C.NET_DIAGRAM_WINDOW_PX
        self.win.geometry(f"{w}x{h}")
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.open = True
        self.font = tkfont.Font(font=("TkDefaultFont", 8))
        self.bold = tkfont.Font(font=("TkDefaultFont", 9, "bold"))
        self.title = tk.Label(self.win, anchor="w", font=("TkDefaultFont", 10, "bold"))
        self.title.pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING, pady=(C.UI_PADDING, 0))
        self.note = tk.Label(self.win, anchor="w", justify=tk.LEFT)
        self.note.pack(side=tk.BOTTOM, fill=tk.X, padx=C.UI_PADDING, pady=C.UI_PADDING)
        across = tk.Scrollbar(self.win, orient=tk.HORIZONTAL)
        across.pack(side=tk.BOTTOM, fill=tk.X)
        down = tk.Scrollbar(self.win)
        down.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas = tk.Canvas(self.win, bg="white", highlightthickness=0,
                                xscrollcommand=across.set, yscrollcommand=down.set)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        across.config(command=self.canvas.xview)
        down.config(command=self.canvas.yview)

    def lift(self):
        self.win.deiconify()
        self.win.lift()

    def close(self):
        self.open = False
        self.win.destroy()

    def show(self, title: str, diagram, note: str):
        """diagram: a net_diagram.Diagram, or None, with note saying why."""
        self.title.config(text=title)
        self.canvas.delete("all")
        if diagram is None:
            self.note.config(text=note, fg="red")
            return
        total = f"Total {diagram.total:,} parameters"
        if not diagram.complete:
            total += ", without the heads: pick a dataset for its number of labels"
        self.note.config(text=f"{total}. {note}", fg="black")
        self._draw(diagram)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _height(self, box) -> int:
        lines = len(box.lines) + 1       # + the parameter count
        return (PAD * 2 + self.bold.metrics("linespace")
                + lines * self.font.metrics("linespace"))

    def _draw(self, diagram):
        bw, gap, row_gap = C.NET_DIAGRAM_BOX_W, C.NET_DIAGRAM_GAP, C.NET_DIAGRAM_ROW_GAP
        rows_h = [max(self._height(b) for b in row) for row in diagram.rows]
        y = PAD + ARC + self.font.metrics("linespace")
        ends = []                        # (x, y) of each row's last box's right middle
        for row, h in zip(diagram.rows, rows_h):
            x = PAD
            for i, box in enumerate(row):
                self._box(box, x, y + (h - self._height(box)) / 2)
                if i:
                    self._arrow(x - gap, y + h / 2, x, y + h / 2)
                if box.around:
                    self._arc(box.around, x - gap * INSET, x + bw + gap * INSET, y + h / 2,
                              y + (h - self._height(box)) / 2)
                x += bw + gap
            ends.append((x - gap, y + h / 2))
            y += h + row_gap + ARC
        if diagram.tail:
            x = max(e[0] for e in ends) + gap
            mid = (ends[0][1] + ends[-1][1]) / 2
            for i, box in enumerate(diagram.tail):
                h = self._height(box)
                self._box(box, x, mid - h / 2)
                if i == 0:
                    for ex, ey in ends:
                        self.canvas.create_line(ex, ey, x - gap / 2, ey, x - gap / 2, mid, x, mid,
                                                arrow=tk.LAST)
                else:
                    self._arrow(x - gap, mid, x, mid)
                if box.around:
                    self._arc(box.around, x - gap * INSET, x + bw + gap * INSET, mid, mid - h / 2)
                x += bw + gap
        bbox = self.canvas.bbox("all")
        if bbox:
            self.canvas.config(scrollregion=(0, 0, bbox[2] + PAD, bbox[3] + PAD))

    def _box(self, box, x, y):
        c, bw = self.canvas, C.NET_DIAGRAM_BOX_W
        h = self._height(box)
        c.create_rectangle(x, y, x + bw, y + h, fill=C.NET_DIAGRAM_COLOURS[box.kind],
                           outline="grey40")
        ty = y + PAD
        c.create_text(x + PAD, ty, text=box.title, anchor="nw", font=self.bold)
        ty += self.bold.metrics("linespace")
        params = "params ?" if box.params is None else f"params {box.params:,}"
        for line in box.lines + [params]:
            c.create_text(x + PAD, ty, text=line, anchor="nw", font=self.font,
                          fill="grey25" if line is params else "black")
            ty += self.font.metrics("linespace")

    def _arrow(self, x0, y0, x1, y1):
        self.canvas.create_line(x0, y0, x1, y1, arrow=tk.LAST)

    def _arc(self, text, x0, x1, y_mid, top):
        """From the arrow into a box, over it, to the arrow out of it."""
        y = top - ARC
        self.canvas.create_line(x0, y_mid, x0, y, x1, y, x1, y_mid, arrow=tk.LAST,
                                fill="grey30", dash=(3, 2))
        self.canvas.create_text((x0 + x1) / 2, y - 1, text=text, anchor="s", font=self.font,
                                fill="grey30")
