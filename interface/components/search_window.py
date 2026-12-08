"""
interface/components/search_window.py

The window of a hyperparameter search of the Train tab (lib/learning/search.py), a
ProgressWindow that blocks nothing:

    +--------------------------------------------------------------+
    |  best validation loss of each trial, by trial number          |
    |  (complete, running, pruned and failed; the best so far)      |
    +--------------------------------------------------------------+
    |  t001  gpu  complete  8 epochs  0.0923  F1 0.556  lr ...      |
    |  ...                                                          |
    +--------------------------------------------------------------+
    |  bar, status   [Results (loss)] [Load (loss)] [Results (F1)] [Load (F1)] [Stop] [Cancel] |

A trial dict is the entry of study.json that search yields when it changes. Stop starts no
new trial and lets the running ones finish with their best epoch (on_stop(), Worker.finish);
Cancel cancels the running ones. However it ends, the search keeps only the best trial by
validation loss and the best by Validation F1. It stays open at the end, with Results and Load
(on_load(folder of the trial)) for each of the two, one pair if they are the same trial.
"""

import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont

import constants as C
from interface.components.results_window import open_results
from interface.components.widgets import ProgressWindow, RowList
from lib.common.values import read_json

FONT = ("TkDefaultFont", C.TRAIN_PLOT_FONT_PT)


def _value(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


class SearchWindow(ProgressWindow):

    def __init__(self, parent, title, steps, on_end, on_stop, on_load):
        self.on_stop, self.on_load = on_stop, on_load
        self.stopping = False         # Stop was pressed
        self.trials = {}              # number -> its latest dict
        self.redraw = None            # the pending redraw
        super().__init__(parent, title, steps, on_end=on_end)

    def _above(self):
        self.size = C.SEARCH_PLOT_PX
        self.plot = tk.Canvas(self.win, width=self.size[0], height=self.size[1], bg="white",
                              highlightthickness=0)
        self.plot.bind("<Configure>", self._resized)
        self.table_frame = tk.Frame(self.win, relief=tk.SUNKEN, borderwidth=1)
        self.table = RowList(self.table_frame, C.SEARCH_TABLE_ROWS)

    def _below(self):
        """Stop and Cancel; the plot takes the room left, so it is packed last."""
        pad = C.UI_PADDING
        self.bar.pack_forget()
        self.status.pack_forget()
        self.buttons_row = tk.Frame(self.win)
        self.buttons_row.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=pad)
        self.btn = tk.Button(self.buttons_row, text="Cancel", width=10, command=self.close)
        self.btn.pack(side=tk.RIGHT)
        self.btn_stop = tk.Button(self.buttons_row, text="Stop", width=10, command=self.stop)
        self.btn_stop.pack(side=tk.RIGHT, padx=pad)
        self.status.config(wraplength=0, font=FONT)
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=pad)
        self.bar.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=pad)
        self.table_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=pad)
        self.plot.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)

    def stop(self):
        """Start no new trial; the running ones finish with their best epoch."""
        self.stopping = True
        self.btn_stop.config(state=tk.DISABLED)
        self.on_stop()
        self.status.config(text="Stopping: no new trials; the running ones keep their best epoch")

    def _resized(self, event):
        self.size = (max(event.width, 1), max(event.height, 1))
        self._draw_plot()

    def _log(self, lines):
        for trial in lines:
            self.trials[trial["number"]] = trial
        if self.redraw is None:
            self.redraw = self.win.after(C.SEARCH_REDRAW_MS, self._draw)

    def _draw(self):
        self.redraw = None
        if not self.is_open:
            return
        self._draw_plot()
        self._draw_table()

    def _draw_table(self):
        rows = {}
        for n, t in sorted(self.trials.items()):
            loss = f"{t['value']:.4f}" if t["value"] is not None else "-"
            f1 = f"F1 {t['f1']:.3f}" if t.get("f1") is not None else ""
            params = "   ".join(f"{k} {_value(v)}" for k, v in t["params"].items())
            rows[n] = (f"{t['name']}   {t.get('device', ''):<3}  {t['state']:<9}  "
                       f"{t['epochs']:>3} epochs   {loss}  {f1}   "
                       f"{params}" + (f"   {t['error']}" if t["error"] else ""))
        self.table.show(rows, [])

    def _draw_plot(self):
        c = self.plot
        c.delete("all")
        w, h = self.size
        font = tkfont.Font(font=FONT)
        line = font.metrics("linespace")
        c.create_text(8, 4, anchor="nw", font=FONT,
                      text="Best validation loss of each trial: complete (blue), running "
                           "(green), pruned and failed (grey and red crosses); the best so far; "
                           "the best Validation F1 ringed (purple)")
        points = [(n, t["value"], t["state"]) for n, t in sorted(self.trials.items())
                  if t["value"] is not None]
        if not points:
            return
        lo = min(v for _, v, _ in points)
        hi = max(v for _, v, _ in points)
        hi = hi if hi > lo else lo + 1
        last = max(self.trials)
        m = max(font.measure(f"{v:.3g}") for v in (lo, hi)) + 12
        y0, y1 = 4 + 2 * line, h - line - 6

        def at(n, v):
            return (m + (w - m - 16) * ((n - 1) / max(last - 1, 1)),
                    y1 - (v - lo) / (hi - lo) * (y1 - y0))
        c.create_line(m, y1, w - 8, y1)
        c.create_line(m, y0, m, y1)
        c.create_text(m - 4, y0, text=f"{hi:.3g}", anchor="e", font=FONT)
        c.create_text(m - 4, y1, text=f"{lo:.3g}", anchor="e", font=FONT)
        c.create_text(w - 8, y1 + 2, text=f"trial {last}", anchor="ne", font=FONT)
        best, steps = None, []
        for n, v, state in points:
            x, y = at(n, v)
            colour = C.SEARCH_PLOT_COLOURS.get(state, C.SEARCH_PLOT_COLOURS["pruned"])
            if state in ("complete", "running"):
                c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=colour, outline=colour)
            else:
                c.create_line(x - 4, y - 4, x + 4, y + 4, fill=colour, width=2)
                c.create_line(x - 4, y + 4, x + 4, y - 4, fill=colour, width=2)
            if state == "complete" and (best is None or v < best):
                best = v
            if best is not None:
                steps.append(at(n, best))
        f1s = [(n, t) for n, t in self.trials.items()
               if t["state"] == "complete" and t.get("f1") is not None and t["value"] is not None]
        if f1s:
            n, t = max(f1s, key=lambda p: p[1]["f1"])
            x, y = at(n, t["value"])
            c.create_oval(x - 8, y - 8, x + 8, y + 8, outline=C.SEARCH_PLOT_COLOURS["best_f1"],
                          width=2)
        if len(steps) > 1:
            xy = []
            for (xa, ya), (xb, _) in zip(steps, steps[1:] + [steps[-1]]):
                xy += [xa, ya, xb, ya]
            c.create_line(*xy, fill=C.SEARCH_PLOT_COLOURS["best"], width=2)

    def _done(self):
        """Stays open, with Results and Load for the best trial by loss and by F1."""
        self.job = None
        self.bar.config(value=1.0)
        self._draw()
        result = self.result or {}
        best, best_f1 = result.get("best"), result.get("best_f1")
        try:
            stopped = read_json(Path(result["study"])).get("stopped", "end")
        except (OSError, ValueError, KeyError, TypeError):
            stopped = "end"
        names = (f"Best loss: {Path(best).name}" if best else "No trial completed") + (
            f"   best F1: {Path(best_f1).name}" if best_f1 else "")
        self.status.config(text=names + ("   (stopped by you)" if stopped == "user" else "")
                           + f"   Record: {result.get('study', '?')}")
        self._finished()
        pairs = [(best, "loss")] if best else []
        if best_f1 and best_f1 != best:
            pairs.append((best_f1, "F1"))
        elif best_f1 and pairs:
            pairs = [(best, "loss, F1")]
        pad = C.UI_PADDING
        for folder, what in reversed(pairs):        # packed from the right
            tk.Button(self.buttons_row, text=f"Load ({what})",
                      command=lambda f=folder: self.on_load(f)).pack(side=tk.RIGHT,
                                                                     padx=(0, pad))
            tk.Button(self.buttons_row, text=f"Results ({what})",
                      command=lambda f=folder: open_results(self.win.master, f)).pack(
                side=tk.RIGHT, padx=(0, pad))

    def _failed(self, err):
        super()._failed(err)
        self._finished()

    def _finished(self):
        self.btn.config(text="Close")
        self.btn_stop.config(state=tk.DISABLED)

    def close(self):
        if self.redraw is not None:
            try:
                self.win.after_cancel(self.redraw)
            except tk.TclError:
                pass
            self.redraw = None
        super().close()
