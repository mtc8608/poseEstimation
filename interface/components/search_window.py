"""
interface/components/search_window.py

The window of a hyperparameter search of the Train tab (lib/learning/search.py), a
ProgressWindow that blocks nothing:

    +--------------------------------------------------------------+
    |  Validation macro F1 of each trial (the objective; running    |
    |  and pruned: their best epoch's), by trial number, under a    |
    |  legend (complete, running, pruned, failed; the best so far;  |
    |  a ring round the least validation loss)                      |
    +--------------------------------------------------------------+
    |  [t1    ][t2    ][t3    ] ...  a box per trial, coloured by    |
    |  [0.0923][0.1141][      ]      state: its number, best         |
    |  [F1 .56][F1 .63][      ]      validation loss and F1          |
    +--------------------------------------------------------------+
    |  bar, status   [Results (loss)] [Load (loss)] [Results (F1)] [Load (F1)] [Stop] [Cancel] |

A trial dict is the entry of study.json that search yields when it changes; one sent after an
epoch also has "row", that epoch's dict of train, which the window keeps per trial. The grid
has a box per trial of the search (Models), queued until it starts, coloured by its state, the
best by loss and by F1 outlined, with its number, its best validation loss and its Validation
F1 on it; a box is as large as those three lines, the columns fill the window's width and
the rows past the grid's room scroll (C.SEARCH_GRID_*). A click on a
box shows that trial in the TrialWindow, one for the search, which closes with it: its state,
its sampled settings and the fixed ones (the Train tab's, the same for every trial), and its
curves over the epochs so far (EpochPlot), live while it runs. Stop starts no
new trial and lets the running ones finish with their best epoch (on_stop(), Worker.finish);
Cancel cancels the running ones. However it ends, the search keeps only the best trial by
validation loss and the best by Validation F1. It stays open at the end, with Results and Load
(on_load(folder of the trial)) for each of the two, one pair if they are the same trial.
"""

import math
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont

import constants as C
from interface.components.epoch_plot import EpochPlot
from interface.components.results_window import open_results
from interface.components.widgets import Popup, ProgressWindow, raise_open
from lib.common.values import read_json
from lib.learning import net_config

FONT = ("TkDefaultFont", C.TRAIN_PLOT_FONT_PT)


def _value(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def _f1(trial: dict):
    """A trial's Validation macro F1 as plotted: a complete one's (the objective), else the
    highest of its epochs so far; None if it has none."""
    if trial["state"] == "complete" and trial.get("f1") is not None:
        return trial["f1"]
    return trial.get("epoch_f1")


def _bests(trials: dict) -> tuple:
    """(number of the completed trial with the least validation loss, of the one with the
    highest Validation F1); None where there is none."""
    done = [(n, t) for n, t in trials.items() if t["state"] == "complete"]
    loss = [(n, t) for n, t in done if t["value"] is not None]
    f1 = [(n, t) for n, t in done if t.get("f1") is not None]
    return (min(loss, key=lambda p: p[1]["value"])[0] if loss else None,
            max(f1, key=lambda p: p[1]["f1"])[0] if f1 else None)


def _fixed(base: dict, searched) -> list[tuple[str, object]]:
    """(name, value) of the settings of base (a TrainSpec as dict) that the search does not
    sample, searched being the names of its dimensions; the device is the trial's own."""
    out = [(k, v) for k, v in base.items()
           if k not in ("name", "dataset", "net", "device") and k not in searched]
    net = net_config.net_of(base)
    for _, f in net_config.fields(base["kind"]):
        dotted = ".".join(str(k) for k in f.path)
        section = (f"{f.path[-2]}.{f.path[-1]}" if len(f.path) > 1
                   and f.path[-2] in ("conv", "graph") else None)
        if dotted in searched or section in searched:
            continue
        try:
            out.append((dotted, net_config.get(net, f.path)))
        except (KeyError, TypeError):
            pass
    return out


class TrialWindow(Popup):
    """One trial of a search: what it is, its settings and its curves; show() changes it."""

    def __init__(self, parent):
        super().__init__(parent, "Trial")
        pad = C.UI_PADDING
        w, _ = C.SEARCH_TRIAL_PX
        tk.Button(self.win, text="Close", width=10, command=self.close).pack(
            side=tk.BOTTOM, anchor="e", padx=pad, pady=pad)
        self.head = tk.Label(self.win, anchor="w", justify=tk.LEFT, font=FONT, wraplength=w)
        self.head.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.searched = tk.Label(self.win, anchor="w", justify=tk.LEFT, font=FONT, wraplength=w)
        self.searched.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.fixed = tk.Label(self.win, anchor="w", justify=tk.LEFT, font=FONT, wraplength=w,
                              fg="grey40")
        self.fixed.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.figure = EpochPlot(self.win, C.SEARCH_TRIAL_PX)
        self.figure.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        self.win.bind("<Configure>", self._resized, add="+")

    def _resized(self, event):
        if event.widget is self.win:
            room = max(event.width - 2 * C.UI_PADDING, 1)
            for label in (self.head, self.searched, self.fixed):
                label.config(wraplength=room)

    def show(self, number, trial, rows, fixed):
        """trial: its latest dict, None while it is queued; rows: its epochs so far."""
        self.win.title(f"Trial {number}" + (f": {trial['name']}" if trial else ""))
        if trial is None:
            self.head.config(text=f"t{number}   queued: Optuna samples its settings when it "
                                  "starts")
            self.searched.config(text="")
        else:
            loss = (f"   best validation loss {trial['value']:.4f}"
                    if trial["value"] is not None else "")
            f1 = f"   Validation F1 {trial['f1']:.3f}" if trial.get("f1") is not None else ""
            error = f"\n{trial['error']}" if trial["error"] else ""
            self.head.config(text=f"{trial['name']}   {trial['state']} on "
                                  f"{trial.get('device', '?')}   {trial['epochs']} epochs"
                                  f"{loss}{f1}{error}")
            self.searched.config(text="Searched:   " + "   ".join(
                f"{k} {_value(v)}" for k, v in trial["params"].items()))
        self.fixed.config(text="Fixed:   " + "   ".join(f"{k} {_value(v)}" for k, v in fixed))
        self.figure.show(rows)


class SearchWindow(ProgressWindow):

    def __init__(self, parent, title, steps, on_end, on_stop, on_load, models, base):
        """models: trials of the search; base: its TrainSpec as dict (the fixed settings)."""
        self.on_stop, self.on_load = on_stop, on_load
        self.models, self.base = models, base
        self.stopping = False         # Stop was pressed
        self.trials = {}              # number -> its latest dict
        self.rows = {}                # number -> its epoch dicts so far
        self.redraw = None            # the pending redraw
        self.trial_window = None      # the TrialWindow, and the trial it shows
        self.shown = None
        super().__init__(parent, title, steps, on_end=on_end)

    def _above(self):
        self.size = C.SEARCH_PLOT_PX
        self.plot = tk.Canvas(self.win, width=self.size[0], height=self.size[1], bg="white",
                              highlightthickness=0)
        self.plot.bind("<Configure>", self._resized)
        self.grid_frame = tk.Frame(self.win)
        self.grid = tk.Canvas(self.grid_frame, height=C.SEARCH_GRID_HEIGHT_PX, bg="white",
                              highlightthickness=0)
        self.grid_bar = tk.Scrollbar(self.grid_frame, command=self.grid.yview)
        self.grid.config(yscrollcommand=self.grid_bar.set)
        self.grid_bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.grid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.grid.bind("<Configure>", lambda _e: self._draw_grid())
        self.grid.tag_bind("box", "<Button-1>", self._clicked)
        for event, step in (("<Button-4>", -1), ("<Button-5>", 1)):
            self.grid.bind(event, lambda _e, n=step: self._scroll_grid(n))
        self.grid.bind("<MouseWheel>", lambda e: self._scroll_grid(-1 if e.delta > 0 else 1))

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
        self.grid_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(pad, 0))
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
            row = trial.pop("row", None)
            if row is not None:
                self.rows.setdefault(trial["number"], []).append(row)
            self.trials[trial["number"]] = trial
        if self.redraw is None:
            self.redraw = self.win.after(C.SEARCH_REDRAW_MS, self._draw)

    def _draw(self):
        self.redraw = None
        if not self.is_open:
            return
        self._draw_plot()
        self._draw_grid()
        self._show_trial()

    # ------------------------------------------------------------------
    # The grid of trials
    # ------------------------------------------------------------------
    def _layout(self, width):
        """(columns, box width, box height): a box holds its three lines of text (number,
        loss, F1) with a margin round them; as many columns as fit width, stretched to fill
        it; the rows past the grid's room scroll."""
        n, gap, margin = max(self.models, 1), C.SEARCH_GRID_GAP_PX, C.SEARCH_GRID_MARGIN_PX
        font = tkfont.Font(font=FONT)
        text = max(font.measure(s) for s in (f"t{n}", "0.0000", "F1 0.000"))
        least = text + 2 * margin
        cols = max(1, min(n, int((width - gap) // (least + gap))))
        bw = max(least, (width - gap) / cols - gap)
        return cols, bw, 3 * font.metrics("linespace") + 2 * margin

    def _draw_grid(self):
        c = self.grid
        c.delete("all")
        width = c.winfo_width()
        if width <= 1:
            width = C.SEARCH_PLOT_PX[0]
        cols, bw, bh = self._layout(width)
        gap = C.SEARCH_GRID_GAP_PX
        best, best_f1 = _bests(self.trials)
        for n in range(1, self.models + 1):
            t = self.trials.get(n)
            state = t["state"] if t else "queued"
            fill, ink = C.SEARCH_GRID_COLOURS.get(state, C.SEARCH_GRID_COLOURS["failed"])
            row, col = divmod(n - 1, cols)
            x0, y0 = gap + col * (bw + gap), gap + row * (bh + gap)
            outline = (C.SEARCH_GRID_BEST["best"] if n == best
                       else C.SEARCH_GRID_BEST["best_f1"] if n == best_f1 else None)
            c.create_rectangle(x0, y0, x0 + bw, y0 + bh, fill=fill,
                               outline=outline or fill,
                               width=C.SEARCH_GRID_BEST_WIDTH if outline else 1,
                               tags=("box", f"t{n}"))
            text = [f"t{n}"]
            if t is not None and t["value"] is not None:
                text.append(f"{t['value']:.4f}")
                if t.get("f1") is not None:
                    text.append(f"F1 {t['f1']:.3f}")
            c.create_text(x0 + bw / 2, y0 + bh / 2, text="\n".join(text), fill=ink,
                          font=FONT, justify=tk.CENTER, tags=("box", f"t{n}"))
        rows = math.ceil(self.models / cols)
        c.config(scrollregion=(0, 0, width, gap + rows * (bh + gap)))

    def _scroll_grid(self, step):
        if self.grid.yview() != (0.0, 1.0):
            self.grid.yview_scroll(step, tk.UNITS)

    def _clicked(self, _event):
        tags = self.grid.gettags("current")
        number = next((int(t[1:]) for t in tags if t[0] == "t" and t[1:].isdigit()), None)
        if number is None:
            return
        self.shown = number
        if not raise_open(self.trial_window):
            self.trial_window = TrialWindow(self.win)
        self._show_trial()

    def _show_trial(self):
        """The trial clicked last, in the trial window if it is open."""
        if self.trial_window is None or not self.trial_window.is_open or self.shown is None:
            return
        searched = set(next(iter(self.trials.values()))["params"]) if self.trials else set()
        self.trial_window.show(self.shown, self.trials.get(self.shown),
                               self.rows.get(self.shown, []), _fixed(self.base, searched))

    def _draw_plot(self):
        c = self.plot
        c.delete("all")
        w, h = self.size
        font = tkfont.Font(font=FONT)
        line = font.metrics("linespace")
        c.create_text(8, 4, anchor="nw", font=FONT,
                      text="Validation macro F1 of each trial (the objective)")
        bottom = self._draw_legend(4 + line, w, line)
        points = [(n, v, t["state"]) for n, t in sorted(self.trials.items())
                  if (v := _f1(t)) is not None]
        if not points:
            return
        lo = min(v for _, v, _ in points)
        hi = max(v for _, v, _ in points)
        hi = hi if hi > lo else lo + 1
        last = max(self.trials)
        m = max(font.measure(f"{v:.3g}") for v in (lo, hi)) + 12
        y0, y1 = bottom + line // 2 + 8, h - line - 6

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
            if state == "complete" and (best is None or v > best):
                best = v
            if best is not None:
                steps.append(at(n, best))
        least, _ = _bests(self.trials)
        if least is not None and _f1(self.trials[least]) is not None:
            x, y = at(least, _f1(self.trials[least]))
            c.create_oval(x - 8, y - 8, x + 8, y + 8, outline=C.SEARCH_PLOT_COLOURS["best_loss"],
                          width=2)
        if len(steps) > 1:
            xy = []
            for (xa, ya), (xb, _) in zip(steps, steps[1:] + [steps[-1]]):
                xy += [xa, ya, xb, ya]
            c.create_line(*xy, fill=C.SEARCH_PLOT_COLOURS["best"], width=2)

    def _draw_legend(self, top, width, line) -> int:
        """The legend under the title, its entries in rows that wrap at width: each mark as the
        plot draws it, then its name. Returns the bottom of its last row."""
        c, colours = self.plot, C.SEARCH_PLOT_COLOURS
        entries = (("dot", colours["complete"], "complete"),
                   ("dot", colours["running"], "running"),
                   ("cross", colours["pruned"], "pruned"),
                   ("cross", colours["failed"], "failed"),
                   ("line", colours["best"], "best so far"),
                   ("ring", colours["best_loss"], "least validation loss"))
        font = tkfont.Font(font=FONT)
        mark, gap = 20, 24
        x, y = 8, top + 4
        for kind, colour, name in entries:
            room = mark + 4 + font.measure(name)
            if x > 8 and x + room > width - 8:
                x, y = 8, y + line + 4
            cx, cy = x + mark / 2, y + line / 2
            if kind == "dot":
                c.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill=colour, outline=colour)
            elif kind == "cross":
                c.create_line(cx - 4, cy - 4, cx + 4, cy + 4, fill=colour, width=2)
                c.create_line(cx - 4, cy + 4, cx + 4, cy - 4, fill=colour, width=2)
            elif kind == "line":
                c.create_line(x, cy, x + mark, cy, fill=colour, width=2)
            else:
                c.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline=colour, width=2)
            c.create_text(x + mark + 4, cy, anchor="w", font=FONT, text=name)
            x += room + gap
        return y + line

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
        for t in self.trials.values():          # the search cancels those that ran
            if t["state"] == "running":
                t["state"] = "cancelled"
        self._draw()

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
        if self.trial_window is not None:
            self.trial_window.close()
        super().close()
