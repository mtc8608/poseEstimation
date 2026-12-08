"""
interface/tabs/train_tab.py

The Train tab of interface/user_interface.py: trains movement models on the datasets of the
Dataset tab and shows how well they do (lib/learning/train.py):

    +---------+--------------------------------------+-----------------------------------------+
    | tree of |  Datasets                            |  Trained models                         |
    | folders |   dataset_001  train n ... [Delete]  |   model_001  dataset_001  TCN  F1       |
    | and     |   facts of the picked one            |                     [Results] [Delete]  |
    | videos, +--------------------------------------+-----------------------------------------+
    | coloured|  Network                         |  Training                                   |
    | by the  |  [TCN][TCN + GRU][ST-GCN]...     |  Epochs, Batch, Learning rate, Smoothing,   |
    | picked  |   Depth & dilation  Width        |  Progress, Seed                             |
    | dataset |   Block  (GRU, Graph)            |  Device (o) auto ( ) cuda ( ) cpu           |
    |         |   Head, two sections a row       |  Thresholds (o) Max F1 ...  Min. P, Fixed   |
    |         |   Inputs [x] Angles ...          |  Name [model_001]                           |
    |         |                                  |  [Train] [Search] Models [20] GPU [2] CPU [0] |
    |         +----------------------------------+---------------------------------------------+
    |         |  status                                                                        |
    +---------+--------------------------------------------------------------------------------+

Click a dataset to train on it. The tree is that of Replay (interface/components/file_tree.py),
without open: a click shows what a video is. The videos of the picked dataset's takes, from its
manifest, have the background of their split (constants.DATASET_SPLIT_TINTS); with none picked,
none has. Results opens a trained model's Results window
(interface/components/results_window.py): its history, curves, confusions and intervals on
Validation and Test, and the network it is. The Thresholds of the Training card are the rule
by which each label's threshold is tuned on Validation at the end of a training.
The Network card has a tab per kind of network (C.MODEL_KINDS) with its settings
(lib/learning/net_config.py) and inputs; the two-stream one has a page per stream and one
shared. The open tab is the network trained. Diagram opens a window that draws it, with its
parameters, on every change (interface/components/net_diagram_window.py). When Train starts, the tabs whose settings are
right are stored in settings.json, with the open one, and come back at the next start.
Delete deletes a dataset or trained model for good, after a confirmation; the models trained on
a deleted dataset are kept.
Train runs lib.learning.train:train in a worker of its own (the other tabs' jobs go on meanwhile),
in a window that blocks nothing, draws the losses and validation scores of each epoch over its
whole room (TrainWindow) and stays open at the end, with a Results button. Its Stop ends the
training at once and keeps the best epoch so far; Early-stop patience ends it when the
validation loss has not improved for that many epochs (0: off). Train is off while one runs; a
finished window may stay open beside the next one. Without torch, Train is off and the status
says how to install it; the rest works. torch is never imported in this process.
Search runs lib.learning.search:search in the same worker: Models trials, GPU at once on the
Device and CPU at once on the CPU (each with an equal share of the cores the GPU trials leave),
with settings sampled around the boxes (C.SEARCH_SPACE), named search_###_t###, in a
SearchWindow (interface/components/search_window.py); Train and Search are off while either
runs. Its Load best puts the best trial's settings into the cards (_fill). Models, GPU and
CPU are stored in settings.json when Search starts; an older stored Parallel is GPU's start.
Without optuna, Search is off.
"""

import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont, messagebox, ttk
from dataclasses import asdict
from types import SimpleNamespace

import constants as C
import settings
from lib.common.values import parse_number, read_json
from lib.learning import net_config, net_diagram, search, train
from lib.recordings import dataset
from interface.components.file_tree import with_tree
from interface.components.net_diagram_window import NetDiagramWindow
from interface.components.results_window import close_results, open_results
from interface.components.search_window import SearchWindow
from interface.components.widgets import (ProgressWindow, RowList, check_form, mark,
                                          radio_row)

NET_COLUMNS = 2      # sections of settings side by side in a network tab

SEED_MAX = 2 ** 32 - 1
TORCH_HINT = ("torch is not installed: uv pip install --python .venv/bin/python torch "
              "--index-url https://download.pytorch.org/whl/cu128")
OPTUNA_HINT = ("optuna is not installed, so Search is off: uv pip install --python "
               ".venv/bin/python -r requirements.txt")


class TrainWindow(ProgressWindow):
    """
    The progress of a training, with three panels over the epochs: the train and validation
    loss and their parts (dashed); the validation macro F1, AUROC and AUPRC; the validation
    AUPRC of each level-1 label, with the macro AUPRC of each level bold. The kept epoch so
    far is a dotted line. A row of the history is a dict of lib.learning.train. The figure
    fills the window and follows its size. It blocks nothing; Stop ends the training after the
    batch under way and keeps the best epoch so far (on_stop(), Worker.finish), Cancel throws
    it all away. It stays open at the end, with Results.
    """

    FONT = ("TkDefaultFont", C.TRAIN_PLOT_FONT_PT)

    def __init__(self, parent, title, steps, on_end, on_stop):
        self.on_stop = on_stop
        self.stopping = False         # Stop was pressed
        super().__init__(parent, title, steps, on_end=on_end)

    def _above(self):
        self.size = C.TRAIN_PLOT_PX
        self.rows = []
        self.plot = tk.Canvas(self.win, width=self.size[0], height=self.size[1], bg="white",
                              highlightthickness=0)
        self.plot.bind("<Configure>", self._resized)

    def _below(self):
        """Stop and Cancel; the figure takes the room left, so it is packed last."""
        pad = C.UI_PADDING
        self.bar.pack_forget()
        self.status.pack_forget()
        self.buttons_row = tk.Frame(self.win)
        self.buttons_row.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=pad)
        self.btn = tk.Button(self.buttons_row, text="Cancel", width=10, command=self.close)
        self.btn.pack(side=tk.RIGHT)
        self.btn_stop = tk.Button(self.buttons_row, text="Stop", width=10, command=self.stop,
                                  state=tk.DISABLED)
        self.btn_stop.pack(side=tk.RIGHT, padx=pad)
        self.status.config(wraplength=0, font=self.FONT)
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=pad)
        self.bar.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=pad)
        self.plot.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)

    def stop(self):
        """End the training now; the best epoch so far is evaluated and written."""
        self.stopping = True
        self.btn_stop.config(state=tk.DISABLED)
        self.on_stop()
        self.status.config(text="Stopping: the epoch under way is dropped, the best one is kept")

    def _resized(self, event):
        self.size = (max(event.width, 1), max(event.height, 1))
        self._draw()

    def _log(self, lines):
        self.rows += lines
        if self.running and not self.stopping:      # a whole epoch is there: it can be kept
            self.btn_stop.config(state=tk.NORMAL)
        self._draw()

    def _draw(self):
        self.plot.delete("all")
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
        c, (w, _) = self.plot, self.size
        font = tkfont.Font(font=self.FONT)         # its size on this screen
        line = font.metrics("linespace")
        points = {key: [(r["epoch"], r[key]) for r in self.rows
                        if isinstance(r.get(key), (int, float))] for key, *_ in series}
        values = [v for p in points.values() for _, v in p]
        lo, hi = fixed if fixed else (min(values, default=0.0), max(values, default=1.0))
        hi = hi if hi > lo else lo + 1
        m = max(font.measure(f"{v:.3g}") for v in (lo, hi)) + 8
        y0, y1 = top + line + 6, bottom - line - 2
        c.create_text(m, top + 2, text=title, anchor="nw", font=self.FONT)
        if not values:
            return
        last = max(r["epoch"] for r in self.rows)

        def at(epoch, value):
            return (m + (w - m - 8) * ((epoch - 1) / max(last - 1, 1)),
                    y1 - (value - lo) / (hi - lo) * (y1 - y0))
        c.create_line(m, y1, w - 8, y1)
        c.create_line(m, y0, m, y1)
        c.create_text(m - 4, y0, text=f"{hi:.3g}", anchor="e", font=self.FONT)
        c.create_text(m - 4, y1, text=f"{lo:.3g}", anchor="e", font=self.FONT)
        c.create_text(w - 8, y1 + 2, text=f"epoch {last}", anchor="ne", font=self.FONT)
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
                              font=self.FONT)
                legend += 1
        best = next((r for r in reversed(self.rows) if r.get("best")), None)
        if best is not None:                 # the epoch kept so far
            x, _ = at(best["epoch"], lo)
            c.create_line(x, y0, x, y1, dash=(2, 3), fill="grey50")

    def _done(self):
        """Stays open, so the curves can be looked at, with Results; says why it stopped."""
        self.job = None
        self.bar.config(value=1.0)
        try:
            result = read_json(Path(self.result) / train.METRICS)
        except (OSError, ValueError):
            result = {}
        why = {"early": "stopped early: the validation loss stopped improving",
               "user": "stopped by you"}.get(result.get("stopped"), "")
        self.status.config(text=f"Written: {self.result}   best epoch "
                                f"{result.get('best_epoch', '?')} of "
                                f"{result.get('epochs_run', '?')} run" + (f", {why}" if why else ""))
        self._finished()
        tk.Button(self.buttons_row, text="Results", width=10,
                  command=lambda: open_results(self.win.master, self.result)).pack(
            side=tk.RIGHT, padx=(0, C.UI_PADDING))

    def _failed(self, err):
        super()._failed(err)
        self._finished()

    def _finished(self):
        self.btn.config(text="Close")
        self.btn_stop.config(state=tk.DISABLED)


class TrainTab:
    """worker: the lib.common.worker.Worker that trains, the Train tab's own."""

    def __init__(self, parent, worker):
        self.worker = worker
        self.closed = False
        self._busy = False
        self.torch = train.torch_found()
        self.optuna = search.optuna_found()
        self.dataset_dir = None          # picked dataset folder
        self.model_dir = None            # picked trained model folder
        self._datasets, self._trained = {}, {}
        self.diagram = None              # the NetDiagramWindow, once opened
        self.window = None               # the TrainWindow of the last training
        self.search_window = None        # the SearchWindow of the last search

        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        self.files, main = with_tree(self.frame, None, None, self.say)
        lists = tk.Frame(main)
        lists.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        lists.columnconfigure(0, weight=1, uniform="list")
        lists.columnconfigure(1, weight=1, uniform="list")
        self.data_list, self.data_facts = self._list(lists, 0, "Datasets")
        self.model_list, _ = self._list(lists, 1, "Trained models", facts=False)

        cards = tk.Frame(main)
        cards.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=(0, pad))
        self._network_card(cards).pack(side=tk.LEFT, fill=tk.Y)
        self._training_card(cards).pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))

        self.status = tk.Label(main, anchor="w", font=("monospace", 10))
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(0, pad))
        self.files.reload()
        self.reload()
        if not self.torch:
            self.say(TORCH_HINT)
        elif not self.optuna:
            self.say(OPTUNA_HINT)

    def _list(self, parent, column, title, facts=True):
        frame = tk.LabelFrame(parent, text=title, padx=C.UI_PADDING, pady=C.UI_PADDING)
        frame.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else C.UI_PADDING, 0))
        box = tk.Frame(frame, relief=tk.SUNKEN, borderwidth=1)
        box.pack(side=tk.TOP, fill=tk.X)
        rows = RowList(box, C.TRAIN_LIST_ROWS)
        if facts:
            facts = tk.Label(frame, anchor="w", justify=tk.LEFT, wraplength=520)
            facts.pack(side=tk.TOP, fill=tk.X)
        return rows, facts

    @staticmethod
    def _fields(grid, fields, boxes, row=0):
        """A row per field: label, entry with its start value and a grey unit."""
        for f in fields:
            tk.Label(grid, text=f.label).grid(row=row, column=0, sticky="w")
            box = tk.Entry(grid, width=10)
            box.insert(0, f"{f.start:g}")
            box.grid(row=row, column=1, sticky="w", padx=C.UI_PADDING)
            boxes[f.key] = box
            if f.unit:
                tk.Label(grid, text=f.unit, font=("TkDefaultFont", 8), fg="grey30").grid(
                    row=row, column=2, sticky="w")
            row += 1
        return row

    def _network_card(self, parent):
        """A tab per kind of network, with its settings (net_config.PAGES) and inputs; the open
        tab is the one trained. They start as last trained (settings.json), else the defaults."""
        card = tk.LabelFrame(parent, text="Network", padx=C.UI_PADDING, pady=C.UI_PADDING)
        stored = settings.train_networks()
        self.kinds = ttk.Notebook(card)
        self.kinds.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.kind_frames, self.pages, self.net_boxes, self.net_raw = {}, {}, {}, {}
        self.net_set = {}                # kind -> path -> sets its box from a value
        self.inputs, self.reach_labels = {}, {}
        for kind, name in C.MODEL_KINDS.items():
            frame = tk.Frame(self.kinds, padx=C.UI_PADDING, pady=C.UI_PADDING)
            self.kinds.add(frame, text=name)
            self.kind_frames[kind] = frame
            self._net_tab(kind, frame, stored.get("tabs", {}).get(kind))
        if stored.get("selected") in self.kind_frames:
            self.kinds.select(self.kind_frames[stored["selected"]])
        self.kinds.bind("<<NotebookTabChanged>>", lambda _e: self._draw_diagram())
        tk.Button(card, text="Diagram", command=self.show_diagram).pack(
            side=tk.TOP, anchor="w", pady=(C.UI_PADDING, 0))
        return card

    def _net_tab(self, kind, frame, stored):
        """The settings of one kind, as stored if they pass the checks, else its defaults."""
        net = net_config.defaults(kind)
        inputs = list(C.MODEL_INPUTS_START)
        if stored is not None:
            merged = net_config.net_of({"kind": kind, "net": stored["net"]})
            if not net_config.check(kind, merged):
                net = merged
                inputs = [g for g in stored["inputs"] if g in C.MODEL_INPUTS] or inputs
        boxes, raw, pages, sets = {}, {}, {}, {}
        if len(net_config.PAGES[kind]) > 1:
            inner = ttk.Notebook(frame)
            inner.pack(side=tk.TOP, anchor="w")
        for page, sections in net_config.PAGES[kind]:
            body = frame
            if page:
                body = tk.Frame(inner, padx=C.UI_PADDING, pady=C.UI_PADDING)
                inner.add(body, text=page)
                pages[page] = (inner, body)
            grid = tk.Frame(body)
            grid.pack(side=tk.TOP, anchor="w")
            for k, (title, fields) in enumerate(sections):
                box = tk.LabelFrame(grid, text=title, padx=C.UI_PADDING, pady=2)
                box.grid(row=k // NET_COLUMNS, column=k % NET_COLUMNS, sticky="nw",
                         padx=(0, C.UI_PADDING), pady=(0, C.UI_PADDING))
                for row, f in enumerate(fields):
                    self._net_field(kind, box, row, f, net, boxes, raw, sets)
        self.net_boxes[kind], self.net_raw[kind], self.pages[kind] = boxes, raw, pages
        self.net_set[kind] = sets

        row = tk.Frame(frame)
        row.pack(side=tk.TOP, anchor="w")
        tk.Label(row, text="Inputs").pack(side=tk.LEFT)
        self.inputs[kind] = {}
        for key, name in C.MODEL_INPUTS.items():
            self.inputs[kind][key] = tk.BooleanVar(value=key in inputs)
            self.inputs[kind][key].trace_add("write", lambda *_: self._draw_diagram())
            tk.Checkbutton(row, text=name, variable=self.inputs[kind][key]).pack(side=tk.LEFT)
        self.reach_labels[kind] = tk.Label(frame, anchor="w", fg="grey30",
                                           font=("TkDefaultFont", 8))
        self.reach_labels[kind].pack(side=tk.TOP, anchor="w")
        self._show_reach(kind)

    def _net_field(self, kind, box, row, f, net, boxes, raw, sets):
        """Label, entry (a list for a choice, a tick for yes/no) and grey unit of a setting;
        raw[f.path] gives what it holds as net_config.parse takes it, sets[f.path](value)
        shows a value in it."""
        value = net_config.get(net, f.path)
        tk.Label(box, text=f.label).grid(row=row, column=0, sticky="w")
        if f.kind == "bool":
            var = tk.BooleanVar(value=value)
            tk.Checkbutton(box, variable=var).grid(row=row, column=1, sticky="w")
            raw[f.path] = var.get
            sets[f.path] = var.set
        elif f.kind == "choice":
            var = tk.StringVar(value=f.choices[value])
            ttk.Combobox(box, textvariable=var, values=list(f.choices.values()), width=12,
                         state="readonly").grid(row=row, column=1, sticky="w",
                                                padx=C.UI_PADDING)
            keys = {name: key for key, name in f.choices.items()}
            raw[f.path] = lambda v=var, k=keys: k.get(v.get())
            sets[f.path] = lambda value, v=var: v.set(f.choices[value])
        else:
            var = tk.StringVar(value=net_config.text(f, value))
            entry = tk.Entry(box, textvariable=var, width=12 if f.kind == "sizes" else 8)
            entry.grid(row=row, column=1, sticky="w", padx=C.UI_PADDING)
            boxes[f.path] = entry
            raw[f.path] = var.get
            sets[f.path] = lambda value, v=var: v.set(net_config.text(f, value))
        var.trace_add("write", lambda *_: self._show_reach(kind))
        if f.unit:
            tk.Label(box, text=f.unit, font=("TkDefaultFont", 8), fg="grey30").grid(
                row=row, column=2, sticky="w")

    def _net_fields(self, kind):
        """The fields of a kind for check_form: key the path, label with its page."""
        return [SimpleNamespace(key=f.path, label=f"{page} > {f.label}" if page else f.label,
                                f=f, page=page)
                for page, f in net_config.fields(kind)]

    def _read_net(self, kind, quiet=False):
        """(settings, {path: what is wrong}, text) of a kind's tab; bad boxes are marked,
        unless quiet."""
        fields = self._net_fields(kind)
        values, errors, text = check_form(
            fields, lambda w, raw: net_config.parse(w.f, raw),
            {path: get() for path, get in self.net_raw[kind].items()},
            {} if quiet else self.net_boxes[kind])
        net = {}
        for path, value in values.items():
            net_config.put(net, path, value)
        if not errors:
            text = net_config.check(kind, net)
        return net, errors, text

    def _show_reach(self, kind):
        if kind not in self.reach_labels:
            return
        net = {}
        for page, f in net_config.fields(kind):
            try:
                net_config.put(net, f.path, net_config.parse(f, self.net_raw[kind][f.path]()))
            except ValueError:
                self.reach_labels[kind].config(text="Sees ? frames (a setting is not right)")
                self._draw_diagram()
                return
        self.reach_labels[kind].config(text=self._reach_text(kind, net))
        self._draw_diagram()

    @staticmethod
    def _reach_text(kind, net):
        return (f"The convolutions see {net_config.reach(kind, net)} frames, this one included"
                + ("; the GRU sees all frames before" if "gru" in net else ""))

    def show_diagram(self):
        """The window of the diagram of the open network tab, drawn again on every change."""
        if self.diagram is not None and self.diagram.open:
            self.diagram.lift()
        else:
            self.diagram = NetDiagramWindow(self.frame)
        self._draw_diagram()

    def _draw_diagram(self):
        """Draw the open tab's network in the diagram window, if it is open; with the picked
        dataset's number of labels, if one is picked."""
        if self.diagram is None or not self.diagram.open:
            return
        kind = self._selected_kind()
        title = C.MODEL_KINDS[kind]
        net, _, text = self._read_net(kind, quiet=True)
        inputs = [g for g, v in self.inputs.get(kind, {}).items() if v.get()]
        if not text and not inputs:
            text = "Inputs: tick at least one"
        if text:
            self.diagram.show(title, None, f"Not drawn: {text}")
            return
        m = self._datasets.get(self.dataset_dir)
        labels = len(m["nodes"]) if m is not None else None
        if m is not None:
            title += f"   on {self.dataset_dir.name}, {labels} labels"
        self.diagram.show(title, net_diagram.layout(kind, net, inputs, labels),
                          self._reach_text(kind, net))

    def _selected_kind(self):
        tab = self.kinds.nametowidget(self.kinds.select())
        return next(k for k, f in self.kind_frames.items() if f is tab)

    def _save_networks(self, kind):
        """Store every tab whose settings are right, and the open one, for the next start."""
        tabs = {}
        for k in C.MODEL_KINDS:
            net, errors, text = self._read_net(k, quiet=True)
            if not errors and not text:
                tabs[k] = {"net": net, "inputs": [g for g, v in self.inputs[k].items() if v.get()]}
        try:
            settings.save_train_networks({"selected": kind, "tabs": tabs})
        except (OSError, ValueError) as err:
            return f"; the network tabs were not saved: {err}"
        return ""

    def _training_card(self, parent):
        card = tk.LabelFrame(parent, text="Training", padx=C.UI_PADDING, pady=C.UI_PADDING)
        grid = tk.Frame(card)
        grid.pack(side=tk.TOP, anchor="w")

        def field(key, label, lo, hi, whole, start, unit=""):
            return SimpleNamespace(key=key, label=label, lo=lo, hi=hi, whole=whole,
                                   start=start, unit=unit)
        self.fields = [
            field("epochs", "Epochs", 1, C.TRAIN_EPOCHS_MAX, True, C.TRAIN_EPOCHS),
            field("early_stop", "Early-stop patience", 0, C.TRAIN_EPOCHS_MAX, True,
                  C.TRAIN_EARLY_STOP, "epochs without a better validation loss; 0 = off"),
            field("batch", "Batch", 1, C.TRAIN_BATCH_MAX, True, C.TRAIN_BATCH, "windows"),
            field("learning_rate", "Learning rate", 1e-7, 1, False, C.TRAIN_LEARNING_RATE,
                  "Adam; the start or peak of the schedule"),
            field("lr_warmup", "Warmup", 0, C.TRAIN_EPOCHS_MAX, True, C.TRAIN_LR_WARMUP,
                  "epochs of linear rise (Cosine)"),
            field("lr_rise", "Rise", 0, 1, False, C.TRAIN_LR_RISE,
                  "share of the steps rising (One-cycle)"),
            field("lr_factor", "Factor", 0, 1, False, C.TRAIN_LR_FACTOR,
                  "rate times this on a plateau (Plateau)"),
            field("lr_patience", "Patience", 1, C.TRAIN_EPOCHS_MAX, True, C.TRAIN_LR_PATIENCE,
                  "epochs without a gain before a cut (Plateau)"),
            field("lr_final", "Final rate", 0, 1, False, C.TRAIN_LR_FINAL,
                  "share of the rate: end (Cosine, One-cycle), floor (Plateau)"),
            field("smooth", "Smoothing", 0, 100, False, C.TRAIN_SMOOTH,
                  "weight of the frame-to-frame change"),
            field("progress", "Progress", 0, 100, False, C.TRAIN_PROGRESS,
                  "weight of the phase progress; 0 = off"),
            field("seed", "Seed", 0, SEED_MAX, True, 0),
            field("min_precision", "Min. precision", 0, 1, False, C.TRAIN_MIN_PRECISION,
                  "for Recall at min. P"),
            field("fixed_threshold", "Fixed threshold", 0, 1, False, C.TRAIN_THRESHOLD,
                  "for Fixed, and untunable labels")]
        self.boxes = {}
        lr_keys = {k for keys in C.TRAIN_LR_FIELDS.values() for k in keys}
        lr_fields = [f for f in self.fields if f.key in lr_keys]
        rest = [f for f in self.fields if f.key not in lr_keys]
        row = self._fields(grid, rest[:4], self.boxes)
        # How the learning rate changes as training runs; boxes it does not use are greyed.
        tk.Label(grid, text="Schedule").grid(row=row, column=0, sticky="w")
        self.schedule = tk.StringVar(value=C.TRAIN_LR_SCHEDULE)
        schedules = tk.Frame(grid)
        schedules.grid(row=row, column=1, columnspan=2, sticky="w", padx=C.UI_PADDING)
        radio_row(schedules, C.TRAIN_LR_SCHEDULES, self.schedule, command=self._sync_schedule)
        row = self._fields(grid, lr_fields, self.boxes, row + 1)
        row = self._fields(grid, rest[4:-2], self.boxes, row)
        self._sync_schedule()
        tk.Label(grid, text="Device").grid(row=row, column=0, sticky="w")
        self.device = tk.StringVar(value=C.TRAIN_DEVICES[0])
        devices = tk.Frame(grid)
        devices.grid(row=row, column=1, columnspan=2, sticky="w", padx=C.UI_PADDING)
        radio_row(devices, {d: d for d in C.TRAIN_DEVICES}, self.device)
        # Each label's threshold is chosen on the Validation windows by this rule.
        tk.Label(grid, text="Thresholds").grid(row=row + 1, column=0, sticky="nw")
        self.rule = tk.StringVar(value=C.TRAIN_THRESHOLD_RULE)
        rules = tk.Frame(grid)
        rules.grid(row=row + 1, column=1, columnspan=2, sticky="w", padx=C.UI_PADDING)
        radio_row(rules, C.TRAIN_THRESHOLD_RULES, self.rule)
        row = self._fields(grid, self.fields[-2:], self.boxes, row + 2)
        tk.Label(grid, text="Name").grid(row=row, column=0, sticky="w")
        self.name_box = tk.Entry(grid, width=20)
        self.name_box.insert(0, self._next_name())
        self.name_box.grid(row=row, column=1, columnspan=2, sticky="w", padx=C.UI_PADDING)
        row = tk.Frame(card)
        row.pack(side=tk.TOP, anchor="w", pady=(C.UI_PADDING, 0))
        self.btn_train = tk.Button(row, text="Train", command=self.start)
        self.btn_train.pack(side=tk.LEFT)
        self.btn_search = tk.Button(row, text="Search", command=self.start_search)
        self.btn_search.pack(side=tk.LEFT, padx=(C.UI_PADDING, 0))
        stored = settings.train_search()
        self.search_fields = [
            SimpleNamespace(key="models", label="Models", lo=1, hi=C.SEARCH_MODELS_MAX,
                            start=C.SEARCH_MODELS),
            SimpleNamespace(key="gpu", label="GPU", lo=0, hi=C.SEARCH_GPU_MAX,
                            start=stored.get("parallel", C.SEARCH_GPU)),    # older settings
            SimpleNamespace(key="cpu", label="CPU", lo=0, hi=C.SEARCH_CPU_MAX,
                            start=C.SEARCH_CPU)]
        self.search_boxes = {}
        for f in self.search_fields:
            tk.Label(row, text=f.label).pack(side=tk.LEFT, padx=(C.UI_PADDING, 2))
            box = tk.Entry(row, width=5)
            box.insert(0, str(stored.get(f.key, f.start)))
            box.pack(side=tk.LEFT)
            self.search_boxes[f.key] = box
        return card

    def _sync_schedule(self):
        """Grey the schedule boxes the chosen schedule does not use."""
        used = C.TRAIN_LR_FIELDS[self.schedule.get()]
        for key in {k for keys in C.TRAIN_LR_FIELDS.values() for k in keys}:
            self.boxes[key].config(state=tk.NORMAL if key in used else tk.DISABLED)

    @staticmethod
    def _next_name():
        return dataset.next_name(C.TRAINED_DIR, C.TRAINED_NAME, C.TRAINED_NUMBER_DIGITS)

    def say(self, text: str):
        self.status.config(text=text)

    def _sync(self):
        """Set the buttons from the current state, in one place."""
        ready = self.torch and not self._busy and not self.closed and self.dataset_dir
        self.btn_train.config(state=tk.NORMAL if ready else tk.DISABLED)
        self.btn_search.config(state=tk.NORMAL if ready and self.optuna else tk.DISABLED)
        free = tk.DISABLED if self._busy or self.closed else tk.NORMAL
        for rows in (self.data_list, self.model_list):
            for buttons in rows.buttons.values():
                for button in buttons:
                    button.config(state=free)

    # ------------------------------------------------------------------
    # Lists
    # ------------------------------------------------------------------
    def reload(self):
        """Read the datasets and trained models again (on coming to the tab)."""
        self._datasets = {p: m for p, m in train.datasets()}
        self._trained = {p: (c, r) for p, c, r in train.trained()}
        if self.dataset_dir not in self._datasets:
            self.dataset_dir = None
        if self.model_dir not in self._trained:
            self.model_dir = None
        self._show()

    def _show(self):
        def count(m):
            return "  ".join(f"{C.DATASET_SPLITS[s][0]} {n}"
                             for s, n in m.get("counts", {}).items() if n)
        self.data_list.show({p: ("▸ " if p == self.dataset_dir else "  ") + f"{p.name}   {count(m)}"
                             for p, m in self._datasets.items()},
                            [("Delete", self.delete_dataset)], self.pick_dataset)
        rows = {}
        for p, (config, result) in self._trained.items():
            f1 = [f"{C.DATASET_SPLITS[s][0]} F1 {v['macro_f1']:.3f}"
                  for s, v in result.get("results", {}).items() if s in C.DATASET_SPLITS]
            rows[p] = (("▸ " if p == self.model_dir else "  ") + f"{p.name}   "
                       f"{config.get('dataset', '?')}   "
                       f"{C.MODEL_KINDS.get(config.get('kind'), '?')}   " + "  ".join(f1))
        self.model_list.show(rows, [("Results", self.show_results), ("Delete", self.delete_model)],
                             self.pick_model)
        m = self._datasets.get(self.dataset_dir)
        self.data_facts.config(text="Click a dataset to train on it" if m is None else (
            f"{len(m['nodes'])} labels, window {m.get('window_s', '?')} s, "
            f"spliced {m.get('splice_percent', '?')} %, sex {m.get('sex', '?')}\n"
            + ", ".join(" > ".join(n) for n in m["nodes"] if len(n) == 1)))
        self.files.mark(dataset.split_videos(m))
        self._sync()
        self._draw_diagram()

    def pick_dataset(self, path):
        self.dataset_dir = path
        self._show()

    def pick_model(self, path):
        self.model_dir = path
        self._show()

    def show_results(self, path):
        """The Results window of a trained model (one per model)."""
        self.model_dir = path
        self._show()
        open_results(self.frame, path)

    def delete_dataset(self, path):
        """Delete a dataset for good, after a confirmation; models trained on it are kept."""
        users = [p.name for p, (config, _) in self._trained.items()
                 if config.get("dataset") == path.name]
        text = f"Delete the dataset {path.name}? It cannot be recovered."
        if users:
            text += (f"\n\nTrained on it: {', '.join(users)}. They are kept, with their "
                     "metrics, but cannot be trained on it again.")
        self._delete(path, "Delete dataset", text)

    def delete_model(self, path):
        """Delete a trained model for good, after a confirmation."""
        self._delete(path, "Delete trained model",
                     f"Delete the trained model {path.name}? It cannot be recovered.")

    def _delete(self, path, title, text):
        if self._busy or self.closed:
            return
        if not messagebox.askyesno(title, text, default=messagebox.NO,
                                   icon=messagebox.WARNING, parent=self.frame):
            return
        problem = ""
        close_results(path)          # its window reads the folder
        try:
            train.delete(path)
        except (OSError, ValueError) as err:
            problem = f"Could not delete: {err}"
        self.reload()
        self.say(problem or f"Deleted: {path.name}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _spec(self, name=None):
        """(TrainSpec, "") from the cards, or (None, what is wrong); bad boxes are marked.
        name: the spec's, instead of the Name box's (a search's)."""
        kind = self._selected_kind()
        net, errors, text = self._read_net(kind)
        if text:
            page = next((w.page for w in self._net_fields(kind) if w.key in errors), "")
            if page:
                inner, body = self.pages[kind][page]
                inner.select(body)
            return None, f"{C.MODEL_KINDS[kind]}: {text}"
        # Greyed schedule boxes are not checked; the spec keeps their defaults.
        schedule = self.schedule.get()
        unused = {k for keys in C.TRAIN_LR_FIELDS.values() for k in keys
                  } - set(C.TRAIN_LR_FIELDS[schedule])
        fields = [f for f in self.fields if f.key not in unused]
        values, _, text = check_form(
            fields, lambda f, raw: parse_number(raw, f.lo, f.hi, f.whole),
            {f.key: self.boxes[f.key].get() for f in fields}, self.boxes)
        if text:
            return None, text
        schedule_values = {k: values[k] for k in C.TRAIN_LR_FIELDS[schedule]}
        spec = train.TrainSpec(
            name=self.name_box.get().strip() if name is None else name,
            dataset=str(self.dataset_dir), kind=kind, net=net,
            inputs=[k for k, v in self.inputs[kind].items() if v.get()],
            epochs=values["epochs"], early_stop=values["early_stop"], batch=values["batch"],
            learning_rate=values["learning_rate"], lr_schedule=schedule, **schedule_values,
            smooth=values["smooth"],
            progress=values["progress"], device=self.device.get(), seed=values["seed"],
            threshold_rule=self.rule.get(), min_precision=values["min_precision"],
            fixed_threshold=values["fixed_threshold"])
        problem = train.check(spec)
        if problem.startswith("Name") and name is None:
            mark(self.name_box)
        return (None, problem) if problem else (spec, "")

    def start(self):
        """Train a model in a training window."""
        if self._busy or self.closed or not self.torch or self.dataset_dir is None:
            return
        spec, text = self._spec()
        if spec is None:
            self.say(f"Not trained: {text}")
            return
        saved = self._save_networks(spec.kind)
        title = f"Training {spec.name}"
        try:
            steps = self.worker.run("lib.learning.train:train", spec, title=title)
        except Exception as err:     # busy, or its process cannot start
            self.say(f"Not trained: {err}")
            return
        self._busy = True
        self.window = TrainWindow(self.frame, title, steps,
                                  lambda folder: self._trained(folder, saved), self.worker.finish)
        self._sync()

    def _trained(self, folder, saved):
        """The training has ended; folder is None if it failed or was cancelled."""
        self._busy = False
        if self.closed:
            return
        if folder is None:
            self.say(f"Not trained: {self.worker.note or 'cancelled or failed'}")
            self._sync()
            return
        self.name_box.delete(0, tk.END)
        self.name_box.insert(0, self._next_name())
        self.model_dir = Path(folder)
        self.reload()
        self.say(f"Written: {folder}{saved}")

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def start_search(self):
        """Search: train Models trials around the boxes, GPU and CPU at once, in a search window."""
        if (self._busy or self.closed or not self.torch or not self.optuna
                or self.dataset_dir is None):
            return
        values, _, text = check_form(
            self.search_fields, lambda f, raw: parse_number(raw, f.lo, f.hi, True),
            {f.key: self.search_boxes[f.key].get() for f in self.search_fields},
            self.search_boxes)
        if text:
            self.say(f"Not searched: {text}")
            return
        name = dataset.next_name(C.SEARCHES_DIR, C.SEARCH_NAME, C.SEARCH_NUMBER_DIGITS)
        base, text = self._spec(search.trial_name(name, 1))
        if base is None:
            self.say(f"Not searched: {text}")
            return
        spec = search.SearchSpec(name=name, base=base, models=values["models"],
                                 gpu=values["gpu"], cpu=values["cpu"])
        problem = search.check(spec)
        if problem:
            self.say(f"Not searched: {problem}")
            return
        saved = self._save_networks(base.kind)
        try:
            settings.save_train_search({k: str(v) for k, v in values.items()})
        except (OSError, ValueError) as err:
            saved += f"; the search boxes were not saved: {err}"
        title = (f"Search {name}: {spec.models} trials, at once {spec.gpu} on the GPU and "
                 f"{spec.cpu} on the CPU"
                 + (f" ({search.cpu_threads(spec)} threads each)" if spec.cpu else ""))
        try:
            steps = self.worker.run("lib.learning.search:search", spec, title=title)
        except Exception as err:     # busy, or its process cannot start
            self.say(f"Not searched: {err}")
            return
        self._busy = True
        self.search_window = SearchWindow(self.frame, title, steps,
                                          lambda result: self._searched(result, saved),
                                          self.worker.finish, self.load_best)
        self._sync()

    def _searched(self, result, saved):
        """The search has ended; result is None if it failed or was cancelled."""
        self._busy = False
        if self.closed:
            return
        self.reload()
        if result is None:
            self.say(f"Search ended: {self.worker.note or 'cancelled or failed'}; "
                     "of the trials that ended, the best by loss and by F1 are kept")
            self._sync()
            return
        if result.get("best"):
            self.model_dir = Path(result["best"])
            self._show()
        self.say(f"Searched: {result['study']}" + (
            f"   best loss {Path(result['best']).name}" if result.get("best") else "") + (
            f"   best F1 {Path(result['best_f1']).name}" if result.get("best_f1") else "")
            + saved)

    def load_best(self, folder):
        """Put the settings a trained model was trained with into the cards."""
        if self.closed:
            return
        try:
            spec = read_json(Path(folder) / train.CONFIG)["spec"]
            self._fill(spec)
        except (OSError, ValueError, KeyError, TypeError) as err:
            self.say(f"Not loaded: {err}")
            return
        self.say(f"Loaded the settings of {Path(folder).name} into the cards")

    def _fill(self, spec: dict):
        """Show a TrainSpec's settings (as dict) in the cards: its kind's tab, network,
        inputs and the Training card; the Name box is kept. Keys an older model lacks take
        TrainSpec's defaults."""
        start = asdict(train.TrainSpec(name="", dataset=""))
        spec = {**start, **{k: v for k, v in spec.items() if k in start}}
        kind = spec["kind"]
        net = net_config.net_of(spec)
        problem = net_config.check(kind, net)
        if problem:
            raise ValueError(problem)
        self.kinds.select(self.kind_frames[kind])
        for path, put in self.net_set[kind].items():
            put(net_config.get(net, path))
        for key, var in self.inputs[kind].items():
            var.set(key in spec["inputs"])
        self.schedule.set(spec["lr_schedule"])
        self._sync_schedule()
        for f in self.fields:
            box = self.boxes[f.key]
            state = box.cget("state")
            box.config(state=tk.NORMAL)
            box.delete(0, tk.END)
            box.insert(0, f"{spec[f.key]:g}")
            box.config(state=state)
        self.device.set(spec["device"])
        self.rule.set(spec["threshold_rule"])
        self._show_reach(kind)

    def close(self):
        """The program is being closed: a training or search that runs is cancelled."""
        self.closed = True
        for window in (self.window, self.search_window):
            if window is not None and window.running:
                window.close()
