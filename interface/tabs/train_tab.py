"""
interface/tabs/train_tab.py

The Train tab of interface/user_interface.py: trains movement models on the datasets of the
Dataset tab and shows how well they do (lib/learning/train.py):

    +--------------------------------------+---------------------------------------------+
    |  Datasets                            |  Trained models                             |
    |   dataset_001  train n ... [Delete]  |   model_001  dataset_001  TCN  F1           |
    |   facts of the picked one            |                         [Results] [Delete]  |
    +------------------+-------------------+---------------------------------------------+
    |  Network                         |  Training                                       |
    |  [TCN][TCN + GRU][ST-GCN]...     |  Epochs, Batch, Learning rate, Smoothing,       |
    |   Depth & dilation  Width  Block |  Progress, Seed                                 |
    |   Head (GRU, Graph)              |  Device (o) auto ( ) cuda ( ) cpu               |
    |   Inputs [x] Angles ...          |  Thresholds (o) Max F1 ...  Min. P, Fixed       |
    |                                  |  Name [model_001]   [Train]                     |
    +------------------+-----------------------------------------------------------------+
    |  status                                                                            |
    +------------------------------------------------------------------------------------+

Click a dataset to train on it. Results opens a trained model's Results window
(interface/components/results_window.py): its history, curves, confusions and intervals on
Validation and Test, and the network it is. The Thresholds of the Training card are the rule
by which each label's threshold is tuned on Validation at the end of a training.
The Network card has a tab per kind of network (C.MODEL_KINDS) with its settings
(lib/learning/net_config.py) and inputs; the two-stream one has a page per stream and one
shared. The open tab is the network trained. When Train starts, the tabs whose settings are
right are stored in settings.json, with the open one, and come back at the next start.
Delete deletes a dataset or trained model for good, after a confirmation; the models trained on
a deleted dataset are kept.
Train runs lib.learning.train:train in the worker, in a window that draws the losses and
validation scores of each epoch (TrainWindow) and stays open at the end, with a Results button. Without torch, Train is off and the status
says how to install it; the rest works. torch is never imported in this process.
"""

import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont, messagebox, ttk
from types import SimpleNamespace

import constants as C
import settings
from lib.common.values import parse_number
from lib.learning import net_config, train
from lib.recordings import dataset
from interface.components.results_window import close_results, open_results
from interface.components.widgets import (ProgressWindow, RowList, check_form, mark,
                                          radio_row)

NET_COLUMNS = 3       # sections of settings side by side in a network tab

SEED_MAX = 2 ** 32 - 1
TORCH_HINT = ("torch is not installed: uv pip install --python .venv/bin/python torch "
              "--index-url https://download.pytorch.org/whl/cu128")


class TrainWindow(ProgressWindow):
    """
    The progress of a training, with three panels over the epochs: the train and validation
    loss and their parts (dashed); the validation macro F1, AUROC and AUPRC; the validation
    AUPRC of each level-1 label, with the macro AUPRC of each level bold. The kept epoch so
    far is a dotted line. A row of the history is a dict of lib.learning.train.
    """

    SMALL = ("TkDefaultFont", 8)

    def _above(self):
        w, h = C.TRAIN_PLOT_PX
        self.rows = []
        self.plot = tk.Canvas(self.win, width=w, height=h, bg="white", highlightthickness=0)
        self.plot.pack(side=tk.TOP, padx=C.UI_PADDING, pady=C.UI_PADDING)

    def _log(self, lines):
        self.rows += lines
        self._draw()

    def _draw(self):
        self.plot.delete("all")
        if not self.rows:
            return
        w, h = C.TRAIN_PLOT_PX
        third = h / 3
        losses = []
        for split, colour in C.TRAIN_PLOT_COLOURS.items():
            for part, dash in C.TRAIN_PLOT_DASHES.items():
                losses.append((split + part, colour, dash, 2 if not part else 1,
                               split if not part else ""))
        self._panel(0, third, "Loss: total solid; label, smoothing, progress dashed", losses)
        scores = [(f"validation_{key}", colour, None, 2, name)
                  for key, (name, colour) in C.TRAIN_PLOT_SCORES.items()]
        self._panel(third, 2 * third, "Validation, macro", scores, (0.0, 1.0))
        level1 = sorted({k for r in self.rows for k in r
                         if k.startswith("validation_auprc:") and " > " not in k})
        labels = [(k, C.PLOT_PALETTE[i % len(C.PLOT_PALETTE)], None, 1, "")
                  for i, k in enumerate(level1)]
        levels = [(f"validation_level{d}_macro_auprc", colour, None, 3, f"level {d}")
                  for d, colour in enumerate(C.TRAIN_PLOT_LEVEL_COLOURS, start=1)]
        self._panel(2 * third, h, "Validation AUPRC, level-1 labels (thin), levels (bold)",
                    labels + levels, (0.0, 1.0))

    def _panel(self, top, bottom, title, series, fixed=None):
        """Lines of series, (key, colour, dash, width, legend), between top and bottom."""
        c, (w, _) = self.plot, C.TRAIN_PLOT_PX
        font = tkfont.Font(font=self.SMALL)        # its size on this screen
        line = font.metrics("linespace")
        points = {key: [(r["epoch"], r[key]) for r in self.rows
                        if isinstance(r.get(key), (int, float))] for key, *_ in series}
        values = [v for p in points.values() for _, v in p]
        lo, hi = fixed if fixed else (min(values, default=0.0), max(values, default=1.0))
        hi = hi if hi > lo else lo + 1
        m = max(font.measure(f"{v:.3g}") for v in (lo, hi)) + 8
        y0, y1 = top + line + 6, bottom - line - 2
        c.create_text(m, top + 2, text=title, anchor="nw", font=self.SMALL)
        if not values:
            return
        last = max(r["epoch"] for r in self.rows)

        def at(epoch, value):
            return (m + (w - m - 8) * ((epoch - 1) / max(last - 1, 1)),
                    y1 - (value - lo) / (hi - lo) * (y1 - y0))
        c.create_line(m, y1, w - 8, y1)
        c.create_line(m, y0, m, y1)
        c.create_text(m - 4, y0, text=f"{hi:.3g}", anchor="e", font=self.SMALL)
        c.create_text(m - 4, y1, text=f"{lo:.3g}", anchor="e", font=self.SMALL)
        c.create_text(w - 8, y1 + 2, text=f"epoch {last}", anchor="ne", font=self.SMALL)
        legend = 0
        for key, colour, dash, width, name in series:
            xy = [p for e, v in points[key] for p in at(e, v)]
            if len(xy) > 2:
                c.create_line(*xy, fill=colour, width=width, dash=dash or ())
            elif xy:
                c.create_oval(xy[0] - 2, xy[1] - 2, xy[0] + 2, xy[1] + 2, fill=colour,
                              outline=colour)
            if name and points[key]:
                c.create_text(w - 8, y0 + line * legend, text=name, fill=colour, anchor="ne",
                              font=self.SMALL)
                legend += 1
        best = next((r for r in reversed(self.rows) if r.get("best")), None)
        if best is not None:                 # the epoch kept so far
            x, _ = at(best["epoch"], lo)
            c.create_line(x, y0, x, y1, dash=(2, 3), fill="grey50")

    def _done(self):
        """Stays open, so the curves can be looked at, but no longer holds the app: the
        Results window it opens must be usable."""
        self.job = None
        self.bar.config(value=1.0)
        self.status.config(text=f"Written: {self.result}")
        self.btn.config(text="Close")
        self.win.grab_release()
        tk.Button(self.win, text="Results", width=10,
                  command=lambda: open_results(self.win.master, self.result)).pack(
            side=tk.TOP, anchor="e", padx=C.UI_PADDING, pady=(0, C.UI_PADDING))


class TrainTab:
    """worker: the lib.common.worker.Worker that trains."""

    def __init__(self, parent, worker):
        self.worker = worker
        self.closed = False
        self._busy = False
        self.torch = train.torch_found()
        self.dataset_dir = None          # picked dataset folder
        self.model_dir = None            # picked trained model folder
        self._datasets, self._trained = {}, {}

        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        lists = tk.Frame(self.frame)
        lists.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        lists.columnconfigure(0, weight=1, uniform="list")
        lists.columnconfigure(1, weight=1, uniform="list")
        self.data_list, self.data_facts = self._list(lists, 0, "Datasets")
        self.model_list, _ = self._list(lists, 1, "Trained models", facts=False)

        cards = tk.Frame(self.frame)
        cards.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=(0, pad))
        self._network_card(cards).pack(side=tk.LEFT, fill=tk.Y)
        self._training_card(cards).pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))

        self.status = tk.Label(self.frame, anchor="w", font=("monospace", 10))
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(0, pad))
        self.reload()
        if not self.torch:
            self.say(TORCH_HINT)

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
        self.inputs, self.reach_labels = {}, {}
        for kind, name in C.MODEL_KINDS.items():
            frame = tk.Frame(self.kinds, padx=C.UI_PADDING, pady=C.UI_PADDING)
            self.kinds.add(frame, text=name)
            self.kind_frames[kind] = frame
            self._net_tab(kind, frame, stored.get("tabs", {}).get(kind))
        if stored.get("selected") in self.kind_frames:
            self.kinds.select(self.kind_frames[stored["selected"]])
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
        boxes, raw, pages = {}, {}, {}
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
                    self._net_field(kind, box, row, f, net, boxes, raw)
        self.net_boxes[kind], self.net_raw[kind], self.pages[kind] = boxes, raw, pages

        row = tk.Frame(frame)
        row.pack(side=tk.TOP, anchor="w")
        tk.Label(row, text="Inputs").pack(side=tk.LEFT)
        self.inputs[kind] = {}
        for key, name in C.MODEL_INPUTS.items():
            self.inputs[kind][key] = tk.BooleanVar(value=key in inputs)
            tk.Checkbutton(row, text=name, variable=self.inputs[kind][key]).pack(side=tk.LEFT)
        self.reach_labels[kind] = tk.Label(frame, anchor="w", fg="grey30",
                                           font=("TkDefaultFont", 8))
        self.reach_labels[kind].pack(side=tk.TOP, anchor="w")
        self._show_reach(kind)

    def _net_field(self, kind, box, row, f, net, boxes, raw):
        """Label, entry (a list for a choice, a tick for yes/no) and grey unit of a setting;
        raw[f.path] gives what it holds as net_config.parse takes it."""
        value = net_config.get(net, f.path)
        tk.Label(box, text=f.label).grid(row=row, column=0, sticky="w")
        if f.kind == "bool":
            var = tk.BooleanVar(value=value)
            tk.Checkbutton(box, variable=var).grid(row=row, column=1, sticky="w")
            raw[f.path] = var.get
        elif f.kind == "choice":
            var = tk.StringVar(value=f.choices[value])
            ttk.Combobox(box, textvariable=var, values=list(f.choices.values()), width=12,
                         state="readonly").grid(row=row, column=1, sticky="w",
                                                padx=C.UI_PADDING)
            keys = {name: key for key, name in f.choices.items()}
            raw[f.path] = lambda v=var, k=keys: k.get(v.get())
        else:
            var = tk.StringVar(value=net_config.text(f, value))
            entry = tk.Entry(box, textvariable=var, width=12 if f.kind == "sizes" else 8)
            entry.grid(row=row, column=1, sticky="w", padx=C.UI_PADDING)
            boxes[f.path] = entry
            raw[f.path] = var.get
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
                return
        self.reach_labels[kind].config(
            text=f"The convolutions see {net_config.reach(kind, net)} frames, this one included"
                 + ("; the GRU sees all frames before" if "gru" in net else ""))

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
            field("batch", "Batch", 1, C.TRAIN_BATCH_MAX, True, C.TRAIN_BATCH, "windows"),
            field("learning_rate", "Learning rate", 1e-7, 1, False, C.TRAIN_LEARNING_RATE,
                  "Adam"),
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
        row = self._fields(grid, self.fields[:-2], self.boxes)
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
        self.btn_train = tk.Button(card, text="Train", command=self.start)
        self.btn_train.pack(side=tk.TOP, anchor="w", pady=(C.UI_PADDING, 0))
        return card

    @staticmethod
    def _next_name():
        return dataset.next_name(C.TRAINED_DIR, C.TRAINED_NAME, C.TRAINED_NUMBER_DIGITS)

    def say(self, text: str):
        self.status.config(text=text)

    def _sync(self):
        """Set the buttons from the current state, in one place."""
        ready = self.torch and not self._busy and not self.closed and self.dataset_dir
        self.btn_train.config(state=tk.NORMAL if ready else tk.DISABLED)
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
        self._sync()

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
    def _spec(self):
        """(TrainSpec, "") from the cards, or (None, what is wrong); bad boxes are marked."""
        kind = self._selected_kind()
        net, errors, text = self._read_net(kind)
        if text:
            page = next((w.page for w in self._net_fields(kind) if w.key in errors), "")
            if page:
                inner, body = self.pages[kind][page]
                inner.select(body)
            return None, f"{C.MODEL_KINDS[kind]}: {text}"
        values, _, text = check_form(
            self.fields, lambda f, raw: parse_number(raw, f.lo, f.hi, f.whole),
            {key: box.get() for key, box in self.boxes.items()}, self.boxes)
        if text:
            return None, text
        spec = train.TrainSpec(
            name=self.name_box.get().strip(), dataset=str(self.dataset_dir), kind=kind, net=net,
            inputs=[k for k, v in self.inputs[kind].items() if v.get()],
            epochs=values["epochs"], batch=values["batch"],
            learning_rate=values["learning_rate"], smooth=values["smooth"],
            progress=values["progress"], device=self.device.get(), seed=values["seed"],
            threshold_rule=self.rule.get(), min_precision=values["min_precision"],
            fixed_threshold=values["fixed_threshold"])
        problem = train.check(spec)
        if problem.startswith("Name"):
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
        self._busy = True
        self._sync()
        steps = self.worker.run("lib.learning.train:train", spec)
        try:
            folder = TrainWindow(self.frame, f"Training {spec.name}", steps).result
        except tk.TclError:
            if not self.closed:       # the program is not being closed
                raise
            return
        finally:
            steps.close()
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

    def close(self):
        self.closed = True
