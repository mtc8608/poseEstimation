"""
interface/tabs/train_tab.py

The Train tab of interface/user_interface.py: trains movement models on the datasets of the
Dataset tab and shows how well they do (lib/learning/train.py):

    +--------------------------------------+---------------------------------------------+
    |  Datasets                            |  Trained models                             |
    |   dataset_001  train n ... [Delete]  |   model_001  dataset_001  TCN  F1 [Delete]  |
    |   facts of the picked one            |                                             |
    +------------------+-------------------+---------------------------------------------+
    |  Network         |  Training                                                       |
    |  (o) TCN ( ) ... |  Epochs, Batch, Learning rate, Smoothing, Progress, Seed        |
    |  Channels ...    |  Device (o) auto ( ) cuda ( ) cpu                               |
    |  [x] Angles ...  |  Name [model_001]   [Train]                                     |
    +------------------+-----------------------------------------------------------------+
    |  metrics of the picked trained model: per level, per label, confusions             |
    +------------------------------------------------------------------------------------+
    |  status                                                                            |
    +------------------------------------------------------------------------------------+

Click a dataset to train on it, a trained model to see its metrics (Validation and Test).
Delete deletes a dataset or trained model for good, after a confirmation; the models trained on
a deleted dataset are kept.
Train runs lib.learning.train:train in the worker, in a window that draws the loss of each
epoch (TrainWindow) and stays open at the end. Without torch, Train is off and the status
says how to install it; the rest works. torch is never imported in this process.
"""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from types import SimpleNamespace

import constants as C
from lib.common.values import parse_number
from lib.learning import metrics, train
from lib.recordings import dataset
from interface.components.widgets import (ProgressWindow, RowList, check_form, mark,
                                          radio_row)

SEED_MAX = 2 ** 32 - 1
TORCH_HINT = ("torch is not installed: uv pip install --python .venv/bin/python torch "
              "--index-url https://download.pytorch.org/whl/cu128")


class TrainWindow(ProgressWindow):
    """The progress of a training, with the train and validation loss of each epoch drawn."""

    def _above(self):
        w, h = C.TRAIN_PLOT_PX
        self.rows = []
        self.plot = tk.Canvas(self.win, width=w, height=h, bg="white", highlightthickness=0)
        self.plot.pack(side=tk.TOP, padx=C.UI_PADDING, pady=C.UI_PADDING)

    def _log(self, lines):
        self.rows += lines
        self._draw()

    def _draw(self):
        c, (w, h), m = self.plot, C.TRAIN_PLOT_PX, 36
        c.delete("all")
        series = {key: [(r["epoch"], r[key]) for r in self.rows if r.get(key) is not None]
                  for key in C.TRAIN_PLOT_COLOURS}
        values = [v for points in series.values() for _, v in points]
        if not values:
            return
        lo, hi = min(values), max(values)
        hi = hi if hi > lo else lo + 1
        last = max(r["epoch"] for r in self.rows)

        def at(epoch, value):
            x = m + (w - 2 * m) * ((epoch - 1) / max(last - 1, 1))
            return x, h - m + (value - lo) / (hi - lo) * (2 * m - h)
        c.create_line(m, h - m, w - m, h - m)
        c.create_line(m, m, m, h - m)
        c.create_text(m - 4, m, text=f"{hi:.3g}", anchor="e", font=("TkDefaultFont", 8))
        c.create_text(m - 4, h - m, text=f"{lo:.3g}", anchor="e", font=("TkDefaultFont", 8))
        c.create_text(w - m, h - m + 4, text=f"epoch {last}", anchor="ne",
                      font=("TkDefaultFont", 8))
        for k, (key, points) in enumerate(series.items()):
            colour = C.TRAIN_PLOT_COLOURS[key]
            c.create_text(w - m, m + 14 * k, text=key, fill=colour, anchor="e")
            xy = [p for e, v in points for p in at(e, v)]
            if len(points) > 1:
                c.create_line(*xy, fill=colour, width=2)
            else:
                c.create_oval(xy[0] - 2, xy[1] - 2, xy[0] + 2, xy[1] + 2, fill=colour,
                              outline=colour)
        best = next((r for r in reversed(self.rows) if r.get("best")), None)
        if best is not None:                 # the epoch kept so far
            x, _ = at(best["epoch"], lo)
            c.create_line(x, m, x, h - m, dash=(2, 3), fill="grey50")

    def _done(self):
        """Stays open, so the curves can be looked at."""
        self.job = None
        self.bar.config(value=1.0)
        self.status.config(text=f"Written: {self.result}")
        self.btn.config(text="Close")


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
        self.model_list, self.model_facts = self._list(lists, 1, "Trained models")

        cards = tk.Frame(self.frame)
        cards.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self._network_card(cards).pack(side=tk.LEFT, fill=tk.Y)
        self._training_card(cards).pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))

        self.status = tk.Label(self.frame, anchor="w", font=("monospace", 10))
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(0, pad))
        box = tk.Frame(self.frame)
        box.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        bar = tk.Scrollbar(box)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.text = tk.Text(box, height=12, font=("monospace", 9), wrap=tk.NONE,
                            yscrollcommand=bar.set, state=tk.DISABLED)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        bar.config(command=self.text.yview)
        self.reload()
        if not self.torch:
            self.say(TORCH_HINT)

    def _list(self, parent, column, title):
        frame = tk.LabelFrame(parent, text=title, padx=C.UI_PADDING, pady=C.UI_PADDING)
        frame.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else C.UI_PADDING, 0))
        box = tk.Frame(frame, relief=tk.SUNKEN, borderwidth=1)
        box.pack(side=tk.TOP, fill=tk.X)
        rows = RowList(box, C.TRAIN_LIST_ROWS)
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
        card = tk.LabelFrame(parent, text="Network", padx=C.UI_PADDING, pady=C.UI_PADDING)
        self.kind = tk.StringVar(value=C.MODEL_KIND)
        kinds = tk.Frame(card)
        kinds.pack(side=tk.TOP, anchor="w")
        radio_row(kinds, C.MODEL_KINDS, self.kind)
        grid = tk.Frame(card)
        grid.pack(side=tk.TOP, anchor="w")

        def field(key, label, lo, hi, whole, start, unit=""):
            return SimpleNamespace(key=key, label=label, lo=lo, hi=hi, whole=whole,
                                   start=start, unit=unit)
        self.fields = [
            field("channels", "Channels", 1, C.MODEL_CHANNELS_MAX, True, C.MODEL_CHANNELS,
                  "features per layer"),
            field("layers", "Layers", 1, C.MODEL_LAYERS_MAX, True, C.MODEL_LAYERS,
                  "dilation 1, 2, 4, ..."),
            field("kernel", "Kernel", 2, C.MODEL_KERNEL_MAX, True, C.MODEL_KERNEL, "frames"),
            field("dropout", "Dropout", 0, 0.95, False, C.MODEL_DROPOUT, "fraction")]
        self.boxes = {}
        self._fields(grid, self.fields, self.boxes)
        tk.Label(card, text="Inputs (TCN; the graph network uses positions and velocities)",
                 anchor="w").pack(side=tk.TOP, anchor="w", pady=(C.UI_PADDING, 0))
        self.inputs = {}
        row = tk.Frame(card)
        row.pack(side=tk.TOP, anchor="w")
        for key, name in C.MODEL_INPUTS.items():
            self.inputs[key] = tk.BooleanVar(value=key in C.MODEL_INPUTS_START)
            tk.Checkbutton(row, text=name, variable=self.inputs[key]).pack(side=tk.LEFT)
        return card

    def _training_card(self, parent):
        card = tk.LabelFrame(parent, text="Training", padx=C.UI_PADDING, pady=C.UI_PADDING)
        grid = tk.Frame(card)
        grid.pack(side=tk.TOP, anchor="w")

        def field(key, label, lo, hi, whole, start, unit=""):
            return SimpleNamespace(key=key, label=label, lo=lo, hi=hi, whole=whole,
                                   start=start, unit=unit)
        more = [
            field("epochs", "Epochs", 1, C.TRAIN_EPOCHS_MAX, True, C.TRAIN_EPOCHS),
            field("batch", "Batch", 1, C.TRAIN_BATCH_MAX, True, C.TRAIN_BATCH, "windows"),
            field("learning_rate", "Learning rate", 1e-7, 1, False, C.TRAIN_LEARNING_RATE,
                  "Adam"),
            field("smooth", "Smoothing", 0, 100, False, C.TRAIN_SMOOTH,
                  "weight of the frame-to-frame change"),
            field("progress", "Progress", 0, 100, False, C.TRAIN_PROGRESS,
                  "weight of the phase progress; 0 = off"),
            field("seed", "Seed", 0, SEED_MAX, True, 0)]
        self.fields += more
        row = self._fields(grid, more, self.boxes)
        tk.Label(grid, text="Device").grid(row=row, column=0, sticky="w")
        self.device = tk.StringVar(value=C.TRAIN_DEVICES[0])
        devices = tk.Frame(grid)
        devices.grid(row=row, column=1, columnspan=2, sticky="w", padx=C.UI_PADDING)
        radio_row(devices, {d: d for d in C.TRAIN_DEVICES}, self.device)
        tk.Label(grid, text="Name").grid(row=row + 1, column=0, sticky="w")
        self.name_box = tk.Entry(grid, width=20)
        self.name_box.insert(0, self._next_name())
        self.name_box.grid(row=row + 1, column=1, columnspan=2, sticky="w", padx=C.UI_PADDING)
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
        self.model_list.show(rows, [("Delete", self.delete_model)], self.pick_model)
        m = self._datasets.get(self.dataset_dir)
        self.data_facts.config(text="Click a dataset to train on it" if m is None else (
            f"{len(m['nodes'])} labels, window {m.get('window_s', '?')} s, "
            f"spliced {m.get('splice_percent', '?')} %, sex {m.get('sex', '?')}\n"
            + ", ".join(" > ".join(n) for n in m["nodes"] if len(n) == 1)))
        self._show_metrics()
        self._sync()

    def pick_dataset(self, path):
        self.dataset_dir = path
        self._show()

    def pick_model(self, path):
        self.model_dir = path
        self._show()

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
        try:
            train.delete(path)
        except (OSError, ValueError) as err:
            problem = f"Could not delete: {err}"
        self.reload()
        self.say(problem or f"Deleted: {path.name}")

    def _show_metrics(self):
        lines = []
        if self.model_dir in self._trained:
            config, result = self._trained[self.model_dir]
            spec = config.get("spec", {})
            lines.append(f"{self.model_dir.name}: {C.MODEL_KINDS.get(config.get('kind'), '?')}"
                         f", channels {config.get('channels')}, layers {config.get('layers')}, "
                         f"kernel {config.get('kernel')}, sees {config.get('receptive_frames')} "
                         f"frames, inputs {', '.join(config.get('inputs', []))}; "
                         f"{spec.get('epochs')} epochs (best {result.get('best_epoch', '?')}) "
                         f"on {config.get('device')}, dataset {config.get('dataset')}")
            for split, r in result.get("results", {}).items():
                lines += ["", f"=== {C.DATASET_SPLITS.get(split, (split,))[0]} ===",
                          *metrics.text(r)]
        self.model_facts.config(text="Click a trained model to see its metrics"
                                if not lines else "")
        self.text.config(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, "\n".join(lines))
        self.text.config(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _spec(self):
        """(TrainSpec, "") from the cards, or (None, what is wrong); bad boxes are marked."""
        values, _, text = check_form(
            self.fields, lambda f, raw: parse_number(raw, f.lo, f.hi, f.whole),
            {key: box.get() for key, box in self.boxes.items()}, self.boxes)
        if text:
            return None, text
        spec = train.TrainSpec(
            self.name_box.get().strip(), str(self.dataset_dir), self.kind.get(),
            values["channels"], values["layers"], values["kernel"], values["dropout"],
            [k for k, v in self.inputs.items() if v.get()], values["epochs"], values["batch"],
            values["learning_rate"], values["smooth"], values["progress"], self.device.get(),
            values["seed"])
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
        self.say(f"Written: {folder}")

    def close(self):
        self.closed = True
