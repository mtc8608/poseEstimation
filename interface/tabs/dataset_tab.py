"""
interface/tabs/dataset_tab.py

The Dataset tab of interface/user_interface.py: writes datasets of generated subjects that
make the movements of chosen takes, to train models that tell movements apart
(lib/recordings/dataset.py):

    +-----------+----------------------------------------------------------------------+
    |  tree of  |  Splits                                                              |
    |  folders  |   Train (n takes)       Validation (n takes)    Test (n takes)       |
    |  and      |   take  n segments [Remove] ...                 ...                  |
    |  videos,  |   Labels: ...           Labels: ...             Labels: ...          |
    |  several  |   [Add to Train]        [Add to Validation]     [Add to Test]        |
    |  selected +--------------------------------+-------------------------------------+
    |           |  Generate                      |  Windows                            |
    |           |  Sex [mixed v]                 |  Total [1000]                       |
    |           |  a box per kind of noise       |  Train % [70]  Validation % [15] .. |
    +-----------+                                |  Seed [...] [New seed]              |
    | Datasets  |                                |  Window s, Step min s, Step max s   |
    |  data_001 |                                |  Spliced %, Pieces, Blend s         |
    |  data_002 |                                |  Name [dataset_001]                 |
    | [New dat.]|                                |  [Generate dataset]                 |
    | [Delete]  |                                |                                     |
    |           +--------------------------------+-------------------------------------+
    +-----------+----------------------------------------------------------------------+
    |  status                                                                          |
    +----------------------------------------------------------------------------------+

The tree is that of Replay (interface/components/file_tree.py), with several rows selectable:
"Add to ..." puts the selected videos, and those in the selected folders, in a split. A take
can be in one split only; adding it to another moves it. Only takes that can be generated
are added: MediaPipe's, in an individual's folder whose model is accepted, with annotated
segments (Annotate tab); a row shows how many, the lines below a split the labels found, one
label path per line on the colour of its exercise (constants.ANNOTATE_COLOURS), in white
on the dark ones. The take list and the labels have a fixed height (C.DATASET_LIST_ROWS,
C.DATASET_LABEL_ROWS) and scroll, so the cards below stay in the window. In the
tree each video in a split has that split's background (constants.DATASET_SPLIT_TINTS). The
Generate card is that of the Population tab (interface/components/generation_card.py);
"mixed" draws each sample's sex. The Windows card sets how many 1 s windows (Window s) are
cut, how far apart, and how many movements are spliced from pieces of several takes. The
splits are kept until the program closes, not saved.

Generate dataset runs lib.recordings.dataset.build in the worker, into
constants.DATASETS_DIR/<name>; an existing dataset is never overwritten.

The Datasets list under the tree holds the datasets written (lib.learning.train.datasets),
read again on coming to the tab and after one is written or deleted. Clicking one fills the
cards with what it was made of, from its manifest: the takes of each split (those whose video
is gone, or that can no longer be generated, are left out and named in the status line), the
sex and the noise limits, and the Windows card. The name is a new free one, so Generate makes
a new dataset from them. New dataset empties the splits and puts the cards back to their
start values. Delete deletes the dataset clicked for good, after a confirmation, through
lib.learning.train.delete, as on the Train tab.
"""

import csv
import secrets
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import messagebox
from types import SimpleNamespace

import constants as C
from lib.common.values import parse_number
from lib.learning import train
from lib.recordings import annotations, dataset, replay, subjects
from interface.components.file_tree import with_tree
from interface.components.generation_card import GenerationCard
from interface.components.widgets import ProgressWindow, RowList, ScrollArea, check_form, mark

SPLITS = dataset.SPLITS
SEED_MAX = 2 ** 32 - 1


class DatasetTab:
    """
    context(path): (kinematic_model block or None, field of view, reason why none) of a video,
    UserInterface._body_model. worker: the lib.common.worker.Worker that writes datasets.
    """

    def __init__(self, parent, context, worker):
        self.context, self.worker = context, worker
        self.takes = {split: {} for split in SPLITS}   # split -> {path: TakeSource}
        self.closed = False
        self._busy = False        # a dataset is being written
        self.progress = None      # its ProgressWindow
        worker.watch(lambda: None if self.closed else self._sync())

        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        self.files, main = with_tree(self.frame, None, None, self.say, multiple=True,
                                     facts=False)
        self._stored = {}             # folder -> manifest of each dataset written
        self.loaded_dir = None        # the dataset clicked, whose settings the cards show
        self._stored_list(self.files.frame)

        card = tk.LabelFrame(main, text="Splits", padx=pad, pady=pad)
        card.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.titles, self.lists, self.btn_add = {}, {}, {}
        self.label_titles, self.label_lines = {}, {}
        for col, (split, (name, _)) in enumerate(C.DATASET_SPLITS.items()):
            card.columnconfigure(col, weight=1, uniform="split")
            column = tk.Frame(card)
            column.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else pad, 0))
            self.titles[split] = tk.Label(column, anchor="w")
            self.titles[split].pack(side=tk.TOP, fill=tk.X)
            box = tk.Frame(column, relief=tk.SUNKEN, borderwidth=1)
            box.pack(side=tk.TOP, fill=tk.X)
            self.lists[split] = RowList(box, C.DATASET_LIST_ROWS)
            self.label_titles[split] = tk.Label(column, anchor="w")
            self.label_titles[split].pack(side=tk.TOP, fill=tk.X)
            box = tk.Frame(column, relief=tk.SUNKEN, borderwidth=1)
            box.pack(side=tk.TOP, fill=tk.X)
            probe = tk.Label(box, text=" ")
            self.label_lines[split] = ScrollArea(box, C.DATASET_LABEL_ROWS
                                                 * probe.winfo_reqheight())
            probe.destroy()
            self.btn_add[split] = tk.Button(column, text=f"Add to {name}",
                                            command=lambda s=split: self.add(s))
            self.btn_add[split].pack(side=tk.TOP, anchor="w", pady=(pad, 0))

        cards = tk.Frame(main)
        cards.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.card = GenerationCard(cards, sex_choices=C.DATASET_SEX_CHOICES)
        self.card.set_sex(C.DATASET_SEX_START)
        self.card.frame.pack(side=tk.LEFT, fill=tk.Y)
        self._samples_card(cards).pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))

        self.status = tk.Label(main, anchor="w", font=("monospace", 10))
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(0, pad))
        self.files.reload()
        self._show()
        self.reload()

    def _samples_card(self, parent):
        """The card of how many windows, the seed, the windows, splicing, the name and Generate."""
        pad = C.UI_PADDING
        card = tk.LabelFrame(parent, text="Windows", padx=pad, pady=pad)
        grid = tk.Frame(card)
        grid.pack(side=tk.TOP, anchor="w")

        def field(key, label, lo, hi, whole, start, unit=""):
            return SimpleNamespace(key=key, label=label, lo=lo, hi=hi, whole=whole, start=start,
                                   unit=unit)
        self.fields = [field("total", "Total", 1, C.DATASET_SAMPLES_MAX, True, C.DATASET_SAMPLES,
                             "windows, all splits")]
        self.fields += [field(split, f"{name} %", 0, 100, False, percent)
                        for split, (name, percent) in C.DATASET_SPLITS.items()]
        self.fields += [
            field("seed", "Seed", 0, SEED_MAX, True, secrets.randbits(32)),
            field("window_s", "Window", 0.01, C.DATASET_WINDOW_MAX_S, False, C.DATASET_WINDOW_S,
                  "s"),
            field("step_min_s", "Step min", 0.01, C.DATASET_WINDOW_MAX_S, False,
                  C.DATASET_STEP_MIN_S, "s, from one window's start to the next"),
            field("step_max_s", "Step max", 0.01, C.DATASET_WINDOW_MAX_S, False,
                  C.DATASET_STEP_MAX_S, "s"),
            field("splice_percent", "Spliced %", 0, 100, False, C.DATASET_SPLICE_PERCENT,
                  "of the movements, from pieces of several takes"),
            field("splice_pieces", "Pieces", 2, C.DATASET_SPLICE_PIECES_MAX, True,
                  C.DATASET_SPLICE_PIECES, "in each spliced movement"),
            field("blend_s", "Blend", 0, C.DATASET_WINDOW_MAX_S, False, C.DATASET_BLEND_S,
                  "s, at each join")]
        self.boxes = {}
        grey = ("TkDefaultFont", 8)
        for row, f in enumerate(self.fields):
            tk.Label(grid, text=f.label).grid(row=row, column=0, sticky="w")
            box = tk.Entry(grid, width=12)
            box.insert(0, str(f.start) if f.key == "seed" else f"{f.start:g}")
            box.grid(row=row, column=1, sticky="w", padx=pad)
            self.boxes[f.key] = box
            if f.key == "seed":
                tk.Button(grid, text="New seed", command=self.new_seed) \
                    .grid(row=row, column=2, sticky="w")
            elif f.unit:
                tk.Label(grid, text=f.unit, font=grey, fg="grey30").grid(
                    row=row, column=2, sticky="w")
        tk.Label(grid, text="Name").grid(row=len(self.fields), column=0, sticky="w")
        self.name_box = tk.Entry(grid, width=20)
        self.name_box.insert(0, dataset.next_name())
        self.name_box.grid(row=len(self.fields), column=1, columnspan=2, sticky="w", padx=pad)
        self.btn_generate = tk.Button(card, text="Generate dataset", command=self.generate)
        self.btn_generate.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        return card

    def say(self, text: str):
        self.status.config(text=text)

    def _sync(self):
        """Set the buttons from the current state, in one place."""
        free = tk.DISABLED if self._busy or self.closed else tk.NORMAL
        for button in (*self.btn_add.values(), self.btn_new):
            button.config(state=free)
        self.btn_delete.config(state=free if self.loaded_dir is not None else tk.DISABLED)
        has_takes = any(self.takes.values()) and not self.worker.busy
        self.btn_generate.config(state=free if has_takes else tk.DISABLED)
        for rows in self.lists.values():
            for buttons in rows.buttons.values():
                for button in buttons:
                    button.config(state=free)

    def _show(self):
        """The takes and labels of each split, as they are now."""
        # One colour per exercise (first label), the same in every split.
        firsts = sorted({label.split(" > ")[0] for takes in self.takes.values()
                         for t in takes.values() for label in t.label_paths})
        for split, (name, _) in C.DATASET_SPLITS.items():
            takes = self.takes[split]
            self.titles[split].config(
                text=f"{name} ({len(takes)} take{'' if len(takes) == 1 else 's'})")
            self.lists[split].show(
                {path: f"{t.id}   {len(t.segments)} segment{'' if len(t.segments) == 1 else 's'}"
                 for path, t in takes.items()},
                [("Remove", lambda p, s=split: self.remove(s, p))])
            labels = sorted({label for t in takes.values() for label in t.label_paths})
            self.label_titles[split].config(text="Labels:" if labels else "Labels: -")
            area = self.label_lines[split]
            lines = area.inside
            for child in lines.winfo_children():
                child.destroy()
            lines.config(height=1)       # an emptied frame keeps its height otherwise
            for label in labels:
                colour = C.ANNOTATE_COLOURS[firsts.index(label.split(" > ")[0])
                                            % len(C.ANNOTATE_COLOURS)]
                r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
                dark = 0.299 * r + 0.587 * g + 0.114 * b < C.ANNOTATE_DARK_BELOW
                line = tk.Label(lines, text=label, anchor="w", bg=colour,
                                fg="white" if dark else "black")
                line.pack(side=tk.TOP, fill=tk.X)
                area.add_wheel(line)
            area.canvas.yview_moveto(0)
        self.files.mark({path: split for split in SPLITS for path in self.takes[split]})
        self._sync()

    # ------------------------------------------------------------------
    # Takes of the splits
    # ------------------------------------------------------------------
    def _eligible(self, path: Path):
        """(TakeSource, "") of a video windows can be made from, else (None, why not)."""
        path = path.resolve()
        if subjects.person_folder(path) is None:
            return None, "not in an individual's folder"
        try:
            key = replay.pose_model(path)
        except (OSError, ValueError, csv.Error) as err:
            return None, f"no raw CSV that can be read ({err})"
        if key != C.CALIB_MODEL:
            return None, f"needs {C.POSE_MODELS[C.CALIB_MODEL]}"
        model, hfov, reason = self.context(path)
        if model is None:
            return None, reason
        try:
            _frames, segments = annotations.load(path)
        except (OSError, ValueError) as err:
            return None, str(err)
        if not segments:
            return None, "no annotated segments"
        return dataset.TakeSource(path, model, hfov, segments), ""

    def _videos(self) -> list[Path]:
        """The selected videos, and those in the selected folders, each once."""
        found = []
        for path in self.files.selected():
            if path.is_dir():
                found += sorted(p for p in path.rglob("*")
                                if p.is_file() and p.suffix.lower() in C.IMPORT_TYPES
                                and not any(part.startswith(".")
                                            for part in p.relative_to(path).parts))
            else:
                found.append(path)
        return list(dict.fromkeys(p.resolve() for p in found))

    def add(self, split: str):
        """Put the selected videos in a split; those in another one move."""
        if self._busy or self.closed:
            return
        videos = self._videos()
        if not videos:
            self.say("Select videos or folders in the tree first")
            return
        added, moved, refused, why = 0, 0, 0, ""
        for path in videos:
            take, reason = self._eligible(path)
            if take is None:
                refused += 1
                why = why or f"{path.name}: {reason}"
                continue
            for other in SPLITS:
                if other != split and self.takes[other].pop(path, None) is not None:
                    moved += 1
            added += path not in self.takes[split]
            self.takes[split][path] = take
        self._show()
        text = f"{C.DATASET_SPLITS[split][0]}: {added} added"
        if moved:
            text += f", {moved} moved from other splits"
        if refused:
            text += f", {refused} not added ({why}{', ...' if refused > 1 else ''})"
        self.say(text + self._missing_labels())

    def remove(self, split: str, path: Path):
        if self._busy or self.closed:
            return
        self.takes[split].pop(path, None)
        self._show()
        self.say(f"{C.DATASET_SPLITS[split][0]}: {path.name} removed" + self._missing_labels())

    def _missing_labels(self) -> str:
        """A note of the labels of the other splits that the first one lacks; "" if none."""
        first, *rest = SPLITS
        known = {label for t in self.takes[first].values() for label in t.label_paths}
        missing = sorted({label for s in rest for t in self.takes[s].values()
                          for label in t.label_paths} - known)
        if not missing:
            return ""
        return f"   Not in {C.DATASET_SPLITS[first][0]}: {', '.join(missing)}"

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    def new_seed(self):
        self.boxes["seed"].delete(0, tk.END)
        self.boxes["seed"].insert(0, str(secrets.randbits(32)))

    def _spec(self):
        """(DatasetSpec, "") from the cards, or (None, what is wrong); bad boxes are marked."""
        values, _, text = check_form(
            self.fields, lambda f, raw: parse_number(raw, f.lo, f.hi, f.whole),
            {key: box.get() for key, box in self.boxes.items()}, self.boxes)
        variation, problem = self.card.variation()
        if text or problem:
            return None, text or problem
        percents = {split: values[split] for split in SPLITS}
        if abs(sum(percents.values()) - 100) > 1e-9:
            for split in SPLITS:
                mark(self.boxes[split])
            return None, f"the percentages add up to {sum(percents.values()):g}, not 100"
        takes = {}
        for split in SPLITS:          # the models as they are now
            takes[split] = []
            for path in self.takes[split]:
                take, reason = self._eligible(path)
                if take is None:
                    return None, f"{path.name}: {reason}"
                takes[split].append(take)
        spec = dataset.DatasetSpec(
            self.name_box.get().strip(), values["seed"], values["total"], percents,
            self.card.sex.get(), asdict(variation), values["window_s"], values["step_min_s"],
            values["step_max_s"], values["splice_percent"], values["splice_pieces"],
            values["blend_s"], takes)
        return (None, problem) if (problem := dataset.check(spec)) else (spec, "")

    def generate(self):
        """Write a dataset in a progress window."""
        if self._busy or self.closed:
            return
        if self.worker.busy:
            self.say(f"Busy with {self.worker.title}: wait for it to end")
            return
        spec, text = self._spec()
        if spec is None:
            self.say(f"Not generated: {text}")
            return
        counts = dataset.counts(spec.total, spec.percents)
        title = f"Dataset {spec.name}"
        try:
            steps = self.worker.run("lib.recordings.dataset:build", spec, title=title)
        except Exception as err:     # busy, or its process cannot start
            self.say(f"Not generated: {err}")
            return
        self._busy = True
        self.progress = ProgressWindow(self.frame, title, steps,
                                       on_end=lambda folder: self._generated(folder, counts))
        self._sync()

    def _generated(self, folder, counts):
        """Writing a dataset has ended; folder is None if it failed or was cancelled."""
        self._busy = False
        if self.closed:
            return
        self._sync()
        if folder is None:
            self.say(f"Not generated: {self.worker.note or 'cancelled'}")
            return
        self.name_box.delete(0, tk.END)
        self.name_box.insert(0, dataset.next_name())
        self.reload()
        self.say(f"Written: {folder}   " + "   ".join(
            f"{C.DATASET_SPLITS[s][0]} {n}" for s, n in counts.items()))

    # ------------------------------------------------------------------
    # Datasets written: the list under the tree, loading one into the cards
    # ------------------------------------------------------------------
    def _stored_list(self, parent):
        """The Datasets list and the New dataset button, under the tree in parent."""
        pad = C.UI_PADDING
        card = tk.LabelFrame(parent, text="Datasets", padx=pad, pady=pad)
        # Below the tree and above Refresh: packed before the tree's own frame.
        card.pack(side=tk.BOTTOM, fill=tk.X, padx=(pad, 0), pady=(pad, 0),
                  before=self.files.tree.master)
        box = tk.Frame(card, relief=tk.SUNKEN, borderwidth=1)
        box.pack(side=tk.TOP, fill=tk.X)
        self.store_list = RowList(box, C.DATASET_STORE_ROWS)
        self.btn_new = tk.Button(card, text="New dataset", command=self.new_dataset)
        self.btn_new.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        self.btn_delete = tk.Button(card, text="Delete",
                                    command=lambda: self.delete_dataset(self.loaded_dir))
        self.btn_delete.pack(side=tk.TOP, anchor="w", pady=(pad, 0))

    def reload(self):
        """Read the datasets written again (on coming to the tab, after writing or deleting)."""
        self._stored = dict(train.datasets())
        if self.loaded_dir not in self._stored:
            self.loaded_dir = None
        self.store_list.show(
            {p: ("▸ " if p == self.loaded_dir else "  ") + p.name
             for p, m in self._stored.items()},
            [], self.load)
        self._sync()

    def _set_box(self, box, value):
        box.delete(0, tk.END)
        box.insert(0, value)

    def _fill(self, values: dict, sex: str, variation: dict):
        """Put values (field key -> number), sex and the noise limits in the cards."""
        for f in self.fields:
            if f.key in values:
                self._set_box(self.boxes[f.key], str(int(values[f.key])) if f.whole
                              else f"{values[f.key]:g}")
        self.card.set_sex(sex)
        self.card.set_variation(variation)
        self._set_box(self.name_box, dataset.next_name())

    def load(self, path: Path):
        """Fill the splits and cards with what the dataset of path was made of."""
        if self._busy or self.closed:
            return
        m = self._stored.get(path)
        if m is None:
            return
        self.takes = {split: {} for split in SPLITS}
        left_out = []
        for split in SPLITS:
            for t in m.get("takes", {}).get(split, []):
                take_id = t.get("take", "?")
                video = dataset.take_video(take_id)
                take, reason = (None, "video not found") if video is None \
                    else self._eligible(video)
                if take is None:
                    left_out.append(f"{take_id}: {reason}")
                    continue
                self.takes[split][video.resolve()] = take
        values = {key: m[key] for key in ("total", "seed", "window_s", "step_min_s",
                                          "step_max_s", "splice_percent", "splice_pieces",
                                          "blend_s") if key in m}
        values.update({split: m.get("percents", {}).get(split, 0) for split in SPLITS})
        self._fill(values, m.get("sex", C.DATASET_SEX_START), m.get("variation", {}))
        self.loaded_dir = path
        self._show()
        self.reload()
        text = f"Loaded the settings of {path.name}"
        if left_out:
            text += (f"; {len(left_out)} take{'' if len(left_out) == 1 else 's'} left out: "
                     + "; ".join(left_out))
        self.say(text + self._missing_labels())

    def new_dataset(self):
        """Empty the splits and put the cards back to their start values."""
        if self._busy or self.closed:
            return
        self.takes = {split: {} for split in SPLITS}
        values = {f.key: f.start for f in self.fields}
        values["seed"] = secrets.randbits(32)
        self._fill(values, C.DATASET_SEX_START,
                   {key: v[1] for key, v in C.GENERATED_VARIATIONS.items()})
        self.loaded_dir = None
        self._show()
        self.reload()
        self.say("New dataset: add takes to the splits")

    def delete_dataset(self, path):
        """Delete a dataset for good, after a confirmation; models trained on it are kept."""
        if self._busy or self.closed or path is None:
            return
        users = [p.name for p, config, _ in train.trained()
                 if config.get("dataset") == path.name]
        text = f"Delete the dataset {path.name}? It cannot be recovered."
        if users:
            text += (f"\n\nTrained on it: {', '.join(users)}. They are kept, with their "
                     "metrics, but cannot be trained on it again.")
        if not messagebox.askyesno("Delete dataset", text, default=messagebox.NO,
                                   icon=messagebox.WARNING, parent=self.frame):
            return
        problem = ""
        try:
            train.delete(path)
        except (OSError, ValueError) as err:
            problem = f"Could not delete: {err}"
        self.reload()
        self._set_box(self.name_box, dataset.next_name())
        self.say(problem or f"Deleted: {path.name}")

    def close(self):
        self.closed = True
        if self.progress is not None:
            self.progress.close()          # a dataset being written is cancelled
