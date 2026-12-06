"""
interface/components/results_window.py

The Results window of a trained model, opened from the Train tab (interface/tabs/train_tab.py)
and from the training window when a training ends:

    +----------------------------------------------------------------------------------+
    |  [Summary] [History] [ROC / PR] [Calibration] [Confusion] ...       Text pt [25]  |
    |  Level [Exercise v]  Under [All v]  (o) Validation (o) Test                      |
    |  Thresholds [Max F1 (model's) v]  Min. P [0.6]  Fixed [0.5]  [==] [Compute intervals]
    |  status                                                                          |
    |  +----------------------------------------------------------------------------+  |
    |  |  the page                                                                  |  |
    +----------------------------------------------------------------------------------+

    open_results   opens the window of a model, or brings it to the front (one per model)
    close_results  closes it, if open (before the model is deleted)

An ordinary window: the app stays usable, and several models' windows can be side by side.
The pages are drawn in a process of their own (interface/processes/results_process.py),
started when the window opens and ended when it closes, so nothing here waits for a drawing:
the newest request is sent when the one before has been drawn. The page is drawn again at the
window's size once a resize has rested C.RESULTS_RESIZE_MS. Text pt is the base size of the
pages' text (C.RESULTS_FONT_PT, in Tk's points, so the screen's scaling is followed); a new
size is stored as its Settings field and the page drawn again. Compute intervals runs the
bootstrap of the view (lib/learning/results.py), with its progress in the bar; the Summary and
Prevalence pages then show the intervals, which are kept in the model's folder.
"""

import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

import constants as C
import settings
from lib.common import worker
from lib.common.values import parse_number
from lib.learning import results
from interface.components.widgets import clear_marks, mark, radio_row

_open = {}                 # model folder -> its ResultsWindow


def open_results(parent, model_dir):
    """Open the Results window of a model, or bring it to the front."""
    model_dir = Path(model_dir).resolve()
    window = _open.get(model_dir)
    if window is not None:
        window.win.deiconify()
        window.win.lift()
        window.win.focus_set()
        return window
    window = ResultsWindow(parent, model_dir)
    _open[model_dir] = window
    return window


def close_results(model_dir):
    window = _open.get(Path(model_dir).resolve())
    if window is not None:
        window.close()


class ResultsWindow:

    def __init__(self, parent, model_dir: Path):
        self.model_dir = model_dir
        self.process = self._conn = None
        self._wanted = None          # request not sent yet: (kind, page, View, size, text pt)
        self._busy = False           # a drawing (or intervals) is being made
        self._job = self._resize_job = None
        self._photo = None
        pad = C.UI_PADDING
        self.win = tk.Toplevel(parent)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        try:
            self.outline = results.outline(model_dir)
        except (OSError, ValueError, KeyError) as err:
            self.outline = None
            self.win.title(f"Results: {model_dir.name}")
            tk.Label(self.win, text=f"Cannot read this model's results: {err}", fg="red",
                     padx=pad, pady=pad).pack()
            return
        self.win.title(f"Results: {self.outline.name}")
        self._toolbar()
        w, h = C.RESULTS_SIZE_PX
        self.canvas = tk.Canvas(self.win, width=w, height=h, bg="white", highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._picture = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self._resized)
        try:
            self.process, self._conn = worker.spawn(
                "interface.processes.results_process:serve", str(model_dir))
        except OSError as err:
            self._say(f"Cannot start the drawing process: {err}", error=True)
            return
        self.ask()

    # ------------------------------------------------------------------
    # Choices
    # ------------------------------------------------------------------
    def _toolbar(self):
        pad, o = C.UI_PADDING, self.outline
        pages = tk.Frame(self.win)
        pages.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        self.page = tk.StringVar(value=next(iter(C.RESULTS_PAGES)))
        for key, name in C.RESULTS_PAGES.items():
            tk.Radiobutton(pages, text=name, value=key, variable=self.page, indicatoron=False,
                           padx=pad, command=self.ask).pack(side=tk.LEFT)
        self.font_box = tk.Entry(pages, width=4)
        self.font_box.insert(0, str(C.RESULTS_FONT_PT))
        self.font_box.bind("<Return>", lambda _e: self._font_changed())
        self.font_box.bind("<FocusOut>", lambda _e: self._font_changed())
        self.font_box.pack(side=tk.RIGHT)
        tk.Label(pages, text="Text pt").pack(side=tk.RIGHT, padx=pad)

        view = tk.Frame(self.win)
        view.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        tk.Label(view, text="Level").pack(side=tk.LEFT)
        self.levels = {(C.RESULTS_LEVEL_NAMES[d - 1] if d <= len(C.RESULTS_LEVEL_NAMES)
                        else f"Level {d}"): d for d in range(1, o.depth + 1)}
        self.level = ttk.Combobox(view, state="readonly", width=10, values=list(self.levels))
        self.level.current(0)
        self.level.bind("<<ComboboxSelected>>", self._level_chosen)
        self.level.pack(side=tk.LEFT, padx=(pad, 3 * pad))
        tk.Label(view, text="Under").pack(side=tk.LEFT)
        self.parent = ttk.Combobox(view, state="readonly", width=28)
        self.parent.bind("<<ComboboxSelected>>", lambda _e: self.ask())
        self.parent.pack(side=tk.LEFT, padx=(pad, 3 * pad))
        self.split = tk.StringVar(value=o.splits[-1] if o.splits else "test")
        radio_row(view, {s: C.DATASET_SPLITS[s][0] for s in o.splits}, self.split,
                  command=self.ask)

        rule = tk.Frame(self.win)
        rule.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(pad, 0))
        tk.Label(rule, text="Thresholds").pack(side=tk.LEFT)
        saved = o.thresholds
        # the model's own rule is marked; another one is tuned on Validation
        self.rules = {name + (" (model's)" if key == saved.get("rule") else ""): key
                      for key, name in C.TRAIN_THRESHOLD_RULES.items()}
        self.rule = ttk.Combobox(rule, state="readonly", width=20, values=list(self.rules))
        own = [n for n, k in self.rules.items() if k == saved.get("rule")]
        self.rule.set(own[0] if own else C.TRAIN_THRESHOLD_RULES[C.TRAIN_THRESHOLD_RULE])
        self.rule.bind("<<ComboboxSelected>>", lambda _e: self.ask())
        self.rule.pack(side=tk.LEFT, padx=pad)
        self.boxes = {}
        for key, label, start in (
                ("min_precision", "Min. P", saved.get("min_precision", C.TRAIN_MIN_PRECISION)),
                ("fixed", "Fixed", saved.get("fixed", C.TRAIN_THRESHOLD))):
            tk.Label(rule, text=label).pack(side=tk.LEFT, padx=(pad, 0))
            box = tk.Entry(rule, width=6)
            box.insert(0, f"{start:g}")
            box.bind("<Return>", lambda _e: self.ask())
            box.bind("<FocusOut>", lambda _e: self.ask())
            box.pack(side=tk.LEFT, padx=pad)
            self.boxes[key] = box
        self.btn_intervals = tk.Button(rule, text="Compute intervals",
                                       command=lambda: self.ask("bootstrap"))
        self.btn_intervals.pack(side=tk.RIGHT)
        self.bar = ttk.Progressbar(rule, maximum=1.0, length=160)
        self.bar.pack(side=tk.RIGHT, padx=pad)
        self.status = tk.Label(self.win, anchor="w")
        self.status.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self._fill_parents()

    def _font_changed(self):
        """The text size was typed: check it, store it as the Settings field, draw again."""
        if self.font_box.get().strip() == str(C.RESULTS_FONT_PT):
            return
        field = next(f for f in settings.FIELDS if f.const == "RESULTS_FONT_PT")
        clear_marks({"font": self.font_box})
        try:
            value = settings.parse(field, self.font_box.get())
            settings.save({**settings.current(), field.key: value})
        except ValueError as err:
            mark(self.font_box)
            self._say(f"Text pt: {err}", error=True)
            return
        except OSError as err:
            self._say(f"Could not save the text size: {err}", error=True)
            return
        self.ask()

    def _text_pt(self) -> float:
        """The base text size in the figures' points: Tk's points, as the screen scales them."""
        return C.RESULTS_FONT_PT * float(self.win.tk.call("tk", "scaling")) * 72 / C.RESULTS_DPI

    def _level_chosen(self, _event=None):
        self._fill_parents()
        self.ask()

    def _fill_parents(self):
        names = ["All"] + self.outline.parents.get(self.levels[self.level.get()], [])
        self.parent.config(values=names, state="readonly" if len(names) > 1 else tk.DISABLED)
        self.parent.current(0)

    def _view(self):
        """The View of the choices, or None if a box is not right (it is marked)."""
        values = {}
        clear_marks(self.boxes)
        for key, box in self.boxes.items():
            try:
                values[key] = parse_number(box.get(), 0, 1)
            except ValueError as err:
                mark(box)
                self._say(f"{key.replace('_', ' ').capitalize()}: {err}", error=True)
                return None
        parent = self.parent.get()
        return results.View(level=self.levels[self.level.get()],
                            parent="" if parent == "All" else parent, split=self.split.get(),
                            rule=self.rules[self.rule.get()], **values)

    # ------------------------------------------------------------------
    # The other process
    # ------------------------------------------------------------------
    def ask(self, kind: str = "page"):
        """Ask for the page of the choices (kind "bootstrap": compute its intervals first)."""
        if self.process is None:
            return
        view = self._view()
        if view is None:
            return
        size = (self.canvas.winfo_width(), self.canvas.winfo_height())
        if min(size) <= 1:                              # not laid out yet
            size = C.RESULTS_SIZE_PX
        self._wanted = (kind, self.page.get(), view, size, self._text_pt())
        if kind == "bootstrap":
            self.bar.config(value=0)
        self._say("Drawing" if kind == "page" else "Computing the intervals")
        self._poll()

    def _resized(self, _event):
        if self._resize_job is not None:
            self.win.after_cancel(self._resize_job)
        self._resize_job = self.win.after(C.RESULTS_RESIZE_MS, self._resize_done)

    def _resize_done(self):
        self._resize_job = None
        if not self._busy:
            self.ask()

    def _poll(self):
        """Take what the process sent, and send the newest request once it is free."""
        if self._job is not None:
            self.win.after_cancel(self._job)
            self._job = None
        try:
            while self._busy and self._conn.poll():
                message = self._conn.recv()
                if message[0] == "progress":
                    self.bar.config(value=message[1])
                    self._say(message[2])
                elif message[0] == "image":
                    data = self._conn.recv_bytes()
                    self._show(Image.frombytes("RGB", message[1], data))
                    self._busy = False
                    self._say("")
                else:                                   # what went wrong, for this request
                    self._busy = False
                    self._say(f"Not drawn: {message[1]}", error=True)
            if self._wanted is not None and not self._busy:
                self._conn.send(self._wanted)
                self._wanted, self._busy = None, True
        except (EOFError, OSError):
            self._drop()
            self._say("The process that draws the pages ended; open the window again",
                      error=True)
            return
        self.btn_intervals.config(state=tk.DISABLED if self._busy else tk.NORMAL)
        if self._busy:
            self._job = self.win.after(C.UI_TICK_MS, self._poll)

    def _show(self, image):
        self._photo = ImageTk.PhotoImage(image)
        self.canvas.itemconfig(self._picture, image=self._photo)

    def _say(self, text: str, error: bool = False):
        if hasattr(self, "status"):
            self.status.config(text=text, fg="red" if error else "black")

    def _drop(self):
        """End the other process."""
        process, conn = self.process, self._conn
        self.process = self._conn = None
        self._wanted, self._busy = None, False
        for job in (self._job, self._resize_job):
            if job is not None:
                self.win.after_cancel(job)
        self._job = self._resize_job = None
        if process is not None:
            conn.close()             # it ends when it notices
            process.join(C.PLOT_STOP_S)
            if process.is_alive():
                process.terminate()
                process.join()

    def close(self):
        self._drop()
        _open.pop(self.model_dir, None)
        self.win.destroy()
