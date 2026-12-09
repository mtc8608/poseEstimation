"""
interface/components/widgets.py

The parts that the tabs and windows share:

    Popup           a window over the others that blocks nothing
    raise_open      brings an open one to the front
    ProgressWindow  one that runs a long job, a step at a time
    ScrollArea      a frame that scrolls
    RowList         rows of a text and buttons in it
    ViewCard        what is drawn on the video, and the buttons of the windows
    TakeForm        whose take, its kind, camera angle and note
    radio_row       radio buttons of a dict
    show_image      puts an image in a label
    free_colour     a colour for a new curve
    video_types     the video files that can be opened
    check_form      checks the fields of a form and marks the bad ones
    mark            marks one
    clear_marks     removes the marks
"""

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

import constants as C
from lib.recordings import subjects

ERROR_BG = "#ffc9c9"   # background of a field that failed its check


# ----------------------------------------------------------------------------
# Small parts
# ----------------------------------------------------------------------------
def radio_row(parent, options: dict, variable, command=None, state=tk.NORMAL,
              side=tk.LEFT, **pack):
    """Radio buttons of key -> name."""
    for key, name in options.items():
        tk.Radiobutton(parent, text=name, value=key, variable=variable, command=command,
                       state=state).pack(side=side, **pack)


def show_image(label, bgr):
    """Put a BGR image in a Label; the caller must keep what this returns."""
    photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    # Without text, width and height the Label sizes itself to the image.
    label.config(image=photo, text="", width=0, height=0)
    return photo


def fit_image(img, room_w: int, room_h: int, default=C.REPLAY_VIDEO_SIZE):
    """img scaled, aspect kept, to fit room_w x room_h px (default while that is not known:
    a widget not placed yet is 1 px)."""
    if room_w <= 1 or room_h <= 1:
        room_w, room_h = default
    h, w = img.shape[:2]
    scale = min(room_w / w, room_h / h)
    if scale == 1:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def free_colour(used) -> str:
    """The first palette colour that is least used."""
    used = list(used)
    return min(C.PLOT_PALETTE, key=used.count)


def video_types() -> list:
    """For a file dialog."""
    return [("Video", " ".join(f"*{t} *{t.upper()}" for t in C.IMPORT_TYPES))]


def clear_marks(boxes: dict):
    for box in boxes.values():
        if hasattr(box, "unmarked_bg"):
            box.config(bg=box.unmarked_bg)


def mark(box):
    """Mark an entry as failing its check; clear_marks removes it. Other widgets are left."""
    if type(box) is tk.Entry:      # a Combobox is one too
        if not hasattr(box, "unmarked_bg"):
            box.unmarked_bg = box.cget("bg")
        box.config(bg=ERROR_BG)


def check_form(fields, parse, raw: dict, boxes: dict):
    """
    Check every field with parse(field, raw value): (values, {key: what is wrong}, text
    about it all). The entries among the boxes of bad fields are marked.
    """
    clear_marks(boxes)
    values, errors, text = {}, {}, ""
    for field in fields:
        try:
            values[field.key] = parse(field, raw.get(field.key))
        except ValueError as err:
            errors[field.key] = str(err)
            text = text or f"{field.label}: {err}"
            mark(boxes.get(field.key))
    if len(errors) > 1:
        text += f"   (+{len(errors) - 1} more)"
    return values, errors, text


# ----------------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------------
def raise_open(popup) -> bool:
    """Bring popup (a Popup or None) to the front if it is open; True if it was."""
    if popup is None or not popup.is_open:
        return False
    popup.lift()
    return True


class Popup:
    """
    A window in front of the one of parent that blocks nothing: the main window stays usable.
    result is what it gives, None until then; on_closed(result) is called once when it closes.
    One of a kind is open at a time: its opener keeps it, and raise_open brings it to the front.
    """

    def __init__(self, parent, title: str, on_closed=None):
        self.result = None
        self.on_closed = on_closed
        self.is_open = True
        self.win = tk.Toplevel(parent)
        self.win.title(title)
        self.win.transient(parent.winfo_toplevel())
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        # Destroyed with its parent: no longer open, and on_closed is not called.
        self.win.bind("<Destroy>", self._destroyed, add="+")

    def _destroyed(self, event):
        if event.widget is self.win:
            self.is_open = False

    def lift(self):
        self.win.deiconify()
        self.win.lift()
        self.win.focus_set()

    def buttons(self, text: str, command, other="Cancel", state=tk.NORMAL):
        """The row of buttons at the end; returns the first one. The other one closes."""
        pad = C.UI_PADDING
        row = tk.Frame(self.win)
        row.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        button = tk.Button(row, text=text, width=10, command=command, state=state)
        button.pack(side=tk.RIGHT)
        tk.Button(row, text=other, width=10, command=self.close).pack(side=tk.RIGHT, padx=pad)
        return button

    def error_label(self):
        label = tk.Label(self.win, fg="red", anchor="w")
        label.pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING)
        return label

    def close(self):
        if not self.is_open:
            return
        self.is_open = False
        try:
            self.win.destroy()
        except tk.TclError:          # the program is being closed
            pass
        if self.on_closed is not None:
            self.on_closed(self.result)


class ProgressWindow(Popup):
    """
    Runs steps, an iterator of (fraction done, text), or (fraction done, text, new lines of
    a log), a step at a time between the main window's events; result is what it returned,
    None if it failed or was cancelled. on_end(result) is called once when the job ends:
    done, failed, or cancelled by closing the window. It closes by itself when all went
    well; one that failed stays to say why.
    """

    def __init__(self, parent, title, steps, on_end=None, on_closed=None):
        super().__init__(parent, title, on_closed)
        self.steps, self.on_end = steps, on_end
        self.job = None
        self.running = True          # the job has not ended
        pad = C.UI_PADDING
        self._above()
        self.bar = ttk.Progressbar(self.win, maximum=1.0, length=420)
        self.bar.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.status = tk.Label(self.win, anchor="w", justify=tk.LEFT, wraplength=420)
        self.status.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self._below()
        self.job = self.win.after(1, self._step)

    def _above(self):
        """Widgets above the bar."""

    def _below(self):
        """Widgets below it."""
        pad = C.UI_PADDING
        self.btn = tk.Button(self.win, text="Cancel", width=10, command=self.close)
        self.btn.pack(side=tk.TOP, anchor="e", padx=pad, pady=pad)

    def _step(self):
        """One step, then give the window time to react."""
        self.job = None
        try:
            done, text, *lines = next(self.steps)
        except StopIteration as end:
            self.result = end.value
            self._ended()
            self._done()
            return
        except Exception as err:     # files, codecs, models and processes fail in many ways
            self._ended()
            self._failed(err)
            return
        self.bar.config(value=done)
        self.status.config(text=text)
        if lines:
            self._log(lines[0])
        self.job = self.win.after(1, self._step)

    def _log(self, lines):
        """New lines of the job's log, for those that have one."""

    def _done(self):
        self.close()

    def _failed(self, err):
        self.status.config(text=f"Failed: {err}", fg="red")
        self.btn.config(text="Close")

    def _ended(self):
        """The job has ended: tell on_end, once."""
        if not self.running:
            return
        self.running = False
        self.steps.close()
        if self.on_end is not None:
            self.on_end(self.result)

    def close(self):
        """Close it; a job that runs is cancelled."""
        if not self.is_open:
            return
        if self.job is not None:
            try:
                self.win.after_cancel(self.job)
            except tk.TclError:
                pass
            self.job = None
        self.result = None if self.running else self.result
        self._ended()
        super().close()


# ----------------------------------------------------------------------------
# Scrolling
# ----------------------------------------------------------------------------
class ScrollArea:
    """Put widgets in inside; add_wheel makes the wheel scroll over them too."""

    def __init__(self, parent, height: int, **inside):
        # Frames do not scroll, so the widgets are in a frame inside a canvas.
        self.canvas = tk.Canvas(parent, highlightthickness=0, height=height)
        bar = tk.Scrollbar(parent, command=self.canvas.yview)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.config(yscrollcommand=bar.set)
        self.inside = tk.Frame(self.canvas, **inside)
        self.inside.columnconfigure(0, weight=1)
        window = self.canvas.create_window(0, 0, window=self.inside, anchor="nw")
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfig(window, width=e.width))
        self.inside.bind("<Configure>", lambda _e: self.canvas.config(
            scrollregion=self.canvas.bbox("all")))
        # The wheel goes to the widget under it, so every one has this tag.
        self._tag = f"wheel{self.canvas}"
        for event, step in (("<Button-4>", -1), ("<Button-5>", 1)):
            self.canvas.bind_class(self._tag, event, lambda _e, n=step: self._scroll(n))
        self.canvas.bind_class(self._tag, "<MouseWheel>",
                               lambda e: self._scroll(-1 if e.delta > 0 else 1))
        self.add_wheel(self.canvas, self.inside)

    def add_wheel(self, *widgets):
        for widget in widgets:
            widget.bindtags((*widget.bindtags(), self._tag))

    def _scroll(self, step):
        if self.canvas.yview() != (0.0, 1.0):     # a canvas scrolls even if all is visible
            self.canvas.yview_scroll(step, tk.UNITS)


class RowList(ScrollArea):
    """Rows of a text and buttons; buttons holds those of each row, by its key."""

    def __init__(self, parent, rows: int):
        probe = tk.Button(parent, text=" ")
        super().__init__(parent, rows * probe.winfo_reqheight())
        probe.destroy()
        self.buttons = {}

    def show(self, rows, actions, on_pick=None):
        """
        rows: key -> text; actions: (text of a button, command), which is called with
        the key, as is on_pick when the text is clicked.
        """
        for widget in self.inside.winfo_children():
            widget.destroy()
        self.inside.config(height=1)     # an emptied frame keeps its height otherwise
        self.buttons = {}
        for row, (key, text) in enumerate(rows.items()):
            label = tk.Label(self.inside, text=text, anchor="w")
            label.grid(row=row, column=0, sticky="we")
            if on_pick is not None:
                label.bind("<Button-1>", lambda _e, k=key: on_pick(k))
            self.buttons[key] = []
            for col, (name, command) in enumerate(actions, start=1):
                button = tk.Button(self.inside, text=name, width=6,
                                   command=lambda c=command, k=key: c(k))
                button.grid(row=row, column=col, padx=(C.UI_PADDING, 0))
                self.buttons[key].append(button)
            self.add_wheel(label, *self.buttons[key])
        self.canvas.yview_moveto(0)


# ----------------------------------------------------------------------------
# What is seen
# ----------------------------------------------------------------------------
class ViewCard:
    """
    A card for the choices of what is seen. command() is called when a box is clicked;
    without on_signals there is no Signals button; without video there are no boxes for
    the skeletons on the video; on_units() is called by the box of forces with the mass
    (absolute), which is there only with it; on_physical(physical) by the radios of the
    correction model (C.CORRECTION_MODELS), which are there only with it.
    """

    def __init__(self, parent, on_plots, command=None, on_signals=None, title="View",
                 video=True, on_units=None, on_physical=None):
        pad = C.UI_PADDING
        self.frame = tk.LabelFrame(parent, text=title, padx=pad, pady=pad)
        # BooleanVar holds a checkbox's state; it is read when a frame is drawn.
        self.show_skeleton = tk.BooleanVar(self.frame, value=True)
        self.show_corrected = tk.BooleanVar(self.frame, value=False)
        self.chk_corrected = None
        if video:
            tk.Checkbutton(self.frame, text="Show skeleton", variable=self.show_skeleton,
                           command=command).pack(side=tk.TOP, anchor="w")
            self.chk_corrected = tk.Checkbutton(self.frame, text="Show corrected",
                                                variable=self.show_corrected, command=command)
            self.chk_corrected.pack(side=tk.TOP, anchor="w")
        self.physical = tk.BooleanVar(self.frame, value=C.PHYSICAL_MODEL)
        self.physical_radios = []
        if on_physical is not None:
            for value, name in C.CORRECTION_MODELS.items():
                radio = tk.Radiobutton(self.frame, text=name, value=value,
                                       variable=self.physical,
                                       command=lambda: on_physical(self.physical.get()))
                radio.pack(side=tk.TOP, anchor="w", padx=(2 * pad, 0))
                self.physical_radios.append(radio)
        self.absolute = tk.BooleanVar(self.frame, value=False)
        self.chk_absolute = None
        if on_units is not None:
            self.chk_absolute = tk.Checkbutton(self.frame, text="Forces in N (with mass)",
                                               variable=self.absolute, command=on_units)
            self.chk_absolute.pack(side=tk.TOP, anchor="w")
        tk.Button(self.frame, text="Plots", width=10, command=on_plots) \
            .pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        if on_signals is not None:
            tk.Button(self.frame, text="Signals", width=10, command=on_signals) \
                .pack(side=tk.TOP, anchor="w")


# ----------------------------------------------------------------------------
# The form of a take
# ----------------------------------------------------------------------------
class TakeForm:
    """
    The parts asked for, in their order: "people", "kind", "fov", "note". Each
    has a method that gives its checked value; ValueError says what is wrong. on_add() is
    called by the button, which says add_text, on_change() when the individual or the kind
    changes. locked: the kind cannot be changed.
    """

    def __init__(self, parent, parts, add_text="Add new", on_add=None, on_change=None,
                 locked=False):
        self.frame = tk.Frame(parent)
        self.add_text, self.on_add = add_text, on_add
        self.on_change = on_change or (lambda: None)
        self.state = tk.DISABLED if locked else tk.NORMAL
        for part in parts:
            getattr(self, f"_make_{part}")()

    def _row(self, label=None, above=0):
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING, pady=(above, C.UI_PADDING))
        if label is not None:
            tk.Label(row, text=label).pack(side=tk.LEFT)
        return row

    # --- individual ---------------------------------------------------
    def _make_people(self):
        self.people = []
        row = self._row("Individual", C.UI_PADDING)
        self.person_box = ttk.Combobox(row, width=28, state="readonly")
        self.person_box.bind("<<ComboboxSelected>>", self._person_chosen)
        self.person_box.pack(side=tk.LEFT, padx=C.UI_PADDING)
        row = self._row("New")
        self.name_var = tk.StringVar(self.frame)
        entry = tk.Entry(row, textvariable=self.name_var, width=20)
        entry.pack(side=tk.LEFT, padx=C.UI_PADDING)
        entry.bind("<Return>", lambda _e: self.on_add())
        tk.Button(row, text=self.add_text, command=self.on_add).pack(side=tk.LEFT)
        self.name_var.trace_add("write", lambda *_: self.on_change())

    def reload(self, people, selected_id):
        """Offer these individuals, with one selected, None for no one."""
        self.people = people
        self.person_box.config(values=[person.label for person in people])
        self.person_box.set("")
        for i, person in enumerate(people):
            if person.id == selected_id:
                self.person_box.current(i)

    @property
    def selected(self):
        """The individual selected, or None."""
        row = self.person_box.current()
        return self.people[row] if row >= 0 else None

    def _person_chosen(self, _event):
        self.person_box.selection_clear()      # it marks the text otherwise
        self.on_change()

    def person(self):
        """The selected individual, if they can have takes."""
        if self.name_var.get().strip():
            raise ValueError(f"Use {self.add_text}, or clear the name")
        person = self.selected
        if person is None:
            raise ValueError("Select an individual")
        if not person.ready:
            raise ValueError(person.error or f"{person.id} has no name yet; "
                                             "edit it on the Individuals tab")
        return person

    def add(self):
        """Store a new individual, with only the name typed."""
        field = next(f for f in subjects.FIELDS if f.key == "name")
        try:
            return subjects.create(C.RECORDINGS_DIR,
                                   {"name": subjects.parse(field, self.name_var.get())})
        except (OSError, ValueError) as err:
            raise ValueError(f"{field.label}: {err}" if isinstance(err, ValueError)
                             else f"Could not add: {err}") from None

    # --- kind ---------------------------------------------------------
    def _make_kind(self):
        row = self._row("Take")
        self.kind_var = tk.StringVar(self.frame, value=next(iter(C.TAKE_KINDS)))
        radio_row(row, C.TAKE_KINDS, self.kind_var, self.on_change, self.state)

    def kind(self) -> str:
        return self.kind_var.get()

    # --- camera angle and note ----------------------------------------
    def _make_fov(self):
        row = self._row("Horizontal field of view (°)")
        self.hfov_var = tk.StringVar(self.frame)
        tk.Entry(row, textvariable=self.hfov_var, width=6) \
            .pack(side=tk.LEFT, padx=C.UI_PADDING)
        for name, angle in C.FOV_PRESETS.items():
            tk.Button(row, text=f"{name} {angle:g}",
                      command=lambda a=angle: self.hfov_var.set(f"{a:g}")).pack(side=tk.LEFT)

    def set_size(self, w: int, h: int):
        """Suggest the angle for a video of this size."""
        preset = C.FOV_PRESETS[C.FOV_PORTRAIT if h > w else C.FOV_LANDSCAPE]
        self.hfov_var.set(f"{preset:g}")

    def hfov(self) -> float:
        try:
            return subjects.parse(subjects.HFOV, self.hfov_var.get())
        except ValueError as err:
            raise ValueError(f"{subjects.HFOV.label}: {err}") from None

    def _make_note(self):
        self.note_var = tk.StringVar(self.frame)
        tk.Entry(self._row("Note", C.UI_PADDING), textvariable=self.note_var, width=50) \
            .pack(side=tk.LEFT, fill=tk.X, expand=True, padx=C.UI_PADDING)

    def note(self) -> str:
        return self.note_var.get().strip()
