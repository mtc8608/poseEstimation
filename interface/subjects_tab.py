"""
interface/subjects_tab.py

The Individuals tab of interface/user_interface.py, and the prompt that asks whom a take
is of. All checking and storage is in lib/subjects.py; this file only builds the
forms.

    SubjectsTab     list of individuals on the left; on the right the form with
                    their data, the table of their lengths and the list of
                    their takes, each with buttons to play, delete or export it;
                    outside videos can be imported as takes. The individual
                    selected in the list is the active one. The form and the
                    tape measurements are read-only until Edit or Add new is
                    pressed.
    ModelTable      the fitted lengths next to the literature, as ratios or in cm,
                    and the tape measurements.
    FitWindow       modal window: fits the active individual's body lengths from
                    calibration takes, shows them and saves them on request.
    ImportPrompt    modal window: kind, time and camera angle of a video to import.
    ExportPrompt    modal window: format of the exported videos.
    ProgressWindow  modal window: runs an import or export.
    CapturePrompt   modal window: choose an individual, or add one by name, and
                    the kind of take (constants.TAKE_KINDS).
"""

import shutil
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import constants as C
from lib import kinematics, subjects, video
from interface.settings_window import ERROR_BG


def _text(value) -> str:
    """A JSON value as shown in the form."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class ModelTable:
    """
    The body lengths as a grid: fitted value, literature, how far apart they are, and
    the tape measurement. A button switches the fit and the literature between ratios
    to body and centimetres, where the literature is scaled to the person's body. The
    tape column is always in cm; with tape_vars (field key -> StringVar) it holds entry
    boxes, in inputs, else text.
    """

    COLUMNS = (("length", "length", 15), ("fit", "fit ± SD", 14),
               ("lit", "literature ± SD", 15), ("diff", "difference", 10),
               ("z", "z", 6), ("tape", "tape (cm)", 9))    # widths in characters

    def __init__(self, parent, tape_vars=None):
        self.frame = tk.Frame(parent)
        self.data = None       # (model, typed lengths)
        self.absolute = False
        self.inputs = {}       # field key -> Entry
        self.cells = {}        # (length, column) -> Label
        top = tk.Frame(self.frame)
        top.pack(side=tk.TOP, fill=tk.X)
        self.title = tk.Label(top, anchor="w", font=("monospace", 11, "bold"))
        self.title.pack(side=tk.LEFT)
        self.btn = tk.Button(top, command=self._swap)
        self.btn.pack(side=tk.RIGHT)
        grid = tk.Frame(self.frame)
        grid.pack(side=tk.TOP, anchor="w")
        for c, (column, text, width) in enumerate(self.COLUMNS):
            anchor = "w" if column == "length" else "e"
            tk.Label(grid, text=text, width=width, anchor=anchor).grid(row=0, column=c)
            for r, length in enumerate((*kinematics.LENGTHS, "body"), start=1):
                key = subjects.length_key(length)
                if column == "tape" and tape_vars is not None and key is not None:
                    box = tk.Entry(grid, textvariable=tape_vars[key], width=width,
                                   justify=tk.RIGHT)
                    box.grid(row=r, column=c, sticky="e")
                    self.inputs[key] = box
                    continue
                cell = tk.Label(grid, width=width, anchor=anchor)
                cell.grid(row=r, column=c)
                self.cells[length, column] = cell
                if column == "length":
                    cell.config(text=length.replace("_", " "))
        self.text_colour = self.cells["body", "length"].cget("fg")
        self.note = tk.Label(self.frame, anchor="w", justify=tk.LEFT)
        self.note.pack(side=tk.TOP, fill=tk.X)
        self.show(None)
        grid.update_idletasks()
        self.note.config(wraplength=grid.winfo_reqwidth())

    def show(self, model, typed=None):
        """Show a kinematic_model block, None for no model."""
        self.data = None if model is None else (model, typed or {})
        self._fill()

    def _swap(self):
        self.absolute = not self.absolute
        self._fill()

    def _put(self, length, column, text):
        cell = self.cells.get((length, column))
        if cell is not None:      # a tape cell may be an entry box instead
            cell.config(text=text)

    def _fill(self):
        for (length, column), cell in self.cells.items():
            cell.config(fg=self.text_colour)
            if column != "length":
                cell.config(text="")
        self.btn.config(text="Show ratios" if self.absolute else "Show absolute (cm)",
                        state=tk.NORMAL if self.data else tk.DISABLED)
        self.title.config(text="Lengths (cm, estimated)" if self.absolute
                          else "Lengths (ratio to body)")
        if self.data is None:
            self.note.config(text="No fitted model")
            return
        model, typed = self.data
        try:
            rows = kinematics.comparison(model)
        except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
            self.note.config(text="The model in the file cannot be read")     # edited by hand
            return
        for row in rows:
            length, lit = row["key"], row["lit"]
            scale = row["body_cm"] if self.absolute else 1.0
            number = "{:.1f}" if self.absolute else "{:.3f}"
            self._put(length, "fit", f"{number} ± {number}".format(
                row["ratio"] * scale, row["ratio_sd"] * scale))
            self._put(length, "lit", "none" if lit is None else
                      f"{number} ± {number}".format(lit * scale, row["lit_sd"] * scale))
            if lit is not None:
                self._put(length, "diff", f"{100 * (row['ratio'] / lit - 1):+.0f}%")
            if row["z"] is not None:
                self._put(length, "z", f"{row['z']:+.1f}")
                if abs(row["z"]) > C.Z_WARN:
                    for column, *_ in self.COLUMNS:
                        if (length, column) in self.cells:
                            self.cells[length, column].config(fg="red")
            self._put(length, "tape", _text(typed.get(subjects.length_key(length))))
        body = rows[0]["body_cm"] if rows else 0.0
        self._put("body", "fit", f"{body:.1f}" if self.absolute else "1")
        sex = {"male": "men", "female": "women"}.get(model.get("sex"), "both sexes")
        source = {"height": "the height", "mediapipe": "MediaPipe's scale"}.get(
            model.get("body_source"), "the old fit")
        state = "" if model.get("converged", True) else "   NOT CONVERGED"
        self.note.config(text=(
            f"body = torso + thigh + shank, {body:.1f} cm from {source}   "
            f"rms {model.get('rms_px', float('nan')):.2f} px{state}\n"
            f"Literature: ANSUR II, {sex}, with the shoulder moved to the joint centre "
            f"(an assumption). Red: |z| > {C.Z_WARN:g}"))


class SubjectsTab:
    """
    on_active_changed() is called whenever the active individual changes,
    on_play(path) to play the video of a take. on_import(person, path, name, hfov_deg)
    makes a take of a video: a generator of (fraction done, text) that returns a text.
    worker: the lib.worker.Worker that fits.
    """

    def __init__(self, parent, on_active_changed, on_play, on_import, worker):
        self.on_active_changed = on_active_changed
        self.on_play = on_play
        self.on_import = on_import
        self.worker = worker     # lib.worker.Worker
        self.active = None       # Subject selected in the list, or None
        self.mode = "view"       # "view", "edit" (the active one) or "add"
        self.people = []         # Subjects in list order
        self.before = {}         # form contents when editing began

        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)

        left = tk.Frame(self.frame)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=pad, pady=pad)
        # exportselection=False: selecting text elsewhere must not deselect.
        self.listbox = tk.Listbox(left, exportselection=False, width=28)
        self.listbox.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        tk.Button(left, text="Add new", command=self.add).pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))

        right = tk.Frame(self.frame)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        self.heading = tk.Label(right, anchor="w", font=("monospace", 11, "bold"))
        self.heading.pack(side=tk.TOP, fill=tk.X)

        top = tk.Frame(right)
        top.pack(side=tk.TOP, fill=tk.X, pady=pad)
        form = tk.Frame(top)
        form.pack(side=tk.LEFT, anchor="n", fill=tk.X, expand=True)
        form.columnconfigure(1, weight=1)
        self.vars, self.inputs = {}, {}     # key -> StringVar, key -> widget
        # The lengths are typed in the table.
        lengths = {subjects.length_key(length) for length in kinematics.LENGTHS} - {None}
        self.vars.update((key, tk.StringVar(form)) for key in lengths)
        fields = [f for f in subjects.FIELDS if f.kind != "notes" and f.key not in lengths]
        for row, field in enumerate(fields):
            tk.Label(form, text=field.label, anchor="w") \
                .grid(row=row, column=0, sticky="w", padx=(0, pad), pady=2)
            var = tk.StringVar(form)
            if field.kind == "choice":
                box = ttk.Combobox(form, textvariable=var, values=("", *field.choices))
            else:
                box = tk.Entry(form, textvariable=var)
                self.entry_bg = box.cget("bg")
            box.grid(row=row, column=1, sticky="we")
            self.vars[field.key], self.inputs[field.key] = var, box
        tk.Label(form, text="Notes", anchor="w") \
            .grid(row=len(fields), column=0, sticky="nw", pady=2)
        self.notes = tk.Text(form, height=5, width=28)
        self.notes.grid(row=len(fields), column=1, sticky="we", pady=2)

        buttons = tk.Frame(top)
        buttons.pack(side=tk.LEFT, anchor="n", padx=(pad, 0))
        self.btn_edit = tk.Button(buttons, text="Edit", width=10, command=self.edit)
        self.btn_save = tk.Button(buttons, text="Save", width=10, command=self.save)
        self.btn_cancel = tk.Button(buttons, text="Cancel", width=10, command=self.cancel)
        self.btn_fit = tk.Button(buttons, text="Fit model", width=10, command=self.fit)
        self.btn_import = tk.Button(buttons, text="Import", width=10,
                                    command=self.import_video)
        for button in (self.btn_edit, self.btn_save, self.btn_cancel, self.btn_fit,
                       self.btn_import):
            button.pack(side=tk.TOP, pady=(0, pad))
        self.error = tk.Label(right, fg="red", anchor="w")
        self.error.pack(side=tk.TOP, fill=tk.X)

        self.model_table = ModelTable(self.frame, self.vars)
        self.inputs.update(self.model_table.inputs)
        self.model_table.frame.pack(side=tk.LEFT, fill=tk.Y, padx=pad, pady=pad, anchor="n")

        self.takes_label = tk.Label(right, anchor="w")
        self.takes_label.pack(side=tk.TOP, fill=tk.X)
        self.take_buttons = {}      # name of a take -> its Play, Delete, Export
        table = tk.Frame(right, relief=tk.SUNKEN, borderwidth=1)
        table.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.btn_edit.update_idletasks()
        # Frames do not scroll, so the rows are in a frame inside a canvas.
        self.canvas = tk.Canvas(table, highlightthickness=0,
                                height=6 * self.btn_edit.winfo_reqheight())
        bar = tk.Scrollbar(table, command=self.canvas.yview)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.config(yscrollcommand=bar.set)
        self.takes = tk.Frame(self.canvas)
        self.takes.columnconfigure(0, weight=1)
        inside = self.canvas.create_window(0, 0, window=self.takes, anchor="nw")
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfig(inside, width=e.width))
        self.takes.bind("<Configure>", lambda _e: self.canvas.config(
            scrollregion=self.canvas.bbox("all")))
        # The wheel goes to the widget under it, so every one of a row has this tag.
        self.wheel = f"wheel{self.canvas}"
        for event, step in (("<Button-4>", -1), ("<Button-5>", 1)):
            self.canvas.bind_class(self.wheel, event, lambda _e, n=step: self._scroll(n))
        self.canvas.bind_class(self.wheel, "<MouseWheel>",
                               lambda e: self._scroll(-1 if e.delta > 0 else 1))
        for widget in (self.canvas, self.takes):
            self._add_wheel(widget)

        self.reload()

    # ------------------------------------------------------------------
    # List and active individual
    # ------------------------------------------------------------------
    def reload(self):
        """Read the individuals from disk again; ends any editing."""
        was = self.active
        problem = ""
        try:
            self.people = subjects.scan(C.RECORDINGS_DIR)
        except OSError as err:
            self.people, problem = [], str(err)
        self.listbox.delete(0, tk.END)
        for person in self.people:
            self.listbox.insert(tk.END, person.label)
        # IDs restart in every recordings folder, so the folder must match too.
        same = was is not None and any(p.folder == was.folder for p in self.people)
        self._set_active(was.id if same else None)
        if problem:
            self.error.config(text=problem)

    def select(self, subject_id: str):
        self._set_active(subject_id)

    def _set_active(self, subject_id):
        """Make this individual active, None if not listed, and show it."""
        self.mode = "view"
        self.active = next((p for p in self.people if p.id == subject_id), None)
        self._mark_active()
        self._show()
        self.on_active_changed()

    def _mark_active(self):
        """Select the active individual's row in the list."""
        self.listbox.selection_clear(0, tk.END)
        if self.active is not None:
            row = [p.id for p in self.people].index(self.active.id)
            self.listbox.selection_set(row)
            self.listbox.see(row)

    def _on_select(self, _event):
        rows = self.listbox.curselection()
        if not rows:
            return
        chosen = self.people[rows[0]].id
        if self.active is not None and chosen == self.active.id and self.mode != "add":
            return
        if self.confirm_discard():
            self._set_active(chosen)
        else:
            self._mark_active()

    # ------------------------------------------------------------------
    # Form
    # ------------------------------------------------------------------
    def _form(self) -> dict:
        """What the form holds, as text."""
        values = {key: var.get() for key, var in self.vars.items()}
        values["notes"] = self.notes.get("1.0", "end-1c")
        return values

    def _fill(self, data: dict):
        for key, var in self.vars.items():
            var.set(_text(data.get(key)))
        self.notes.config(state=tk.NORMAL)    # a disabled Text ignores inserts
        self.notes.delete("1.0", tk.END)
        self.notes.insert("1.0", _text(data.get("notes")))

    def _clear_errors(self):
        self.error.config(text="")
        for box in self.inputs.values():
            if isinstance(box, tk.Entry) and not isinstance(box, ttk.Combobox):
                box.config(bg=self.entry_bg)

    def _show(self):
        """Put the active individual in the form and the model table."""
        data = self.active.data if self.active else {}
        # Lengths copied from a fit by older versions are not tape measurements.
        typed = subjects.typed_lengths(data)
        self._fill({key: typed.get(key) if key in self.model_table.inputs else value
                    for key, value in data.items()})
        self.model_table.show(data.get("kinematic_model"))
        self._clear_errors()
        names, problem = [], ""
        try:
            names = subjects.takes(self.active) if self.active else []
        except OSError as err:
            problem = str(err)
        self._list_takes(names)
        if self.active is not None and self.active.error:
            problem = self.active.error
        self.error.config(text=problem)
        self._sync()

    def _add_wheel(self, widget):
        widget.bindtags((*widget.bindtags(), self.wheel))

    def _scroll(self, step):
        if self.canvas.yview() != (0.0, 1.0):     # a canvas scrolls even if all is visible
            self.canvas.yview_scroll(step, tk.UNITS)

    def _list_takes(self, names):
        for widget in self.takes.winfo_children():
            widget.destroy()
        self.takes.config(height=1)     # an emptied frame keeps its height otherwise
        self.take_buttons = {}
        for row, name in enumerate(names):
            label = tk.Label(self.takes, text=name, anchor="w")
            label.grid(row=row, column=0, sticky="we")
            self._add_wheel(label)
            buttons = []
            for col, (text, command) in enumerate((("Play", self.play),
                                                   ("Delete", self.delete_take),
                                                   ("Export", self.export_take)), start=1):
                button = tk.Button(self.takes, text=text, width=6,
                                   command=lambda c=command, n=name: c(n))
                button.grid(row=row, column=col, padx=(C.UI_PADDING, 0))
                self._add_wheel(button)
                buttons.append(button)
            self.take_buttons[name] = buttons
        self.canvas.yview_moveto(0)
        self.takes_label.config(text=f"Takes: {len(names)}")

    def _sync(self):
        """Set the widget states from the current state, in one place."""
        editing = self.mode != "view"
        for field in subjects.FIELDS:
            if field.kind == "notes":
                self.notes.config(state=tk.NORMAL if editing else tk.DISABLED)
            elif field.kind == "choice":
                self.inputs[field.key].config(state="readonly" if editing else tk.DISABLED)
            else:
                self.inputs[field.key].config(state=tk.NORMAL if editing else "readonly")
        can_edit = not editing and self.active is not None and not self.active.error
        self.btn_edit.config(state=tk.NORMAL if can_edit else tk.DISABLED)
        self.btn_fit.config(state=tk.NORMAL if can_edit else tk.DISABLED)
        for button in (self.btn_save, self.btn_cancel):
            button.config(state=tk.NORMAL if editing else tk.DISABLED)
        self.btn_import.config(state=tk.NORMAL if can_edit else tk.DISABLED)
        can_use = not editing and self.active is not None
        for name, (play, delete, export) in self.take_buttons.items():
            has_video = can_use and self._video(name).is_file()
            play.config(state=tk.NORMAL if has_video else tk.DISABLED)
            delete.config(state=tk.NORMAL if can_use else tk.DISABLED)
            export.config(state=tk.NORMAL if has_video else tk.DISABLED)
        self.heading.config(text="New individual" if self.mode == "add"
                            else self.active.label if self.active else "No individual selected")

    def _begin(self, mode):
        self.mode = mode
        self.before = self._form()
        self._sync()

    def confirm_discard(self) -> bool:
        """True if there are no unsaved edits or the user lets them go."""
        if self.mode == "view" or self._form() == self.before:
            return True
        return messagebox.askyesno("Unsaved changes", "Discard the unsaved changes?",
                                   parent=self.frame)

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------
    def add(self):
        if not self.confirm_discard():
            return
        self._fill({})
        self.model_table.show(None)
        self._clear_errors()
        self._list_takes([])
        self._begin("add")

    def edit(self):
        if self.active is None:
            return
        was = self.active.id
        self.reload()       # show edits made to the file meanwhile
        if self.active is None:
            if not self.error.cget("text"):
                self.error.config(text=f"The folder of {was} is gone")
        elif not self.active.error:
            self._begin("edit")

    def cancel(self):
        self._set_active(self.active.id if self.active else None)

    def save(self):
        """Check every field; store them all, or mark the bad ones and stay open."""
        self._clear_errors()
        form = self._form()
        values, errors = subjects.parse_all(form)
        if errors:
            for key in errors:
                box = self.inputs.get(key)
                if isinstance(box, tk.Entry) and not isinstance(box, ttk.Combobox):
                    box.config(bg=ERROR_BG)
            key, problem = next(iter(errors.items()))
            label = next(f.label for f in subjects.FIELDS if f.key == key)
            more = f"   (+{len(errors) - 1} more)" if len(errors) > 1 else ""
            self.error.config(text=f"{label}: {problem}{more}")
            return
        try:
            if self.mode == "add":
                saved = subjects.create(C.RECORDINGS_DIR, values)
            else:
                # Only what was changed here, so hand edits to the file stay.
                changed = {k: v for k, v in values.items() if form[k] != self.before[k]}
                saved = subjects.save(self.active, changed)
        except (OSError, ValueError) as err:
            self.error.config(text=f"Could not save: {err}")
            return
        self.reload()
        self.select(saved.id)

    def fit(self):
        """Pick calibration takes of the active individual and fit their lengths."""
        was = self.active.id
        self.reload()       # the height may have been edited in the file meanwhile
        if self.active is None or self.active.error:
            if not self.error.cget("text"):
                self.error.config(text=f"The folder of {was} is gone")
            return
        person = self.active
        try:
            height = subjects.parse(next(f for f in subjects.FIELDS if f.key == "height_cm"),
                                    person.data.get("height_cm"))
        except ValueError as err:
            self.error.config(text=f"Height: {err}")
            return
        names = filedialog.askopenfilenames(
            parent=self.frame, title="Calibration takes to fit", initialdir=person.folder,
            filetypes=[("Calibration takes", "calib_*.csv")])
        try:
            takes = self._read_takes(person, names)
        except (OSError, ValueError) as err:
            self.error.config(text=str(err))
            return
        if not takes:
            return
        FitWindow(self.frame, person, takes, height, self.worker)
        self.reload()

    def _video(self, name: str) -> Path:
        """Where the video of a take of the active individual is."""
        return self.active.folder / f"{name}{C.VIDEO_EXT}"

    def play(self, name):
        """Play the video of a take."""
        path = self._video(name)
        if path.is_file():
            self.on_play(path)
        else:
            self._show()
            self.error.config(text=f"{path.name} is gone")

    def delete_take(self, name):
        """Delete a take for good, after a confirmation."""
        person = subjects.load(self.active.folder)     # its model may have changed
        files = subjects.take_files(person, name)
        text = ("Delete these files? They cannot be recovered.\n\n"
                + (", ".join(path.name for path in files) or f"{name}: no files"))
        if name in subjects.model_sources(person):
            text += (f"\n\nThe saved model was fitted from {name}"
                     ". It is kept, but cannot be fitted from that again.")
        if not messagebox.askyesno("Delete take", text, default=messagebox.NO,
                                   icon=messagebox.WARNING, parent=self.frame):
            return
        problem = ""
        try:
            subjects.delete_files(files)
        except OSError as err:
            problem = f"Could not delete: {err}"
        self._show()
        if problem:
            self.error.config(text=problem)

    def import_video(self):
        """Make a take of the active individual from a video file."""
        person = self.active
        types = " ".join(f"*{t} *{t.upper()}" for t in C.IMPORT_TYPES)
        chosen = filedialog.askopenfilename(parent=self.frame, title="Import video",
                                            filetypes=[("Video", types)])
        if not chosen:
            return
        path = Path(chosen)
        try:
            if path.suffix.lower() not in C.IMPORT_TYPES:
                raise ValueError(f"{path.name}: not one of {', '.join(C.IMPORT_TYPES)}")
            prompt = ImportPrompt(self.frame, person, path)
        except (OSError, ValueError) as err:
            self.error.config(text=f"Could not import: {err}")
            return
        if prompt.result is None:
            return
        name, hfov = prompt.result
        self._run(f"Import into {person.label}", self.on_import(person, path, name, hfov))

    def export_take(self, name):
        """Write copies of a take's video to the exports folder."""
        person = self.active
        prompt = ExportPrompt(self.frame, name)
        if prompt.result is None:
            return
        fmt, with_skeleton = prompt.result
        try:
            stem, source = f"{person.id}_{name}", self._video(name)
            # (source, target, draw function or None)
            jobs = [(source, C.EXPORTS_DIR / f"{stem}_{fmt}{C.VIDEO_EXT}", None)]
            if with_skeleton:
                jobs.append((source, C.EXPORTS_DIR / f"{stem}_skeleton_{fmt}{C.VIDEO_EXT}",
                             video.skeleton(person.folder / f"{name}.csv")))
            there = [target.name for _, target, _ in jobs if target.exists()]
            if there:
                raise ValueError(f"already in {C.EXPORTS_DIR.name}: {', '.join(there)}")
            C.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as err:
            self.error.config(text=f"Could not export: {err}")
            return
        self._run(f"Export of {person.label}", self._export(jobs, fmt))

    @staticmethod
    def _export(jobs, fmt):
        """Generator of (fraction done, text) that writes the files."""
        for i, (source, target, draw) in enumerate(jobs):
            yield i / len(jobs), target.name
            if draw is None and C.VIDEO_CODECS.get(video.codec(source)) == fmt:
                part = target.with_name(f"{target.name}{C.PART_SUFFIX}")
                try:
                    shutil.copyfile(source, part)     # in that format already
                    part.rename(target)
                finally:
                    part.unlink(missing_ok=True)
            else:
                for done in video.convert(source, target, fmt, draw):
                    yield (i + done) / len(jobs), target.name
        return f"{len(jobs)} file{'s' if len(jobs) > 1 else ''} in {C.EXPORTS_DIR}"

    def _run(self, title, steps):
        """Run an import or export in its window, then show what there is now."""
        window = ProgressWindow(self.frame, title, steps)
        self._show()
        text = window.message or self.worker.note
        if text and not self.error.cget("text"):
            self.takes_label.config(text=f"{self.takes_label.cget('text')}   {text}")

    @staticmethod
    def _read_takes(person, names):
        """The takes chosen in the dialog; either CSV of a take stands for it."""
        raw = []
        for path in map(Path, names):
            stem = path.name.removesuffix(C.RAW_CSV_SUFFIX).removesuffix(".csv")
            if path.parent.resolve() != person.folder.resolve():
                raise ValueError(f"{path.name}: not in the folder of {person.id}")
            if not stem.startswith("calib_"):
                raise ValueError(f"{path.name}: not a calibration take")
            raw.append(path.with_name(stem + C.RAW_CSV_SUFFIX))
        takes = []
        for path in dict.fromkeys(raw):
            take = kinematics.read_take(path)
            info = subjects.info(person.folder, path.name.removesuffix(C.RAW_CSV_SUFFIX))
            take.hfov_deg = info.get("camera_hfov_deg")
            takes.append(take)
        return takes


class ProgressWindow:
    """
    Modal window that runs steps, a generator of (fraction done, text) that may return
    a text (message); blocks until it closes. It closes by itself when all went well;
    closing it earlier cancels. on_open(window) is called before it blocks.
    """

    def __init__(self, parent, title, steps, on_open=None):
        self.steps = steps
        self.message = ""
        pad = C.UI_PADDING

        self.win = tk.Toplevel(parent)
        self.win.title(title)
        self.win.transient(parent.winfo_toplevel())
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.bar = ttk.Progressbar(self.win, maximum=1.0, length=420)
        self.bar.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.status = tk.Label(self.win, anchor="w", justify=tk.LEFT, wraplength=420)
        self.status.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.btn = tk.Button(self.win, text="Cancel", width=10, command=self.close)
        self.btn.pack(side=tk.TOP, anchor="e", padx=pad, pady=pad)

        self.win.wait_visibility()     # a grab needs a visible window
        self.win.grab_set()
        self.job = self.win.after(1, self._step)
        if on_open is not None:
            on_open(self)
        self.win.wait_window()

    def _step(self):
        """One step, then give the window time to react."""
        self.job = None
        try:
            done, text = next(self.steps)
        except StopIteration as end:
            self.message = end.value or ""
            self.close()
            return
        except Exception as err:     # files, codecs and models fail in many ways
            self.status.config(text=f"Failed: {err}", fg="red")
            self.btn.config(text="Close")
            return
        self.bar.config(value=done)
        self.status.config(text=text)
        self.job = self.win.after(1, self._step)

    def close(self):
        if self.job is not None:
            self.win.after_cancel(self.job)
        self.steps.close()
        self.win.destroy()


class ImportPrompt:
    """
    Modal window asking for the kind, time and camera angle of a video to import;
    blocks until it closes. result is (name of the take, angle), None if cancelled. A
    video that lies in the person's folder under a take's name keeps that name.
    ValueError or OSError if the video cannot be used.
    """

    TIME = "%Y-%m-%d %H:%M:%S"

    def __init__(self, parent, person, path):
        self.result = None
        w, h = video.size(path)
        when = subjects.import_time(path)
        inside = path.parent.resolve() == person.folder.resolve()
        self.kept = path.stem if inside and path.suffix == C.VIDEO_EXT \
            and subjects.take_kind(path.stem) else None
        if self.kept and any(p.suffix == ".csv" for p in subjects.take_files(person, self.kept)):
            raise ValueError(f"{path.name} is a take with CSVs already")
        pad = C.UI_PADDING

        self.win = tk.Toplevel(parent)
        self.win.title(f"Import into {person.label}")
        self.win.transient(parent.winfo_toplevel())
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
        tk.Label(self.win, text=f"{path.name}   {w} x {h}", anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)

        state = tk.DISABLED if self.kept else tk.NORMAL
        kinds = tk.Frame(self.win)
        kinds.pack(side=tk.TOP, fill=tk.X, padx=pad)
        tk.Label(kinds, text="Take").pack(side=tk.LEFT)
        self.kind_var = tk.StringVar(self.win, value=subjects.take_kind(self.kept or "")
                                     or next(iter(C.TAKE_KINDS)))
        for key, name in C.TAKE_KINDS.items():
            tk.Radiobutton(kinds, text=name, value=key, variable=self.kind_var,
                           state=state).pack(side=tk.LEFT)

        times = tk.Frame(self.win)
        times.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        tk.Label(times, text="Recorded at").pack(side=tk.LEFT)
        self.time_var = tk.StringVar(self.win, value=f"{when:{self.TIME}}")
        tk.Entry(times, textvariable=self.time_var, width=20, state=state) \
            .pack(side=tk.LEFT, padx=pad)

        angles = tk.Frame(self.win)
        angles.pack(side=tk.TOP, fill=tk.X, padx=pad)
        tk.Label(angles, text="Horizontal field of view (°)").pack(side=tk.LEFT)
        preset = C.FOV_PRESETS[C.FOV_PORTRAIT if h > w else C.FOV_LANDSCAPE]
        self.hfov_var = tk.StringVar(self.win, value=f"{preset:g}")
        tk.Entry(angles, textvariable=self.hfov_var, width=6).pack(side=tk.LEFT, padx=pad)
        for name, angle in C.FOV_PRESETS.items():
            tk.Button(angles, text=f"{name} {angle:g}",
                      command=lambda a=angle: self.hfov_var.set(f"{a:g}")).pack(side=tk.LEFT)

        self.error = tk.Label(self.win, fg="red", anchor="w")
        self.error.pack(side=tk.TOP, fill=tk.X, padx=pad)
        buttons = tk.Frame(self.win)
        buttons.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        tk.Button(buttons, text="Import", width=10, command=self.start).pack(side=tk.RIGHT)
        tk.Button(buttons, text="Cancel", width=10, command=self.cancel) \
            .pack(side=tk.RIGHT, padx=pad)

        self.win.wait_visibility()     # a grab needs a visible window
        self.win.grab_set()
        self.win.wait_window()

    def start(self):
        try:
            hfov = subjects.parse(subjects.HFOV, self.hfov_var.get())
        except ValueError as err:
            self.error.config(text=f"{subjects.HFOV.label}: {err}")
            return
        name = self.kept
        if name is None:
            try:
                when = datetime.strptime(self.time_var.get().strip(), self.TIME)
            except ValueError:
                self.error.config(text="Recorded at: must be like 2026-12-31 23:59:59")
                return
            name = subjects.take_name(self.kind_var.get(), when)
        self.result = name, hfov
        self.win.destroy()

    def cancel(self):
        self.win.destroy()


class ExportPrompt:
    """
    Modal window asking for the format of exported videos; blocks until it closes.
    result is (key of constants.VIDEO_FORMATS, also with skeleton), None if cancelled.
    """

    def __init__(self, parent, name):
        self.result = None
        pad = C.UI_PADDING

        self.win = tk.Toplevel(parent)
        self.win.title("Export")
        self.win.transient(parent.winfo_toplevel())
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
        tk.Label(self.win, text=name, anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.fmt_var = tk.StringVar(self.win, value=next(iter(C.VIDEO_FORMATS)))
        for key, (name, *_) in C.VIDEO_FORMATS.items():
            tk.Radiobutton(self.win, text=name, value=key, variable=self.fmt_var) \
                .pack(side=tk.TOP, anchor="w", padx=pad)
        self.skeleton_var = tk.BooleanVar(self.win, value=False)
        tk.Checkbutton(self.win, text="Skeleton (as a second video)",
                       variable=self.skeleton_var).pack(side=tk.TOP, anchor="w", padx=pad)
        buttons = tk.Frame(self.win)
        buttons.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        tk.Button(buttons, text="Export", width=10, command=self.start).pack(side=tk.RIGHT)
        tk.Button(buttons, text="Cancel", width=10, command=self.cancel) \
            .pack(side=tk.RIGHT, padx=pad)

        self.win.wait_visibility()     # a grab needs a visible window
        self.win.grab_set()
        self.win.wait_window()

    def start(self):
        self.result = self.fmt_var.get(), self.skeleton_var.get()
        self.win.destroy()

    def cancel(self):
        self.win.destroy()


class FitWindow:
    """
    Modal window that runs lib.kinematics.fit in the worker, shows the lengths and stores them
    when Save is pressed; blocks until it closes. Closing it cancels the fit.
    """

    def __init__(self, parent, person, takes, height, worker):
        self.person = person
        self.model = None
        pad = C.UI_PADDING

        self.win = tk.Toplevel(parent)
        self.win.title(f"Fit model: {person.label}")
        self.win.transient(parent.winfo_toplevel())
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        tk.Label(self.win, text="  ".join(take.name for take in takes), anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.bar = ttk.Progressbar(self.win, maximum=1.0, length=420)
        self.bar.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.status = tk.Label(self.win, anchor="w")
        self.status.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.table = ModelTable(self.win)
        self.table.frame.pack(side=tk.TOP, padx=pad)
        buttons = tk.Frame(self.win)
        buttons.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.btn_save = tk.Button(buttons, text="Save", width=10, command=self.save,
                                  state=tk.DISABLED)
        self.btn_save.pack(side=tk.RIGHT)
        tk.Button(buttons, text="Discard", width=10, command=self.close) \
            .pack(side=tk.RIGHT, padx=pad)

        sex = person.data.get("sex")
        self.steps = worker.run("lib.kinematics:fit", takes, height, sex)
        self.win.wait_visibility()     # a grab needs a visible window
        self.win.grab_set()
        self.job = self.win.after(1, self._step)
        self.win.wait_window()

    def _step(self):
        """One step of the fit, then give the window time to react."""
        try:
            done, text = next(self.steps)
        except StopIteration as end:
            self.job = None
            self._show(end.value)
            return
        except Exception as err:     # a fit can fail in many ways, its process too
            self.job = None
            self.status.config(text=f"Could not fit: {err}", fg="red")
            return
        self.bar.config(value=done)
        self.status.config(text=text)
        self.job = self.win.after(1, self._step)

    def _show(self, model):
        self.model = model
        self.bar.config(value=1.0)
        self.status.config(text=f"rms {model['rms_px']:.2f} px   tilt {model['tilt_deg']:.1f}°   "
                                "field of view "
                                + ", ".join(f"{a:g}°" for a in model["take_hfov_deg"])
                                + ("" if model["converged"] else "   NOT CONVERGED"))
        self.table.show(model, subjects.typed_lengths(self.person.data))
        self.btn_save.config(state=tk.NORMAL)

    def save(self):
        try:
            subjects.save_model(self.person, self.model)
        except (OSError, ValueError) as err:
            self.status.config(text=f"Could not save: {err}", fg="red")
            return
        self.close()

    def close(self):
        if self.job is not None:
            self.win.after_cancel(self.job)
        self.steps.close()
        self.win.destroy()


class CapturePrompt:
    """
    Modal window asking whom to record and for what; blocks until it closes.
    result is the chosen or added individual, None if cancelled; kind is a key
    of constants.TAKE_KINDS.
    """

    def __init__(self, parent, people, active_id):
        self.people = people
        self.result = None
        self.kind = next(iter(C.TAKE_KINDS))
        pad = C.UI_PADDING

        self.win = tk.Toplevel(parent)
        self.win.title("Capture: who is recorded?")
        self.win.transient(parent)
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)

        self.listbox = tk.Listbox(self.win, exportselection=False, width=40, height=10)
        self.listbox.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        self.listbox.bind("<Double-Button-1>", self._on_double_click)
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._show_notice())
        for i, person in enumerate(people):
            self.listbox.insert(tk.END, person.label)
            if person.id == active_id:
                self.listbox.selection_set(i)
                self.listbox.see(i)

        new = tk.Frame(self.win)
        new.pack(side=tk.TOP, fill=tk.X, padx=pad)
        tk.Label(new, text="Name").pack(side=tk.LEFT)
        self.name_var = tk.StringVar(self.win)
        entry = tk.Entry(new, textvariable=self.name_var)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=pad)
        entry.bind("<Return>", lambda _e: self.add())
        tk.Button(new, text="Add new and start", command=self.add).pack(side=tk.LEFT)

        kinds = tk.Frame(self.win)
        kinds.pack(side=tk.TOP, fill=tk.X, padx=pad)
        tk.Label(kinds, text="Take").pack(side=tk.LEFT)
        self.kind_var = tk.StringVar(self.win, value=self.kind)
        for key, name in C.TAKE_KINDS.items():
            tk.Radiobutton(kinds, text=name, value=key, variable=self.kind_var,
                           command=self._show_notice).pack(side=tk.LEFT)
        self.notice = tk.Label(self.win, anchor="w")
        self.notice.pack(side=tk.TOP, fill=tk.X, padx=pad)
        self.name_var.trace_add("write", lambda *_: self._show_notice())
        self._show_notice()

        self.error = tk.Label(self.win, fg="red", anchor="w")
        self.error.pack(side=tk.TOP, fill=tk.X, padx=pad)
        buttons = tk.Frame(self.win)
        buttons.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        tk.Button(buttons, text="Start", width=10, command=self.start,
                  state=tk.NORMAL if people else tk.DISABLED).pack(side=tk.RIGHT)
        tk.Button(buttons, text="Cancel", width=10, command=self.cancel) \
            .pack(side=tk.RIGHT, padx=pad)

        self.win.wait_visibility()     # a grab needs a visible window
        self.win.grab_set()
        self.win.wait_window()

    def _show_notice(self):
        """Say so when a pose take would be of someone without a kinematic model."""
        rows = self.listbox.curselection()
        if self.name_var.get().strip():      # someone new
            calibrated = False
        else:
            calibrated = not rows or bool(self.people[rows[0]].data.get("kinematic_model"))
        blank = self.kind_var.get() == "pose" and not calibrated
        self.notice.config(text="Not calibrated: angles stay blank" if blank else "")

    def _on_double_click(self, event):
        # Below the last row Tk picks the nearest one; only a row itself counts.
        box = self.listbox.bbox(self.listbox.nearest(event.y))
        if box and box[1] <= event.y < box[1] + box[3]:
            self.start()

    def start(self):
        if self.name_var.get().strip():
            self.error.config(text="Use Add new and start, or clear the name")
            return
        rows = self.listbox.curselection()
        if not rows:
            self.error.config(text="Select an individual")
            return
        person = self.people[rows[0]]
        if not person.ready:
            self.error.config(text=person.error or f"{person.id} has no name yet; "
                                                   "edit it on the Individuals tab")
            return
        self._close(person)

    def add(self):
        # A new individual starts with only a name.
        name = next(f for f in subjects.FIELDS if f.key == "name")
        try:
            person = subjects.create(C.RECORDINGS_DIR,
                                     {"name": subjects.parse(name, self.name_var.get())})
        except (OSError, ValueError) as err:
            self.error.config(text=f"{name.label}: {err}" if isinstance(err, ValueError)
                              else f"Could not add: {err}")
            return
        self._close(person)

    def cancel(self):
        self._close(None)

    def _close(self, result):
        self.result = result
        self.kind = self.kind_var.get()
        self.win.destroy()
