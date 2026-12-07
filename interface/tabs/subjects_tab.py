"""
interface/tabs/subjects_tab.py

The Individuals tab of interface/user_interface.py, and the prompt that asks whom a take
is of. All checking and storage is in lib/recordings/subjects.py; this file only builds the
forms.

    SubjectsTab     list of individuals on the left; on the right the form with
                    their data, the table of their lengths and the list of
                    their takes with their notes, each with buttons to play,
                    delete or export it or to write the note;
                    outside videos can be imported as takes. The individual
                    selected in the list is the active one. The form and the
                    tape measurements are read-only until Edit or Add new is
                    pressed.
    ModelTable      the fitted lengths next to the literature, as ratios or in cm,
                    and the tape measurements.
    FitWindow       window: fits the active individual's body lengths from
                    calibration takes, shows them and saves them on request.
    ImportPrompt    window: kind and camera angle of a video to import.
    NotePrompt      window: the note of a take.
    ExportPrompt    window: format of the exported videos.
    CapturePrompt   window: choose an individual, or add one by name, and
                    the kind of take (constants.TAKE_KINDS).

None of these windows blocks the main one (widgets.Popup); they give what was chosen to a
function when they close. One of each kind is open at a time: its button brings it to the
front. An import or export runs in a progress window, one at a time.
"""

import shutil
import textwrap
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import constants as C
from lib.modeling import kinematics
from lib.recordings import subjects, video
from interface.components.widgets import (Popup, ProgressWindow, RowList, TakeForm, check_form,
                                          clear_marks, radio_row, raise_open, video_types)


def _text(value) -> str:
    """A JSON value as shown in the form."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _fit_state(model) -> str:
    """Whether a fitted model is accepted, how close it is, and whether it was cut off."""
    text = "Not accepted" if subjects.fit_problem(model) else "Accepted"
    rms, worst = model.get("rms_percent"), model.get("worst_percent")
    if all(isinstance(v, (int, float)) for v in (rms, worst)):
        text += f": {rms:.1f}% of the torso off, worst frame {worst:.1f}%"
    if model.get("stalled"):
        text += "   (stalled)"
    elif not model.get("converged", True):
        text += "   (stopped at the step limit)"
    return text + ("   lengths are still the literature's" if model.get("literature_only") else "")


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
                row["ratio"] * scale, row["sd_cm"] if self.absolute else row["ratio_sd"]))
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
        by_height = model.get("body_source") == "height"
        source = "the height" if by_height else "MediaPipe's scale"
        state = _fit_state(model)
        self.note.config(text=(
            f"body = torso + thigh + shank, {body:.1f} cm from {source}   "
            f"rms {model.get('rms_px', float('nan')):.2f} px\n{state}\n"
            f"Literature: ANSUR II, {sex}"
            + (f" of {model['height_cm']:g} cm" if by_height else "")
            + ", with the shoulder moved to the joint centre "
            f"(an assumption). Red: |z| > {C.Z_WARN:g}"))


class SubjectsTab:
    """
    on_active_changed() is called whenever the active individual changes,
    on_play(path) to play the video of a take. on_import(person, path, name, hfov_deg)
    makes a take of a video: a generator of (fraction done, text) that returns a text.
    worker: the lib.common.worker.Worker that fits.
    """

    def __init__(self, parent, on_active_changed, on_play, on_import, worker):
        self.on_active_changed = on_active_changed
        self.on_play = on_play
        self.on_import = on_import
        self.worker = worker     # lib.common.worker.Worker
        self.active = None       # Subject selected in the list, or None
        self.mode = "view"       # "view", "edit" (the active one) or "add"
        self.people = []         # Subjects in list order
        self.before = {}         # form contents when editing began
        self.popups = {}         # kind -> its open window: fit, import, export, note, job
        worker.watch(self._sync)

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
        table = tk.Frame(right, relief=tk.SUNKEN, borderwidth=1)
        table.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.takes = RowList(table, 6)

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
        clear_marks(self.inputs)

    def _show(self):
        """Put the active individual in the form and the model table."""
        data = self.active.data if self.active else {}
        self._fill(data)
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

    def _list_takes(self, names):
        self.notes_of = {}      # take -> its note, None if its info file cannot be read
        rows = {}
        for name in names:
            try:
                self.notes_of[name] = str(subjects.info(self.active.folder, name).get("note", ""))
                text = self.notes_of[name]
            except (OSError, ValueError) as err:
                self.notes_of[name], text = None, str(err)
            text = textwrap.shorten(text, C.NOTE_SHOWN_CHARS, placeholder="...")
            rows[name] = f"{name}   {text}".rstrip()
        self.takes.show(rows, (("Play", self.play), ("Delete", self.delete_take),
                               ("Export", self.export_take), ("Note", self.edit_note)))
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
        can_run = can_edit and not self.worker.busy
        self.btn_fit.config(state=tk.NORMAL if can_run else tk.DISABLED)
        for button in (self.btn_save, self.btn_cancel):
            button.config(state=tk.NORMAL if editing else tk.DISABLED)
        self.btn_import.config(state=tk.NORMAL if can_run else tk.DISABLED)
        can_use = not editing and self.active is not None
        for name, (play, delete, export, note) in self.takes.buttons.items():
            has_video = can_use and self._video(name).is_file()
            play.config(state=tk.NORMAL if has_video else tk.DISABLED)
            delete.config(state=tk.NORMAL if can_use else tk.DISABLED)
            export.config(state=tk.NORMAL if has_video else tk.DISABLED)
            # An info file alone would keep a video from being imported in place.
            can_note = (can_use and self.notes_of[name] is not None
                        and (self.active.folder / f"{name}.csv").is_file())
            note.config(state=tk.NORMAL if can_note else tk.DISABLED)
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

    def _raised(self, *kinds) -> bool:
        """Bring the open window of one of these kinds to the front; True if one was open."""
        for kind in kinds:
            popup = self.popups.get(kind)
            if popup is None or (kind == "job" and not popup.running):  # failed ones stay
                continue
            if raise_open(popup):
                self.error.config(text=f"Finish the open window first: {popup.win.title()}")
                return True
        return False

    def _busy(self) -> bool:
        """The worker runs a job; if so the error line says which."""
        if self.worker.busy:
            self.error.config(text=f"Busy with {self.worker.title}: wait for it to end")
            return True
        return False

    def _refresh(self):
        """Show the takes and lengths as they are now, unless editing (that keeps the form)."""
        if self.mode == "view":
            self.reload()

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
        values, errors, text = check_form(subjects.FIELDS, subjects.parse, form, self.inputs)
        if errors:
            self.error.config(text=text)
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
        if self._raised("fit") or self._busy():
            return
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
        try:
            self.popups["fit"] = FitWindow(self.frame, person, takes, height, self.worker,
                                           lambda _model: self._refresh())
        except Exception as err:     # busy, or its process cannot start
            self.error.config(text=f"Could not fit: {err}")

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
        if self._raised("import", "job") or self._busy():
            return
        person = self.active
        chosen = filedialog.askopenfilename(parent=self.frame, title="Import video",
                                            filetypes=video_types())
        if not chosen:
            return
        path = Path(chosen)
        try:
            if path.suffix.lower() not in C.IMPORT_TYPES:
                raise ValueError(f"{path.name}: not one of {', '.join(C.IMPORT_TYPES)}")
            self.popups["import"] = ImportPrompt(
                self.frame, person, path,
                lambda result: self._import_chosen(person, path, result))
        except (OSError, ValueError) as err:
            self.error.config(text=f"Could not import: {err}")

    def _import_chosen(self, person, path, result):
        """The import prompt closed; result is (name, angle), None if cancelled."""
        if result is None or self._raised("job") or self._busy():
            return
        name, hfov = result
        try:
            steps = self.on_import(person, path, name, hfov)
        except Exception as err:     # busy, or its process cannot start
            self.error.config(text=f"Could not import: {err}")
            return
        self._run(f"Import into {person.label}", steps)

    def export_take(self, name):
        """Write copies of a take's video to the exports folder."""
        if self._raised("export", "job"):
            return
        person = self.active
        self.popups["export"] = ExportPrompt(
            self.frame, name, lambda result: self._export_chosen(person, name, result))

    def _export_chosen(self, person, name, result):
        """The export prompt closed; result is (format, with skeleton), None if cancelled."""
        if result is None or self._raised("job"):
            return
        fmt, with_skeleton = result
        try:
            stem, source = f"{person.id}_{name}", person.folder / f"{name}{C.VIDEO_EXT}"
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

    def edit_note(self, name):
        """Write the note of a take, whose files are renamed if it changed."""
        if self._raised("note"):
            return
        person, note = self.active, self.notes_of[name]
        self.popups["note"] = NotePrompt(
            self.frame, name, note, lambda result: self._note_written(person, name, note, result))

    def _note_written(self, person, name, note, result):
        """The note prompt closed; result is the new note, None if cancelled."""
        if result is None or result == note:
            return
        problem = ""
        try:
            # Renamed first: after a failure it can simply be saved again.
            name = subjects.rename_take(person, name, result)
            subjects.save_note(person, name, result)
        except (OSError, ValueError) as err:
            problem = f"Could not save: {err}"
        self._refresh()
        if problem:
            self.error.config(text=problem)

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
        """Run an import or export in its window; when it ends, show what there is now."""
        def ended(result):
            self._refresh()
            text = result or self.worker.note
            if text and not self.error.cget("text"):
                self.takes_label.config(text=f"{self.takes_label.cget('text')}   {text}")
        self.popups["job"] = ProgressWindow(self.frame, title, steps, on_end=ended)

    def close(self):
        """The program is being closed: a job that runs is cancelled."""
        for kind in ("job", "fit"):
            popup = self.popups.get(kind)
            if popup is not None and popup.running:
                popup.on_end = popup.on_closed = None     # nothing to show any more
                popup.close()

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


class ImportPrompt(Popup):
    """
    Window asking for the kind and camera angle of a video to import; on_closed(result):
    (name of the take, angle), None if cancelled. A video that lies in the person's folder
    under a take's name keeps that name. ValueError or OSError if the video cannot be used.
    """

    def __init__(self, parent, person, path, on_closed):
        self.folder = person.folder
        w, h = video.size(path)
        inside = path.parent.resolve() == person.folder.resolve()
        self.kept = path.stem if inside and path.suffix == C.VIDEO_EXT \
            and subjects.take_kind(path.stem) else None
        if self.kept and any(p.suffix == ".csv" for p in subjects.take_files(person, self.kept)):
            raise ValueError(f"{path.name} is a take with CSVs already")
        pad = C.UI_PADDING

        super().__init__(parent, f"Import into {person.label}", on_closed)
        tk.Label(self.win, text=f"{path.name}   {w} x {h}", anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.form = TakeForm(self.win, ("kind", "fov"), locked=bool(self.kept))
        if self.kept:
            self.form.kind_var.set(subjects.take_kind(self.kept))
        self.form.set_size(w, h)
        self.form.frame.pack(side=tk.TOP, fill=tk.X)
        self.error = self.error_label()
        self.buttons("Import", self.start)

    def start(self):
        try:
            hfov = self.form.hfov()
            name = self.kept or subjects.take_name(self.folder, self.form.kind())
        except ValueError as err:
            self.error.config(text=str(err))
            return
        self.result = name, hfov
        self.close()


class NotePrompt(Popup):
    """Window with the note of a take; on_closed(note): the new one, None if cancelled."""

    def __init__(self, parent, name, note, on_closed):
        super().__init__(parent, f"Note of {name}", on_closed)
        self.form = TakeForm(self.win, ("note",))
        self.form.note_var.set(note)
        self.form.frame.pack(side=tk.TOP, fill=tk.X)
        self.buttons("Save", self.start)

    def start(self):
        self.result = self.form.note()
        self.close()


class ExportPrompt(Popup):
    """
    Window asking for the format of exported videos; on_closed(result): (key of
    constants.VIDEO_FORMATS, also with skeleton), None if cancelled.
    """

    def __init__(self, parent, name, on_closed):
        super().__init__(parent, "Export", on_closed)
        pad = C.UI_PADDING
        tk.Label(self.win, text=name, anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.fmt_var = tk.StringVar(self.win, value=next(iter(C.VIDEO_FORMATS)))
        radio_row(self.win, {key: text for key, (text, *_) in C.VIDEO_FORMATS.items()},
                  self.fmt_var, side=tk.TOP, anchor="w", padx=pad)
        self.skeleton_var = tk.BooleanVar(self.win, value=False)
        tk.Checkbutton(self.win, text="Skeleton (as a second video)",
                       variable=self.skeleton_var).pack(side=tk.TOP, anchor="w", padx=pad)
        self.buttons("Export", self.start)

    def start(self):
        self.result = self.fmt_var.get(), self.skeleton_var.get()
        self.close()


class FitWindow(ProgressWindow):
    """
    Window that runs lib.modeling.kinematics.fit in the worker, shows its log and the lengths,
    and stores these when Save is pressed; on_closed(model) when it closes. Closing it during
    the fit cancels it. WorkerError if the worker runs another job.
    """

    def __init__(self, parent, person, takes, height, worker, on_closed):
        self.person, self.takes = person, takes
        title = f"Fit model: {person.label}"
        super().__init__(parent, title, worker.run(
            "lib.modeling.kinematics:fit", takes, height, person.data.get("sex"), title=title),
            on_closed=on_closed)

    def _above(self):
        tk.Label(self.win, text="  ".join(take.name for take in self.takes), anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING, pady=C.UI_PADDING)

    def _below(self):
        row = tk.Frame(self.win)
        row.pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING)
        self.log = tk.Text(row, height=C.FIT_LOG_ROWS, width=1, state=tk.DISABLED, wrap=tk.NONE,
                           font=("monospace", 9))
        bar = tk.Scrollbar(row, command=self.log.yview)
        self.log.config(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.table = ModelTable(self.win)
        self.table.frame.pack(side=tk.TOP, padx=C.UI_PADDING)
        self.btn_save = self.buttons("Save", self.save, "Discard", tk.DISABLED)

    def _log(self, lines):
        at_end = self.log.yview()[1] >= 1.0      # else the user is reading further up
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, "".join(f"{line}\n" for line in lines))
        self.log.config(state=tk.DISABLED)
        if at_end:
            self.log.see(tk.END)

    def _done(self):
        model = self.result
        self.bar.config(value=1.0)
        self.status.config(text=f"rms {model['rms_px']:.2f} px   tilt {model['tilt_deg']:.1f}°   "
                                "field of view "
                                + ", ".join(f"{a:g}°" for a in model["take_hfov_deg"])
                                + f"\n{_fit_state(model)}")
        self.table.show(model, subjects.typed_lengths(self.person.data))
        self.btn_save.config(state=tk.NORMAL)

    def _failed(self, err):
        self.status.config(text=f"Could not fit: {err}", fg="red")

    def save(self):
        try:
            subjects.save_model(self.person, self.result)
        except (OSError, ValueError) as err:
            self.status.config(text=f"Could not save: {err}", fg="red")
            return
        self.close()


class CapturePrompt(Popup):
    """
    Window asking whom to record and for what; on_closed(person): the chosen or added
    individual, None if cancelled; kind is then a key of constants.TAKE_KINDS.
    """

    def __init__(self, parent, people, active_id, on_closed):
        super().__init__(parent, "Capture: who is recorded?", on_closed)
        self.form = TakeForm(self.win, ("people", "kind"), "Add new and start",
                             lambda: self._choose(self.form.add), self._show_notice)
        self.form.reload(people, active_id)
        self.form.frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.notice = tk.Label(self.win, anchor="w")
        self.notice.pack(side=tk.TOP, fill=tk.X, padx=C.UI_PADDING)
        self._show_notice()
        self.error = self.error_label()
        self.buttons("Start", self.start, state=tk.NORMAL if people else tk.DISABLED)

    def _show_notice(self):
        """Say so when a pose take would be of someone without a kinematic model."""
        person = self.form.selected
        if self.form.name_var.get().strip():      # someone new
            calibrated = False
        else:
            calibrated = person is None or bool(person.data.get("kinematic_model"))
        blank = self.form.kind() == "pose" and not calibrated
        self.notice.config(text="Not calibrated: angles stay blank" if blank else "")

    def start(self):
        self._choose(self.form.person)

    def _choose(self, get):
        try:
            self.result = get()
        except ValueError as err:
            self.error.config(text=str(err))
            return
        self.close()

    @property
    def kind(self) -> str:
        return self.form.kind()
