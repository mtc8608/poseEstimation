"""
interface/subjects_tab.py

The Individuals tab of interface/user_interface.py, and the prompt that asks whom a take
is of. All checking and storage is in lib/subjects.py; this file only builds the
forms.

    SubjectsTab     list of individuals on the left; on the right the form with
                    their data and the list of their takes. The individual
                    selected in the list is the active one. The form is
                    read-only until Edit or Add new is pressed.
    CapturePrompt   modal window: choose an individual, or add one by name.
"""

import tkinter as tk
from tkinter import messagebox, ttk

import constants as C
from lib import subjects
from interface.settings_window import ERROR_BG


def _text(value) -> str:
    """A JSON value as shown in the form."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class SubjectsTab:
    """on_active_changed() is called whenever the active individual changes."""

    def __init__(self, parent, on_active_changed):
        self.on_active_changed = on_active_changed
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

        form = tk.Frame(right)
        form.pack(side=tk.TOP, anchor="w", pady=pad)
        self.vars, self.inputs = {}, {}     # key -> StringVar, key -> widget
        fields = [f for f in subjects.FIELDS if f.kind != "notes"]
        half = (len(fields) + 1) // 2       # two columns of label + box
        for i, field in enumerate(fields):
            row, col = i % half, 2 * (i // half)
            tk.Label(form, text=field.label, anchor="w") \
                .grid(row=row, column=col, sticky="w", padx=(0, 2 * pad), pady=2)
            var = tk.StringVar(form)
            if field.kind == "choice":
                box = ttk.Combobox(form, textvariable=var, values=("", *field.choices), width=18)
            else:
                box = tk.Entry(form, textvariable=var, width=20)
                self.entry_bg = box.cget("bg")
            box.grid(row=row, column=col + 1, sticky="w", padx=(0, 4 * pad))
            self.vars[field.key], self.inputs[field.key] = var, box
        tk.Label(form, text="Notes", anchor="w").grid(row=half, column=0, sticky="nw", pady=2)
        self.notes = tk.Text(form, height=5, width=60)
        self.notes.grid(row=half, column=1, columnspan=3, sticky="we", pady=2)

        self.error = tk.Label(right, fg="red", anchor="w")
        self.error.pack(side=tk.TOP, fill=tk.X)
        buttons = tk.Frame(right)
        buttons.pack(side=tk.TOP, anchor="w", pady=pad)
        self.btn_edit = tk.Button(buttons, text="Edit", width=10, command=self.edit)
        self.btn_save = tk.Button(buttons, text="Save", width=10, command=self.save)
        self.btn_cancel = tk.Button(buttons, text="Cancel", width=10, command=self.cancel)
        for button in (self.btn_edit, self.btn_save, self.btn_cancel):
            button.pack(side=tk.LEFT, padx=(0, pad))

        self.takes_label = tk.Label(right, anchor="w")
        self.takes_label.pack(side=tk.TOP, fill=tk.X)
        self.takes = tk.Listbox(right, exportselection=False, height=6)
        self.takes.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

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
        """Put the active individual in the form."""
        self._fill(self.active.data if self.active else {})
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
        self.takes.delete(0, tk.END)
        for name in names:
            self.takes.insert(tk.END, name)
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
        for button in (self.btn_save, self.btn_cancel):
            button.config(state=tk.NORMAL if editing else tk.DISABLED)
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


class CapturePrompt:
    """
    Modal window asking whom to record; blocks until it closes. result is the
    chosen or added individual, None if cancelled.
    """

    def __init__(self, parent, people, active_id):
        self.people = people
        self.result = None
        pad = C.UI_PADDING

        self.win = tk.Toplevel(parent)
        self.win.title("Capture: who is recorded?")
        self.win.transient(parent)
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)

        self.listbox = tk.Listbox(self.win, exportselection=False, width=40, height=10)
        self.listbox.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        self.listbox.bind("<Double-Button-1>", self._on_double_click)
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
        self.win.destroy()
