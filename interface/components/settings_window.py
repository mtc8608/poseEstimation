"""
interface/components/settings_window.py

The Settings window of interface/user_interface.py: one tab per group of settings.FIELDS,
with Save, Cancel and Reset to defaults. All checking and storage is in
settings.py; this file only builds the form.
"""

import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import settings
from interface.components.widgets import Popup, check_form, clear_marks

PAD = 6


class SettingsWindow(Popup):
    """
    on_saved(n) is called after a save, n being the number of changes that wait
    for the next launch. on_closed() is called whenever the window closes.
    """

    def __init__(self, parent, on_saved, on_closed):
        self.on_saved = on_saved
        super().__init__(parent, "Settings", lambda _result: on_closed())

        self.vars = {}      # key -> StringVar or BooleanVar
        self.entries = {}   # key -> Entry (checkboxes have none)
        self.tabs = {}      # tab name -> its frame

        self.notebook = ttk.Notebook(self.win)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=PAD, pady=PAD)
        for field in settings.FIELDS:
            if field.shown:
                self._add_row(field)

        tk.Label(self.win, text="* applies at next launch", anchor="w") \
            .pack(side=tk.TOP, fill=tk.X, padx=PAD)
        self.error = tk.Label(self.win, text="", fg="red", anchor="w")
        self.error.pack(side=tk.TOP, fill=tk.X, padx=PAD)

        buttons = tk.Frame(self.win)
        buttons.pack(side=tk.TOP, fill=tk.X, padx=PAD, pady=PAD)
        tk.Button(buttons, text="Reset to defaults",
                  command=lambda: self._fill(settings.defaults())).pack(side=tk.LEFT)
        tk.Button(buttons, text="Save", width=10, command=self.save).pack(side=tk.RIGHT)
        tk.Button(buttons, text="Cancel", width=10, command=self.close) \
            .pack(side=tk.RIGHT, padx=PAD)

        self._fill(settings.current())

    def _add_row(self, field):
        if field.tab not in self.tabs:
            self.tabs[field.tab] = tk.Frame(self.notebook, padx=PAD, pady=PAD)
            self.notebook.add(self.tabs[field.tab], text=field.tab)
        tab = self.tabs[field.tab]
        row = tab.grid_size()[1]

        tk.Label(tab, text=field.label + (" *" if field.restart else ""), anchor="w") \
            .grid(row=row, column=0, sticky="w", padx=(0, 2 * PAD), pady=2)

        if field.kind == "bool":
            var = tk.BooleanVar(self.win)
            tk.Checkbutton(tab, variable=var).grid(row=row, column=1, sticky="w")
            self.vars[field.key] = var
            return

        var = tk.StringVar(self.win)
        is_path = field.kind in ("file", "folder")
        entry = tk.Entry(tab, textvariable=var, width=44 if is_path else 12)
        entry.grid(row=row, column=1, sticky="w")
        self.vars[field.key], self.entries[field.key] = var, entry

        if is_path:
            tk.Button(tab, text="...", command=lambda: self._browse(field)) \
                .grid(row=row, column=2, padx=PAD)
        elif field.kind == "colour":
            swatch = tk.Button(tab, width=4, command=lambda: self._pick_colour(field))
            swatch.grid(row=row, column=2, padx=PAD)

            def show(*_):
                # Follows the text; half-typed colours leave it unchanged.
                try:
                    colour = settings.parse(field, var.get())
                except ValueError:
                    return
                swatch.config(bg=colour, activebackground=colour)
            var.trace_add("write", show)

    def _fill(self, values):
        """Put values in the form; nothing is stored until Save."""
        for key, var in self.vars.items():
            var.set(values[key])
        self._clear_errors()

    def _clear_errors(self):
        self.error.config(text="")
        clear_marks(self.entries)

    def _browse(self, field):
        start = settings.PROJECT_DIR / Path(self.vars[field.key].get()).expanduser()
        if field.kind == "file":
            path = filedialog.askopenfilename(
                parent=self.win, title=field.label, initialdir=start.parent)
        else:
            path = filedialog.askdirectory(
                parent=self.win, title=field.label, initialdir=start)
        if path:
            self.vars[field.key].set(settings.path_text(path))

    def _pick_colour(self, field):
        try:
            start = settings.parse(field, self.vars[field.key].get())
        except ValueError:
            start = None
        _, colour = colorchooser.askcolor(start, parent=self.win, title=field.label)
        if colour:
            self.vars[field.key].set(colour)

    def save(self):
        """Check every field; store them all, or mark the bad ones and stay open."""
        self._clear_errors()
        values, errors, text = check_form(
            [f for f in settings.FIELDS if f.shown], settings.parse,
            {key: var.get() for key, var in self.vars.items()}, self.entries)
        # Those set on the tabs keep their value.
        values.update({f.key: settings.current()[f.key] for f in settings.FIELDS if not f.shown})
        if errors:
            self.error.config(text=text)
            self.notebook.select(next(self.tabs[f.tab] for f in settings.FIELDS
                                      if f.key in errors))
            return
        try:
            waiting = settings.save(values)
        except OSError as err:
            messagebox.showerror("Settings", f"Could not save: {err}", parent=self.win)
            return
        self.close()
        self.on_saved(waiting)
