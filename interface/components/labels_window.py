"""
interface/components/labels_window.py

LabelsWindow: the window in which the tree of labels of the Annotate tab
(interface/tabs/annotate_tab.py) is made, up to C.ANNOTATE_LEVELS levels deep.

    +- Labels ------------------------------------------+
    |  v Squat                     |  Name [__________]  |
    |      v pistolSquat           |  [Add]              |
    |          complete            |  [Add below]        |
    |          incomplete          |  [Rename]           |
    |  > Lunge                     |  [Delete]           |
    |  why something cannot be done                      |
    |                                  [Cancel]  [Save]  |
    +----------------------------------------------------+

Add puts the name beside the selected label (at the first level if none is), Add below
under it, Rename gives it the name. The changes are made on a copy; Save stores them
(lib.recordings.annotations.save_tree), Cancel forgets them. Segments are not changed.
"""

import copy
import tkinter as tk
from tkinter import messagebox, ttk

import constants as C
from lib.recordings import annotations
from interface.components.widgets import Modal

SEP = "\x1f"      # between the levels of a row's id


class LabelsWindow(Modal):
    """result: the tree that was saved, None if it was not."""

    def __init__(self, parent, tree: dict):
        super().__init__(parent, "Labels")
        self.tree = copy.deepcopy(tree)
        self.result = None
        pad = C.UI_PADDING
        body = tk.Frame(self.win)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        self.view = ttk.Treeview(body, show="tree", selectmode="browse",
                                 height=C.LABELS_WINDOW_ROWS)
        self.view.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        down = tk.Scrollbar(body, command=self.view.yview)
        down.pack(side=tk.LEFT, fill=tk.Y)
        self.view.config(yscrollcommand=down.set)
        self.view.bind("<<TreeviewSelect>>", lambda _e: self._selected())
        side = tk.Frame(body)
        side.pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))
        row = tk.Frame(side)
        row.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        tk.Label(row, text="Name").pack(side=tk.LEFT)
        self.name_var = tk.StringVar(self.win)
        name = tk.Entry(row, textvariable=self.name_var, width=C.ANNOTATE_LABEL_CHARS)
        name.pack(side=tk.LEFT, padx=(pad, 0))
        name.bind("<Return>", lambda _e: self.add())
        self.actions = {}
        for text, command in (("Add", self.add), ("Add below", self.add_below),
                              ("Rename", self.rename), ("Delete", self.delete)):
            button = tk.Button(side, text=text, width=12, command=command)
            button.pack(side=tk.TOP, anchor="w")
            self.actions[text] = button
        self.error = self.error_label()
        self.buttons("Save", self.save)
        self._fill()
        self.show()

    # ------------------------------------------------------------------
    def _path(self) -> tuple[str, ...]:
        """The levels of the selected label, () if none is."""
        selected = self.view.selection()
        return tuple(selected[0].split(SEP)) if selected else ()

    def _fill(self, select=()):
        """Show the tree; folded rows stay folded, and a row is selected."""
        view = self.view
        unfolded = {row for row in self._rows() if view.item(row, "open")}
        view.delete(*view.get_children())

        def add(parent, tree, path):
            for name, below in tree.items():
                row = SEP.join((*path, name))
                view.insert(parent, tk.END, row, text=name, open=row in unfolded)
                add(row, below, (*path, name))
        add("", self.tree, ())
        if select:
            row = SEP.join(select)
            view.see(row)
            view.selection_set(row)
            view.focus(row)
        self._selected()

    def _rows(self, parent=""):
        for row in self.view.get_children(parent):
            yield row
            yield from self._rows(row)

    def _selected(self):
        path = self._path()
        self.name_var.set(path[-1] if path else "")
        on = {True: tk.NORMAL, False: tk.DISABLED}
        self.actions["Add below"].config(state=on[0 < len(path) < C.ANNOTATE_LEVELS])
        for text in ("Rename", "Delete"):
            self.actions[text].config(state=on[bool(path)])
        self.error.config(text="")

    def _change(self, change):
        """Run a change of the tree; show the label it returns, or say why it cannot be made."""
        try:
            path = change()
        except ValueError as err:
            self.error.config(text=str(err).capitalize())
            return
        self._fill(path)

    # ------------------------------------------------------------------
    def add(self):
        above = self._path()[:-1]
        self._change(lambda: annotations.add_node(self.tree, above, self.name_var.get()))

    def add_below(self):
        above = self._path()
        self._change(lambda: annotations.add_node(self.tree, above, self.name_var.get()))

    def rename(self):
        path = self._path()
        self._change(lambda: annotations.rename_node(self.tree, path, self.name_var.get()))

    def delete(self):
        path = self._path()
        below = annotations.suggestions(self.tree, path)
        if below and not messagebox.askyesno(
                "Delete label", f"Delete {path[-1]} and the {len(below)} label"
                f"{'s' if len(below) > 1 else ''} below it?", parent=self.win):
            return
        annotations.delete_node(self.tree, path)
        self._fill(path[:-1])

    def save(self):
        try:
            annotations.save_tree(self.tree)
        except OSError as err:
            self.error.config(text=f"Not saved: {err.strerror or err}")
            return
        self.result = self.tree
        self.close()
