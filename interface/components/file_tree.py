"""
interface/components/file_tree.py

The tree of folders and videos on the Replay, Population, Dataset and Train tabs, as they are
on disk in constants.RECORDINGS_DIR. It only reads them.

with_tree places it beside the rest of a tab.

A click shows what a video is (lib.recordings.replay.describe) below the tree, unless facts is
False; a double click or
Enter opens it, and folds or unfolds a folder. With multiple (Dataset tab), several rows,
videos and folders, can be selected; selected() gives them. The disk is read by reload() and by the
Refresh button, not by itself. mark() gives videos the background of the dataset split they
are in (constants.DATASET_SPLIT_TINTS); the marks stay over a reload. A video with
annotations (its <stem>.json, lib/recordings/annotations.py) has C.TREE_ANNOTATED_MARK before
its name; update() reads that again for one video.
"""

import os
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import constants as C
from lib.recordings import annotations
from lib.recordings.replay import describe


def with_tree(parent, on_open, on_other, on_problem, multiple=False, facts=True):
    """
    (FileTree, frame) side by side in parent, with a divider between them: the tree on the
    left, of a fixed width, the frame taking the rest. The arguments are those of FileTree.
    """
    panes = tk.PanedWindow(parent, orient=tk.HORIZONTAL, sashwidth=C.UI_PADDING)
    panes.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    files = FileTree(panes, on_open, on_other, on_problem, multiple, facts)
    main = tk.Frame(panes)
    panes.add(files.frame, width=C.REPLAY_TREE_WIDTH_PX, stretch="never")
    panes.add(main, stretch="always")
    return files, main


class FileTree:
    """
    on_open(path) is called with a video that is to be opened, on_other() by the button for
    videos that are not in the tree, on_problem(text) when a folder cannot be read. Optional:
    on_open None, a double click only folds; on_other None, there is no such button;
    multiple, more than one row can be selected; facts False, nothing is shown below the tree
    (Dataset tab, which has its list of datasets there).
    """

    def __init__(self, parent, on_open, on_other, on_problem, multiple=False, facts=True):
        self.on_open, self.on_problem = on_open, on_problem
        self._marks = {}           # row (a video's path) -> split it is in
        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        buttons = tk.Frame(self.frame)
        buttons.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=pad)
        tk.Button(buttons, text="Refresh", command=self.reload).pack(side=tk.LEFT)
        if on_other is not None:
            tk.Button(buttons, text="Other file...", command=on_other) \
                .pack(side=tk.LEFT, padx=(pad, 0))
        # Of a fixed height, so that the tree does not jump; more lines are scrolled.
        self.facts = tk.Text(self.frame, height=C.REPLAY_FACTS_ROWS, width=1, wrap=tk.WORD,
                             font="TkDefaultFont", relief=tk.FLAT, state=tk.DISABLED)
        if facts:
            self.facts.pack(side=tk.BOTTOM, fill=tk.X, padx=pad, pady=(pad, 0))
        table = tk.Frame(self.frame)
        table.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=(pad, 0), pady=(pad, 0))
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        # A row's id is its path.
        self.tree = ttk.Treeview(table, show="tree",
                                 selectmode="extended" if multiple else "browse")
        self.tree.grid(row=0, column=0, sticky="nsew")
        down = tk.Scrollbar(table, command=self.tree.yview)
        down.grid(row=0, column=1, sticky="ns")
        across = tk.Scrollbar(table, orient=tk.HORIZONTAL, command=self.tree.xview)
        across.grid(row=1, column=0, sticky="we")
        self.tree.config(yscrollcommand=down.set, xscrollcommand=across.set)
        # The column takes the width there is, and scrolls below this one.
        self.tree.column("#0", width=C.REPLAY_TREE_WIDTH_PX,
                         minwidth=C.REPLAY_TREE_MIN_COLUMN_PX, stretch=True)
        self.tree.bind("<Double-Button-1>", self._double_click)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._describe())
        self.tree.bind("<Return>", lambda _e: self._open(self.tree.focus()))
        for split, tint in C.DATASET_SPLIT_TINTS.items():
            self.tree.tag_configure(split, background=tint)

    def reload(self):
        """Read the disk again; unfolded folders and the selection are kept."""
        tree = self.tree
        unfolded = {row for row in self._rows() if tree.item(row, "open")}
        selected, top = tree.selection(), tree.yview()[0]
        tree.delete(*tree.get_children())
        self._add("", Path(C.RECORDINGS_DIR).resolve(), unfolded)
        for row in selected:
            if tree.exists(row):
                tree.selection_set(row)
                tree.focus(row)
        tree.yview_moveto(top)

    def select(self, path: Path):
        """Select a video and scroll to it; nothing is selected if it is not in the tree."""
        tree, row = self.tree, str(Path(path).resolve())
        if not tree.exists(row):
            tree.selection_set(())
            return
        tree.see(row)              # unfolds the folders it is in
        tree.selection_set(row)
        tree.focus(row)

    def mark(self, splits: dict):
        """Give each video of splits ({path: split key}) its split's background; the others none."""
        self._marks = {str(Path(path).resolve()): split for path, split in splits.items()}
        for row in self._rows():
            self.tree.item(row, tags=self._tags(row))

    def _tags(self, row):
        split = self._marks.get(row)
        return (split,) if split in C.DATASET_SPLIT_TINTS else ()

    def selected(self) -> list[Path]:
        """The selected rows, videos and folders, in the order of the tree."""
        return [Path(row) for row in self._rows() if row in self.tree.selection()]

    def _describe(self):
        """Show what the selected video is (the last one clicked); nothing for a folder."""
        selection = self.tree.selection()
        row = self.tree.focus() if self.tree.focus() in selection else next(iter(selection), "")
        text = describe(Path(row)) if row and not os.path.isdir(row) else ""
        self.facts.config(state=tk.NORMAL)
        self.facts.delete("1.0", tk.END)
        self.facts.insert("1.0", text)
        self.facts.config(state=tk.DISABLED)

    def _rows(self, parent=""):
        for row in self.tree.get_children(parent):
            yield row
            yield from self._rows(row)

    def _add(self, parent, folder, unfolded):
        """The folders and videos in a folder, the folders first."""
        try:
            with os.scandir(folder) as entries:
                found = [(entry.name, entry.is_dir(follow_symlinks=False), entry.is_file())
                         for entry in entries if not entry.name.startswith(".")]
        except OSError as err:
            self.on_problem(f"Could not read {folder.name}: {err.strerror or err}")
            return
        for name, is_folder, is_file in sorted(found, key=lambda f: (not f[1], f[0].lower())):
            row = str(folder / name)
            if is_folder:
                self.tree.insert(parent, tk.END, row, text=name, open=row in unfolded)
                self._add(row, folder / name, unfolded)
            elif is_file and name.lower().endswith(C.IMPORT_TYPES):
                self.tree.insert(parent, tk.END, row, text=self._text(row), tags=self._tags(row))

    @staticmethod
    def _text(row) -> str:
        """A video's name, after C.TREE_ANNOTATED_MARK if it has annotations (their file is there)."""
        path = Path(row)
        try:
            annotated = annotations.path_of(path).is_file()
        except ValueError:             # that name is another file's: none can be there
            annotated = False
        return (C.TREE_ANNOTATED_MARK if annotated else "") + path.name

    def update(self, path: Path):
        """Read again whether a video has annotations; nothing if it is not in the tree."""
        row = str(Path(path).resolve())
        if self.tree.exists(row):
            self.tree.item(row, text=self._text(row))

    def _double_click(self, event):
        # Not a double click beside the rows; the arrow of a folder folds it itself.
        self._open(self.tree.identify_row(event.y))

    def _open(self, row):
        if row and not os.path.isdir(row) and self.on_open is not None:
            # Later: the progress window must not open inside the click's event.
            self.tree.after_idle(lambda: self.on_open(Path(row)))
