"""
interface/cut_tab.py

The Cut tab of interface/user_interface.py: breaks a long video down into takes.

    +-----------------------------------------------------------+
    |  [Load]  [|<] [<] [Play] [>] [>|]             3.2 / 95 s   |  controls
    +--------------------+--------------------------------------+
    |  video             |  individual, kind, field of view and  |
    |                    |  note of a chunk, [Add chunk]         |
    |                    |  chunks, each with Save and Remove    |
    |                    |  [Save all]                           |
    +--------------------+--------------------------------------+
    |  ----[=====]-----------|-------------------------------    |  timeline
    |  [Set start] [Set end]  3.10 - 9.80 s  [Play chunk]        |
    +-----------------------------------------------------------+

Opening and playing are those of interface/video_tab.py, without poses. A chunk is a range
of frames; saving it makes a take of it (lib.importing.import_take), with both CSVs. The
video itself is not changed. Chunks that are not saved are kept until another video is
opened or the program is closed, which asks first.
"""

import textwrap
import tkinter as tk
from dataclasses import dataclass
from datetime import timedelta
from tkinter import messagebox

import constants as C
from lib import subjects
from lib.importing import Clip
from lib.utils import scaled
from interface.video_tab import VideoTab
from interface.widgets import RowList, TakeForm


@dataclass(eq=False)
class Chunk:
    span: tuple[int, int]         # first and last frame
    person: subjects.Subject
    kind: str                     # key of constants.TAKE_KINDS
    hfov: float
    note: str
    name: str = ""                # of the take, once it is saved


class CutTab(VideoTab):
    """
    on_import(person, path, name, hfov_deg, clip): steps that make a take of a clip.
    on_people_changed() is called when an individual was added, and calls reload.
    """

    def __init__(self, parent, on_import, on_people_changed, worker):
        super().__init__(parent, worker, self._range_changed, self.pick)
        self.on_import, self.on_people_changed = on_import, on_people_changed
        self.chunks = {}          # number -> Chunk
        self.edited = None        # number of the chunk that is in the form

        pad = C.UI_PADDING
        middle = tk.Frame(self.frame)
        middle.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self._video_label(middle).pack(side=tk.LEFT, anchor="n")
        right = tk.Frame(middle)
        right.pack(side=tk.LEFT, fill=tk.Y, padx=(3 * pad, pad))
        self.form = TakeForm(right, ("people", "kind", "fov", "note"), on_add=self.add_person)
        self.form.frame.pack(side=tk.TOP, fill=tk.X)
        adds = tk.Frame(right)
        adds.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(0, pad))
        self.btn_add = tk.Button(adds, width=12, command=self.add_chunk)
        self.btn_clear = tk.Button(adds, text="Cancel", width=10, command=self.clear)
        for button in (self.btn_add, self.btn_clear):
            button.pack(side=tk.LEFT, padx=(0, pad))
        self.btn_save_all = tk.Button(right, text="Save all", width=14, command=self.save_all)
        self.btn_save_all.pack(side=tk.BOTTOM, anchor="e", pady=(pad, 0))
        table = tk.Frame(right, relief=tk.SUNKEN, borderwidth=1)
        table.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.rows = RowList(table, 5)
        self.rows.canvas.config(width=C.CUT_LIST_WIDTH_PX)

        self.timeline.canvas.pack(side=tk.TOP, fill=tk.X, padx=pad)
        marks = tk.Frame(self.frame)
        marks.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self.btn_start = tk.Button(marks, text="Set start", width=10, command=self.set_start)
        self.btn_end = tk.Button(marks, text="Set end", width=10, command=self.set_end)
        self.range_label = tk.Label(marks, width=22, font=("monospace", 10))
        self.btn_play_chunk = tk.Button(marks, text="Play chunk", width=10,
                                        command=self.play_chunk)
        for widget in (self.btn_start, self.btn_end, self.range_label, self.btn_play_chunk):
            widget.pack(side=tk.LEFT, padx=(0, pad))
        self._status_label()
        self._sync()

    def _sync(self):
        super()._sync()
        on = {True: tk.NORMAL, False: tk.DISABLED}
        span = self.timeline.range
        for button in (self.btn_start, self.btn_end):
            button.config(state=on[self.take is not None])
        for button in (self.btn_play_chunk, self.btn_add, self.btn_clear):
            button.config(state=on[span is not None])
        self.btn_add.config(text="Add chunk" if self.edited is None else "Update chunk")
        self.range_label.config(text=self._seconds(span) if span else "")
        for number, buttons in self.rows.buttons.items():
            for button in buttons:
                button.config(state=on[not self.chunks[number].name])
        self.btn_save_all.config(state=on[bool(self.unsaved)])

    @property
    def unsaved(self) -> list[int]:
        return [number for number, chunk in self.chunks.items() if not chunk.name]

    def _seconds(self, span) -> str:
        first, last = (self.take.times[k] for k in span)
        return f"{first:.2f} - {last:.2f} s"

    def _show_chunks(self):
        """The chunks, in the list and on the timeline."""
        rows, blocks = {}, {}
        for number, chunk in self.chunks.items():
            note = textwrap.shorten(chunk.note, C.NOTE_SHOWN_CHARS, placeholder="...")
            rows[number] = (f"{number}   {chunk.person.label}   {C.TAKE_KINDS[chunk.kind]}   "
                            f"{self._seconds(chunk.span)}   {chunk.name or note}")
            state = "saved" if chunk.name else "edited" if number == self.edited else "new"
            blocks[number] = (*chunk.span, C.CUT_COLOURS[state])
        self.rows.show(rows, (("Save", lambda n: self.save([n])), ("Remove", self.remove)),
                       self.pick)
        self.timeline.set_chunks(blocks)
        self._sync()

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def _start_dir(self):
        return C.PROJECT_DIR

    def _arguments(self, path):
        if subjects.person_folder(path) is not None:
            # Only the CSV of a take of the webcam has its true times.
            raise ValueError(f"{path.name} is a take already")
        if not self.confirm_discard():
            raise ValueError("the chunks are kept")
        return ()

    def _opened(self):
        self.chunks = {}
        self.form.set_size(self.take.w, self.take.h)
        self.clear()
        self.say(f"{self.take.path.name}   {len(self.take.times)} frames")

    def confirm_discard(self) -> bool:
        """True if all chunks are saved or the user lets them go."""
        count = len(self.unsaved)
        return not count or messagebox.askyesno(
            "Unsaved chunks", f"Discard {count} chunk{'s' if count > 1 else ''} that "
            f"{'are' if count > 1 else 'is'} not saved?", parent=self.frame)

    # ------------------------------------------------------------------
    # Individuals
    # ------------------------------------------------------------------
    def reload(self, people, active_id):
        """Show these individuals; the one chosen last stays chosen, else the active one."""
        chosen = self.form.selected
        self.form.reload(people, chosen.id if chosen else active_id)

    def add_person(self):
        try:
            person = self.form.add()
        except ValueError as err:
            self.say(str(err))
            return
        self.form.name_var.set("")
        self.on_people_changed()
        self.form.reload(self.form.people, person.id)

    # ------------------------------------------------------------------
    # Marking
    # ------------------------------------------------------------------
    def _range_changed(self, _first, _last):
        self._sync()

    def set_start(self):
        """The chunk starts at the frame shown."""
        end = len(self.take.times) - 1
        if self.index >= end:
            self.say("A chunk has at least two frames")
            return
        span = self.timeline.range
        self.timeline.set_range((self.index, span[1] if span and span[1] > self.index else end))
        self._sync()

    def set_end(self):
        """The chunk ends with the frame shown."""
        span = self.timeline.range
        first = span[0] if span else 0
        if self.index <= first:
            self.say("The end must be after the start")
            return
        self.timeline.set_range((first, self.index))
        self._sync()

    def play_chunk(self):
        first, last = self.timeline.range
        self.go(first)
        self._play(last)

    def add_chunk(self):
        """Put the marked range in the list, or the changed one back."""
        try:
            chunk = Chunk(self.timeline.range, self.form.person(), self.form.kind(),
                          self.form.hfov(), self.form.note())
        except ValueError as err:
            self.say(str(err))
            return
        number = self.edited or max(self.chunks, default=0) + 1
        self.chunks[number] = chunk
        self.form.note_var.set("")
        self.clear()
        self.say(f"Chunk {number}: {self._seconds(chunk.span)}")

    def clear(self):
        """No range is marked, and no chunk is being changed."""
        if self.edited is not None:
            self.form.note_var.set("")      # it was that chunk's
        self.edited = None
        self.timeline.set_range(None)
        self._show_chunks()

    def pick(self, number: int):
        """Show a chunk; if it is not saved it can be changed."""
        chunk = self.chunks[number]
        if not chunk.name:
            self.edited = number
            self.timeline.set_range(chunk.span)
            self.form.reload(self.form.people, chunk.person.id)
            self.form.name_var.set("")
            self.form.kind_var.set(chunk.kind)
            self.form.hfov_var.set(f"{chunk.hfov:g}")
            self.form.note_var.set(chunk.note)
            self._show_chunks()
        self.go(chunk.span[0])

    def remove(self, number: int):
        """Take a chunk off the list."""
        del self.chunks[number]
        if number == self.edited:
            self.clear()
        else:
            self._show_chunks()

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def save_all(self):
        self.save(self.unsaved)

    def save(self, numbers: list[int]):
        """Make takes of chunks; those made before a failure or a cancel stay."""
        if self._steps is not None or self.closed:
            return
        self.pause()
        names = {}          # number -> name its take gets
        done = self._run("Saving chunks", self._save_steps(numbers, names))
        if self.closed:
            return
        for number, name in names.items():
            chunk = self.chunks[number]
            # The last file of a take that appears.
            if (chunk.person.folder / f"{name}.csv").is_file():
                chunk.name = name
        saved = [number for number in numbers if self.chunks[number].name]
        if self.edited in saved:
            self.clear()
        else:
            self._show_chunks()
        self.say(f"Saved {len(saved)} of {len(numbers)}   "
                 + (done or self.worker.note or ""))

    def _save_steps(self, numbers, names):
        """Generator of (fraction done, text) that returns a text about the last one."""
        text = ""
        path = self.take.path
        for k, number in enumerate(numbers):
            chunk = self.chunks[number]
            start, end = (float(self.take.times[i]) for i in chunk.span)
            names[number] = subjects.free_take_name(
                chunk.person, chunk.kind, subjects.import_time(path) + timedelta(seconds=start))
            steps = self.on_import(chunk.person, path, names[number], chunk.hfov,
                                   Clip(*chunk.span, start, end, chunk.note))
            try:
                text = yield from scaled(steps, k / len(numbers), (k + 1) / len(numbers))
            except Exception as err:     # say which one
                raise ValueError(f"chunk {number}: {err}") from None
        return text
