"""
interface/tabs/annotate_tab.py

The Annotate tab of interface/user_interface.py: marks where in a video each movement is,
with a label of up to C.ANNOTATE_LEVELS levels (Squat, pistolSquat, complete).

    +-----------+-----------------------------------------------------------+
    |  tree of  |  [|<] [<] [Play] [>] [>|]                         3.2 / 11 s  |  Playback
    |  folders  |  ------------o-------------------------------------------   |  card, the
    |  and      |  ===  =====   ==        (lanes)                            |  whole width
    |  videos   |  [x] Loop   Speed ----o----   1.0x                         |
    |           +-----------------------------------------------------------+
    |           |  [Set start] [Set end]  3.10 - 9.80 s  [Play segment]      |  Mark card
    |           +--------------------+------------------------------------------+
    +-----------+  video             |  Label [Squat v] > [pistolSquat v] > [ v] |
    |           |                    |  [Labels...]                              |
    | facts     |                    |  [Add segment] [Cancel]                   |
    | [Refresh] |                    |  segments, each with Remove               |
    | [Other]   |                    |                                           |
    +-----------+--------------------+-------------------------------------------+

The tree and the Playback card are those of interface/tabs/video_tab.py; a video is opened
without poses, so it opens fast. A segment is a range of frames and a label; segments may
overlap, and are drawn in lanes below the timeline. A click on one, in the list or the
timeline, puts it back in the range and the label boxes to be changed.

Every change is stored at once in <stem>.json beside the video (lib/recordings/annotations.py).
If that fails, the segments are kept here and stored with the next change; another video
or closing the program asks first. A file that cannot be read is left alone: the video
opens, but no segments can be made.

The label boxes are chosen from, not typed in: each offers the labels of the tree below the
levels chosen to its left. The tree is made in the Labels window
(interface/components/labels_window.py) and kept in C.LABELS_FILE; before that file exists,
the tree is that of the labels used beside the videos of the recordings folder, so the Labels
window starts from them. Changing the tree changes no segment; one whose label is no longer
in it says so in the list, and keeps its label until another is chosen.
"""

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import constants as C
from lib.recordings import annotations
from lib.recordings.annotations import Segment
from lib.recordings.replay import FileClock
from interface.tabs.video_tab import VideoTab
from interface.components.labels_window import LabelsWindow
from interface.components.widgets import RowList, raise_open


class AnnotateTab(VideoTab):

    def __init__(self, parent, worker):
        super().__init__(parent, worker, self._range_changed, self.pick, tree=True,
                         playback=True, lanes=C.ANNOTATE_LANES)
        self.segments = {}        # number -> Segment
        self.edited = None        # number of the segment that is in the range and the boxes
        self.seconds = None       # the true time of each frame of the open video
        self.writable = False     # its file could be read, so it may be written
        self.unsaved = False      # the last change could not be stored
        self.labels = {}          # the tree of labels offered, see annotations
        self.labels_window = None    # the LabelsWindow, once opened

        pad = C.UI_PADDING
        # The Playback card takes the whole width, so the timeline does; Mark is below it.
        self.playback.frame.pack_configure(side=tk.TOP, fill=tk.X)
        card = tk.LabelFrame(self.playback.cards, text="Mark")
        card.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        self._marks(card, "Play segment").pack(side=tk.TOP, anchor="w", padx=pad, pady=pad)

        middle = tk.Frame(self.main)
        middle.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=pad)
        right = tk.Frame(middle)
        self._video_label(middle, lambda: right.winfo_reqwidth() + 4 * pad) \
            .pack(side=tk.LEFT, fill=tk.Y)
        right.pack(side=tk.LEFT, fill=tk.Y, padx=(3 * pad, pad))
        boxes = tk.Frame(right)
        boxes.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        tk.Label(boxes, text="Label").pack(side=tk.LEFT)
        self.label_vars, self.label_boxes = [], []
        for level in range(C.ANNOTATE_LEVELS):
            if level:
                tk.Label(boxes, text=">").pack(side=tk.LEFT)
            var = tk.StringVar(boxes)
            box = ttk.Combobox(boxes, textvariable=var, width=C.ANNOTATE_LABEL_CHARS,
                               state="readonly", postcommand=lambda k=level: self._offer(k))
            box.bind("<<ComboboxSelected>>", lambda _e, k=level: self._chosen(k))
            box.pack(side=tk.LEFT, padx=pad)
            self.label_vars.append(var)
            self.label_boxes.append(box)
        tk.Button(right, text="Labels...", width=14, command=self.edit_labels) \
            .pack(side=tk.TOP, anchor="w", pady=(0, pad))
        adds = tk.Frame(right)
        adds.pack(side=tk.TOP, fill=tk.X, pady=(0, pad))
        self.btn_add = tk.Button(adds, width=14, command=self.add_segment)
        self.btn_clear = tk.Button(adds, text="Cancel", width=10, command=self.clear)
        for button in (self.btn_add, self.btn_clear):
            button.pack(side=tk.LEFT, padx=(0, pad))
        table = tk.Frame(right, relief=tk.SUNKEN, borderwidth=1)
        table.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.rows = RowList(table, C.ANNOTATE_LIST_ROWS)
        self.rows.canvas.config(width=C.ANNOTATE_LIST_WIDTH_PX)
        self._status_label()
        self.files.reload()
        self._sync()

    def _sync(self):
        super()._sync()
        on = {True: tk.NORMAL, False: tk.DISABLED}
        span = self.timeline.range
        self.btn_add.config(text="Add segment" if self.edited is None else "Update segment",
                            state=on[span is not None and self.writable])
        self.btn_clear.config(state=on[span is not None])
        for box in self.label_boxes:
            box.config(state="readonly" if self.writable else tk.DISABLED)
        for buttons in self.rows.buttons.values():
            for button in buttons:
                button.config(state=on[self.writable])

    def _seconds(self, span) -> str:
        first, last = (self.seconds[k] for k in span)
        return f"{first:.2f} - {last:.2f} s"

    def _show_segments(self):
        """The segments, in the list and in the lanes of the timeline."""
        numbers = sorted(self.segments, key=lambda n: (self.segments[n].first, n))
        spans = [(self.segments[n].first, self.segments[n].last) for n in numbers]
        firsts = list(dict.fromkeys(self.segments[n].labels[0] for n in numbers))
        rows, blocks = {}, {}
        for number, lane in zip(numbers, annotations.lanes(spans)):
            segment = self.segments[number]
            rows[number] = (f"{number:>3}   {segment.t_first:7.2f} - {segment.t_last:7.2f} s   "
                            + " > ".join(segment.labels)
                            + ("" if annotations.in_tree(self.labels, segment.labels)
                               else "   (not in the labels)"))
            colour = (C.TIMELINE_RANGE_COLOUR if number == self.edited else
                      C.ANNOTATE_COLOURS[firsts.index(segment.labels[0])
                                         % len(C.ANNOTATE_COLOURS)])
            blocks[number] = (segment.first, segment.last, colour, lane)
        self.rows.show(rows, (("Remove", self.remove),), self.pick)
        self.timeline.set_chunks(blocks)
        self._sync()

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------
    def reload_labels(self):
        """The tree of labels offered: that of its file, else the labels used beside the recordings."""
        try:
            tree = annotations.load_tree()
        except (OSError, ValueError) as err:
            tree = None
            self.say(f"Labels: {err}   the labels used are offered")
        self.labels = annotations.known_labels() if tree is None else tree

    def _offer(self, level: int):
        """Fill the list of a label box, as it opens; below the first, it can be left blank."""
        above = [var.get() for var in self.label_vars[:level]]
        offered = annotations.suggestions(self.labels, above) if all(above) else []
        self.label_boxes[level].config(values=([""] if level else []) + offered)

    def _chosen(self, level: int):
        """A label was chosen: the boxes to its right are emptied if it has no such label."""
        for k in range(level + 1, C.ANNOTATE_LEVELS):
            above = [var.get() for var in self.label_vars[:k]]
            value = self.label_vars[k].get()
            if value and not (all(above) and value in annotations.suggestions(self.labels, above)):
                self.label_vars[k].set("")

    def edit_labels(self):
        """Make the tree of labels in the Labels window, or bring the open one to the front."""
        if raise_open(self.labels_window):
            return
        self.pause()
        self.labels_window = LabelsWindow(self.frame, self.labels, self._labels_saved)

    def _labels_saved(self, tree):
        """The Labels window closed; tree is the one it saved, None if it was not."""
        if tree is None or self.closed:
            return
        self.labels = tree
        self._chosen(-1)
        self._show_segments()
        self.say(f"Labels saved in {C.LABELS_FILE.name}")

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def _arguments(self, path):
        annotations.path_of(path)          # ValueError if its file would be another one
        if not self.confirm_discard():
            raise ValueError("the segments that are not stored are kept")
        return ()

    def _opened(self):
        take = self.take
        count = len(take.times)
        clock = FileClock(take.path, take.reader.fps)
        self.seconds = (np.array([clock.t(i) for i in range(count)]) if clock.has_csv
                        else take.times)
        self.files.select(take.path)
        self.edited, self.unsaved = None, False
        text = f"{take.path.name}   {count} frames"
        try:
            frames, segments = annotations.load(take.path)
            self.writable = True
            if segments:
                text += f"   {len(segments)} segment{'s' if len(segments) > 1 else ''}"
            if frames is not None and frames != count:
                text += f"   the segments were marked on a video of {frames} frames"
        except (OSError, ValueError) as err:
            segments, self.writable = [], False
            text += f"   segments cannot be read, none can be made: {err}"
        self.segments = dict(enumerate(segments, start=1))
        self.reload_labels()
        self.timeline.set_range(None)
        self._show_segments()
        self.say(text)

    def confirm_discard(self) -> bool:
        """True if all segments are stored or the user lets them go."""
        return not self.unsaved or messagebox.askyesno(
            "Segments not stored", f"The segments of {self.take.path.name} could not be "
            "stored. Discard the changes?", parent=self.frame)

    # ------------------------------------------------------------------
    # Marking
    # ------------------------------------------------------------------
    def _range_changed(self, _first, _last):
        self._sync()

    def add_segment(self):
        """Put the marked range with the label in the list, or the changed one back."""
        try:
            labels = annotations.check_labels(var.get() for var in self.label_vars)
        except ValueError as err:
            self.say(str(err).capitalize())
            return
        first, last = self.timeline.range
        number = self.edited or max(self.segments, default=0) + 1
        self.segments[number] = Segment(first, last, float(self.seconds[first]),
                                        float(self.seconds[last]), labels)
        self.edited = None
        self.timeline.set_range(None)
        self._show_segments()
        self._store(f"Segment {number}: {self._seconds((first, last))}   "
                    + " > ".join(labels))

    def clear(self):
        """No range is marked, and no segment is being changed; the label stays."""
        self.edited = None
        self.timeline.set_range(None)
        self._show_segments()

    def pick(self, number: int):
        """Put a segment in the range and the label boxes, to be changed."""
        segment = self.segments[number]
        self.edited = number
        self.timeline.set_range((segment.first, segment.last))
        for k, var in enumerate(self.label_vars):
            var.set(segment.labels[k] if k < len(segment.labels) else "")
        self._show_segments()
        self.go(segment.first)

    def remove(self, number: int):
        """Take a segment off the list."""
        del self.segments[number]
        if number == self.edited:
            self.edited = None
            self.timeline.set_range(None)
        self._show_segments()
        self._store(f"Segment {number} removed")

    def _store(self, text: str):
        """Write the segments to their file; say text, or why they could not be stored."""
        try:
            annotations.save(self.take.path, len(self.take.times), list(self.segments.values()))
        except OSError as err:
            self.unsaved = True
            self.say(f"Not stored: {err.strerror or err}   (kept here, stored with the next change)")
            return
        self.unsaved = False
        self.files.update(self.take.path)       # its tick in the tree
        self.say(text)
