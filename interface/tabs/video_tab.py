"""
interface/tabs/video_tab.py

What the tabs that play a video share:

    Timeline  a bar that says which frame is shown; it can also show a chosen range and chunks,
              these in one or more lanes
    VideoTab  opens a video (lib.recordings.replay.open_take, in another process), plays it and shows any frame;
              with marks, a row of buttons that set the range (Cut and Annotate tabs)

Playing follows the video's own time and skips frames when the display cannot keep up.
The video is not mirrored. It takes the height of its row and the width that height needs, as far
as the other widgets of the row leave room, and is scaled to fit, up or down.
"""

import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog

import numpy as np

import constants as C
from interface.components.file_tree import with_tree
from interface.components.playback_card import PlaybackCard
from interface.components.widgets import (ProgressWindow, fit_image, raise_open, show_image,
                                          video_types)


class Timeline:
    """
    on_seek(frame) is called by a click or drag, on_step(frames) by the wheel. With
    on_range(first, last) there are handles at the ends of the range; with on_pick(key)
    a strip of lanes below shows the chunks, and a click on one picks it. groups: the lanes
    in groups, top down, (tag, lanes) each, thinner, a gap between groups and each tag left
    of its group; lanes is then ignored. With legend, the texts and colours of set_legend
    are rows of coloured squares under the lanes.
    """

    def __init__(self, parent, on_seek, on_step, on_range=None, on_pick=None, lanes=1,
                 groups=None, legend=False):
        self.on_seek, self.on_range, self.on_pick = on_seek, on_range, on_pick
        self.length = 0           # frames; 0: nothing is open
        self.index = 0            # frame shown
        self.range = None         # (first, last), or None
        self.chunks = {}          # key -> (first, last, colour[, lane]); lane 0 without
        self.legend = {}          # text -> colour, with legend
        self._legend_on = legend
        self._drag = None         # what the mouse holds: "seek", 0 or 1 (an end of the range)
        self._cursor = None       # its canvas item
        self.groups = list(groups) if groups else [("", lanes)]
        self.lane_px = C.TIMELINE_GROUP_LANE_PX if groups else C.TIMELINE_CHUNKS_PX
        self.left = C.TIMELINE_TAG_PX if groups else C.TIMELINE_HANDLE_PX
        self._tops = []           # y of the top of each lane
        y = C.TIMELINE_HEIGHT_PX
        for g, (_tag, count) in enumerate(self.groups):
            y += C.TIMELINE_GROUP_GAP_PX if g else 0
            for _ in range(count):
                self._tops.append(y)
                y += self.lane_px
        self._bottom = y if on_pick else C.TIMELINE_HEIGHT_PX     # of the lanes
        self._font = tkfont.nametofont("TkSmallCaptionFont")
        self.canvas = tk.Canvas(parent, height=self._bottom, highlightthickness=0)
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", self._pressed)
        self.canvas.bind("<B1-Motion>", self._dragged)
        for event, step in (("<Button-4>", -1), ("<Button-5>", 1)):
            self.canvas.bind(event, lambda _e, n=step: on_step(n * C.TIMELINE_WHEEL_FRAMES))
        self.canvas.bind("<MouseWheel>", lambda e: on_step(
            C.TIMELINE_WHEEL_FRAMES * (-1 if e.delta > 0 else 1)))

    def set_length(self, frames: int):
        """Another video, without range and chunks."""
        self.length, self.index, self.range, self.chunks = frames, 0, None, {}
        self.redraw()

    def set_cursor(self, index: int):
        self.index = index
        if self._cursor is not None:
            x = self._x(index)
            self.canvas.coords(self._cursor, x, 0, x, C.TIMELINE_HEIGHT_PX)

    def set_range(self, span):
        self.range = span
        self.redraw()

    def set_chunks(self, chunks: dict):
        self.chunks = chunks
        self.redraw()

    def set_legend(self, entries: dict):
        """text -> colour, shown under the lanes in this order (with legend)."""
        self.legend = entries
        self.redraw()

    def _wide(self) -> int:
        return max(1, self.canvas.winfo_width() - self.left - C.TIMELINE_HANDLE_PX)

    def _x(self, frame) -> float:
        """Where a frame is, in pixels."""
        return self.left + self._wide() * frame / max(1, self.length - 1)

    def _frame(self, x) -> int:
        at = round((x - self.left) / self._wide() * (self.length - 1))
        return min(max(at, 0), self.length - 1)

    def _lane_at(self, y):
        """The lane at a height, None in a gap or below the lanes."""
        return next((k for k, top in enumerate(self._tops) if top <= y < top + self.lane_px),
                    None)

    def _draw_tags(self):
        """Each group's tag, left of its lanes."""
        k = 0
        for tag, count in self.groups:
            if tag and count:
                middle = (self._tops[k] + self._tops[k + count - 1] + self.lane_px) / 2
                self.canvas.create_text(self.left / 2, middle, text=tag, font=self._font)
            k += count

    def _draw_legend(self):
        """The legend's rows under the lanes; the canvas is as high as they need."""
        canvas, row, side = self.canvas, C.TIMELINE_LEGEND_ROW_PX, C.TIMELINE_LEGEND_SWATCH_PX
        right = canvas.winfo_width() - C.TIMELINE_HANDLE_PX
        x, y = self.left, self._bottom
        for text, colour in self.legend.items():
            wide = side + 4 + self._font.measure(text) + 12
            if x + wide > right and x > self.left:
                x, y = self.left, y + row
            top = y + (row - side) / 2
            canvas.create_rectangle(x, top, x + side, top + side, fill=colour)
            canvas.create_text(x + side + 4, y + row / 2, text=text, anchor="w",
                               font=self._font)
            x += wide
        height = y + row if self.legend else self._bottom
        if int(canvas.cget("height")) != height:
            canvas.config(height=height)

    def redraw(self):
        canvas, h = self.canvas, C.TIMELINE_HEIGHT_PX
        canvas.delete("all")
        self._cursor = None
        middle = h / 2
        canvas.create_line(self._x(0), middle, canvas.winfo_width() - C.TIMELINE_HANDLE_PX,
                           middle, width=C.TIMELINE_BAR_PX, fill=C.TIMELINE_BAR_COLOUR)
        if not self.length:
            return
        if self.on_pick:
            self._draw_tags()
        for first, last, colour, *lane in self.chunks.values():
            top = self._tops[lane[0] if lane else 0]
            canvas.create_rectangle(self._x(first), top + 1, self._x(last),
                                    top + self.lane_px - 1, fill=colour)
        if self._legend_on:
            self._draw_legend()
        if self.range is not None:
            first, last = map(self._x, self.range)
            canvas.create_rectangle(first, middle - C.TIMELINE_BAR_PX, last,
                                    middle + C.TIMELINE_BAR_PX, width=0,
                                    fill=C.TIMELINE_RANGE_COLOUR)
            for x, side in ((first, -1), (last, 1)):      # outside the range
                canvas.create_rectangle(x, 1, x + side * C.TIMELINE_HANDLE_PX, h - 1,
                                        fill=C.TIMELINE_RANGE_COLOUR)
        self._cursor = canvas.create_line(0, 0, 0, h, width=2, fill=C.PLOT_CURSOR_COLOUR)
        self.set_cursor(self.index)

    def _pressed(self, event):
        self._drag = None
        if not self.length:
            return
        if event.y > C.TIMELINE_HEIGHT_PX:
            at = self._lane_at(event.y)
            hits = [key for key, (first, last, _, *lane) in self.chunks.items()
                    if (lane[0] if lane else 0) == at
                    and self._x(first) <= event.x <= self._x(last)]
            if hits:
                self.on_pick(hits[-1])      # the one on top
            return
        self._drag = "seek"
        if self.range is not None and self.on_range is not None:
            for end, side in ((0, -1), (1, 1)):
                away = side * (event.x - self._x(self.range[end]))
                if 0 <= away <= C.TIMELINE_HANDLE_PX:
                    self._drag = end
        self._dragged(event)

    def _dragged(self, event):
        if self._drag is None or not self.length:
            return
        at = self._frame(event.x)
        if self._drag != "seek":
            ends = list(self.range)
            ends[self._drag] = at
            if ends[0] >= ends[1]:
                return
            self.set_range(tuple(ends))
            self.on_range(*ends)
        self.on_seek(at)


class VideoTab:
    """
    The base of the tabs. They place video and timeline, and fill in what follows
    "Hooks". worker: the lib.common.worker.Worker that opens videos. With tree, the
    videos are picked in a tree of the recordings folder (interface/components/file_tree.py) on the
    left, instead of with a Load button; with playback, the controls are in a Playback card
    (interface/components/playback_card.py), with Loop and the speed. lanes, groups and legend:
    of the timeline's chunks (Timeline).
    """

    def __init__(self, parent, worker, on_range=None, on_pick=None, tree=False,
                 playback=False, lanes=1, groups=None, legend=False):
        self.worker = worker
        self.take = None          # ReplayTake, or None before the first
        self.index = 0            # frame shown
        self.playing = False
        self.speed = 1.0          # seconds of the video per second
        self.closed = False
        self._job = None          # scheduled _tick
        self._t0 = None           # perf_counter time that the take's t = 0 counts from while playing
        self._last = None         # frame at which to stop playing, None: the end
        self._steps = None        # steps of a job of this tab that is running
        self.progress = None      # its ProgressWindow
        self._photo = None        # keeps the image shown alive
        self.video_box = None     # the frame the video is in, from _video_label
        self._reserve = None      # px of its row that the other widgets need
        self._row = None          # that row
        self._resize_job = None   # scheduled redraw after a change of size
        self.files = None         # the FileTree, with tree
        self.playback = None      # the PlaybackCard, with playback
        self.btn_start = None     # the buttons of _marks, if there are
        self.btn_load = None      # Load, without tree

        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        self.main = self._main_frame(tree)
        controls_parent = self.main
        if playback:
            self.playback = PlaybackCard(self.main, self.set_speed)
            controls_parent = self.playback.frame
        self.controls = tk.Frame(controls_parent)
        self.controls.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        if not tree:
            self._load_button()
        self.transport = []       # the buttons that need a take
        for text, command in (("|<", lambda: self.go(0)), ("<", lambda: self.step(-1)),
                              (C.PLAY_ICON, self.toggle_play), (">", lambda: self.step(1)),
                              (">|", lambda: self.go(len(self.take.times) - 1))):
            button = tk.Button(self.controls, text=text, width=3, command=command)
            button.pack(side=tk.LEFT)
            self.transport.append(button)
            if text == C.PLAY_ICON:
                self.btn_play = button
        self.time_label = tk.Label(self.controls, width=18, font=("monospace", 10))
        self.time_label.pack(side=tk.RIGHT, padx=pad)
        self.timeline = Timeline(self.main, self._sought, self.step, on_range, on_pick, lanes,
                                 groups, legend)
        if playback:
            self.playback.finish(self.timeline)
        worker.watch(self._worker_changed)

    def _worker_changed(self):
        """A job of the worker, this tab's or another's, started or ended."""
        if not self.closed:
            self._sync()

    @property
    def free(self) -> bool:
        """No job of this tab runs, and the worker can take one."""
        return self._steps is None and not self.worker.busy and not self.closed

    def _main_frame(self, tree: bool):
        """The frame that everything but the tree is in; the tree is left of a divider."""
        if not tree:
            return self.frame
        self.files, main = with_tree(self.frame, self.open, self.load_file, self.say)
        return main

    def _load_button(self):
        self.btn_load = tk.Button(self.controls, text="Load", width=14, command=self.load_file)
        self.btn_load.pack(side=tk.LEFT, padx=C.UI_PADDING)

    def _video_label(self, parent, reserve=lambda: 0):
        """
        The frame the video is shown in, to be packed in parent with fill=tk.Y. It is as high
        as parent and as wide as the video needs at that height, leaving reserve() px of
        parent's width to the rest.
        """
        w, h = C.REPLAY_VIDEO_SIZE
        self.video_box = tk.Frame(parent, bg="black", width=w, height=h)
        self.video_box.pack_propagate(False)     # its size never follows the image's
        self.video = tk.Label(self.video_box, text="No video", bg="black", fg="white",
                              borderwidth=0, highlightthickness=0, padx=0, pady=0)
        self.video.pack(fill=tk.BOTH, expand=True)
        self._row, self._reserve = parent, reserve
        parent.bind("<Configure>", lambda _e: self._fit_video(), add="+")
        self.video_box.bind("<Configure>", lambda _e: self._resized())
        return self.video_box

    def _fit_video(self):
        """Give the video the width its row's height needs, as far as there is room."""
        if self.video_box is None:
            return
        width, height = self._row.winfo_width(), self._row.winfo_height()
        if width <= 1 or height <= 1:          # not placed yet
            return
        w, h = ((self.take.w, self.take.h) if self.take is not None
                else C.REPLAY_VIDEO_SIZE)
        fits = min(round(height * w / h), width - self._reserve())
        fits = max(C.VIDEO_MIN_WIDTH_PX, fits)
        if int(self.video_box.cget("width")) != fits:
            self.video_box.config(width=fits)

    def _resized(self):
        """The video's room changed: show the frame again once it stops changing."""
        if self._resize_job is not None:
            self.frame.after_cancel(self._resize_job)
        self._resize_job = self.frame.after(C.RESIZE_DELAY_MS, self._redraw_resized)

    def _redraw_resized(self):
        self._resize_job = None
        if not self.playing and not self.closed:
            self.refresh()

    def _status_label(self):
        pad = C.UI_PADDING
        self.status = tk.Label(self.main, anchor="w", font=("monospace", 10))
        self.status.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=(0, pad))

    def _marks(self, parent, play_text: str):
        """A row: Set start, Set end, the range in seconds, and play_text, which plays it."""
        row = tk.Frame(parent)
        self.btn_start = tk.Button(row, text="Set start", width=10, command=self.set_start)
        self.btn_end = tk.Button(row, text="Set end", width=10, command=self.set_end)
        self.range_label = tk.Label(row, width=22, font=("monospace", 10))
        self.btn_play_range = tk.Button(row, text=play_text, width=12, command=self.play_range)
        for widget in (self.btn_start, self.btn_end, self.range_label, self.btn_play_range):
            widget.pack(side=tk.LEFT, padx=(0, C.UI_PADDING))
        return row

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        for button in self.transport:
            button.config(state=tk.NORMAL if self.take else tk.DISABLED)
        if self.btn_load is not None:
            self.btn_load.config(state=tk.NORMAL if self.free else tk.DISABLED)
        self.btn_play.config(text=C.PAUSE_ICON if self.playing else C.PLAY_ICON)
        if self.btn_start is not None:
            span = self.timeline.range
            for button in (self.btn_start, self.btn_end):
                button.config(state=tk.NORMAL if self.take else tk.DISABLED)
            self.btn_play_range.config(state=tk.NORMAL if span else tk.DISABLED)
            self.range_label.config(text=self._seconds(span) if span else "")

    def _seconds(self, span) -> str:
        """A range of frames, as the times it is between."""
        first, last = (self.take.times[k] for k in span)
        return f"{first:.2f} - {last:.2f} s"

    def say(self, text: str):
        self.status.config(text=text)

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------
    def _start_dir(self):
        """The folder that Load begins in."""
        return C.RECORDINGS_DIR

    def _arguments(self, path: Path):
        """What lib.recordings.replay.open_take needs besides the path; ValueError: do not open it."""
        return ()

    def _opened(self):
        """Another take is open."""

    def _draw(self, img, index: int):
        """Draw on a frame, at its full size."""

    def _draw_text(self, img):
        """Write on a frame, at the size it is shown."""

    def _shown(self, index: int):
        """A frame has been shown."""

    def _at_end(self, now: float):
        """
        Playing is at its last frame, now seconds into the take; called until it stops.
        With Loop, it starts again once the last frame was shown for a frame's time.
        """
        times = self.take.times
        if self.playback is None or not self.playback.loop.get() or len(times) < 2:
            self.pause()
        elif now - times[-1] >= np.median(np.diff(times)):
            self._t0 = time.perf_counter() - times[0] / self.speed
            self._show(0)

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def load_file(self):
        """Pick a video and open it; cancelling the dialog changes nothing."""
        self.pause()
        path = filedialog.askopenfilename(
            parent=self.frame, title="Load video", initialdir=self._start_dir(),
            filetypes=[*video_types(), ("All files", "*")])
        if path:
            self.open(Path(path))

    def open(self, path: Path):
        """Open a video in a progress window; if it fails the old one stays."""
        if not self._can_start():
            return
        self.pause()
        try:
            arguments = self._arguments(path)
        except ValueError as err:
            self.say(f"Not opened: {err}")
            return
        self._start(f"Opening {path.name}", "lib.recordings.replay:open_take",
                    (path, *arguments), lambda take: self._take_opened(path, take))

    def _take_opened(self, path: Path, take):
        """open_take has ended; take is None if it failed or was cancelled."""
        if take is None:
            if not self.closed:
                self.say(f"Not opened: {path.name}   {self.worker.note}")
            return
        if self.closed:
            take.close()
            return
        if self.take is not None:
            self.take.close()
        self.take, self.index = take, 0
        self.timeline.set_length(len(take.times))
        self._fit_video()                      # another shape
        self._opened()
        self.go(0)

    def job(self, title, function, *args, then):
        """
        Run a job of the worker in a progress window; then(result, note) when it ended, result
        None if it failed or was cancelled; not called if it could not start or the tab was
        closed meanwhile.
        """
        if not self._can_start():
            return
        self.pause()
        self._start(title, function, args, lambda result: None if self.closed
                    else then(result, self.worker.note))

    def _can_start(self) -> bool:
        """Whether a job can start now; if not, the status line says why."""
        if self.closed:
            return False
        if self._steps is not None:
            raise_open(self.progress)
            self.say("Wait for the job in its window to end")
            return False
        if self.worker.busy:
            self.say(f"Busy with {self.worker.title}: wait for it to end")
            return False
        return True

    def _start(self, title, function, args, then):
        """Run function of the worker with args in a progress window; then(result)."""
        try:
            steps = self.worker.run(function, *args, title=title)
        except Exception as err:     # busy, or its process cannot start
            self.say(f"Not started: {err}")
            return
        self._run(title, steps, then)

    def _run(self, title, steps, then):
        """
        Run steps in a progress window, which blocks nothing; then(result) when they ended,
        result None if they failed or were cancelled, also if the tab was closed meanwhile.
        """
        def ended(result):
            self._steps = None
            then(result)
            if not self.closed:
                self._sync()
        self._steps = steps
        self.progress = ProgressWindow(self.frame, title, steps, on_end=ended)
        self._sync()

    # ------------------------------------------------------------------
    # Marking a range
    # ------------------------------------------------------------------
    def set_start(self):
        """The range starts at the frame shown."""
        end = len(self.take.times) - 1
        if self.index >= end:
            self.say("A range has at least two frames")
            return
        span = self.timeline.range
        self.timeline.set_range((self.index, span[1] if span and span[1] > self.index else end))
        self._sync()

    def set_end(self):
        """The range ends with the frame shown."""
        span = self.timeline.range
        first = span[0] if span else 0
        if self.index <= first:
            self.say("The end must be after the start")
            return
        self.timeline.set_range((first, self.index))
        self._sync()

    def play_range(self):
        first, last = self.timeline.range
        self.go(first)
        self._play(last)

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.take is not None:
            if self.index >= len(self.take.times) - 1:
                self.go(0)
            self._play()

    def _play(self, last=None):
        """Play from the frame shown to the last one, or the end."""
        self.playing, self._last = True, last
        self._t0 = time.perf_counter() - self.take.times[self.index] / self.speed
        self._sync()
        self._tick()

    def pause(self):
        self.playing = False
        if self._job is not None:
            self.frame.after_cancel(self._job)
            self._job = None
        self._sync()

    def set_speed(self, speed: float):
        """Play at this speed, from where it is now."""
        if self.playing:
            now = time.perf_counter()
            self._t0 = now - (now - self._t0) * self.speed / speed
        self.speed = speed

    def _tick(self):
        """Show the frame that is due."""
        self._job = None
        times = self.take.times
        last = len(times) - 1 if self._last is None else self._last
        now = (time.perf_counter() - self._t0) * self.speed
        due = min(max(0, int(np.searchsorted(times, now, side="right")) - 1), last)
        if due != self.index:
            self._show(due)
        if self.playing and due >= last:
            self._at_end(now)
        if self.playing:         # _show pauses when a frame cannot be read
            self._job = self.frame.after(C.UI_TICK_MS, self._tick)

    def go(self, index: int):
        """Stop playing and show a frame, the nearest one there is."""
        if self.take is None:
            return
        self.pause()
        self._show(min(max(index, 0), len(self.take.times) - 1))

    def step(self, frames: int):
        self.go(self.index + frames)

    def _sought(self, index: int):
        if index != self.index:
            self.go(index)

    def refresh(self):
        if self.take is not None:
            self._show(self.index)

    # ------------------------------------------------------------------
    # Showing
    # ------------------------------------------------------------------
    def _show(self, index: int):
        take = self.take
        try:
            img = take.reader.frame(index).copy()
        except ValueError as err:
            self.playing = False
            self._sync()
            self.say(str(err))
            return
        self.index = index
        self._draw(img, index)
        img = fit_image(img, self.video_box.winfo_width(), self.video_box.winfo_height())
        self._draw_text(img)
        self._photo = show_image(self.video, img)
        self.timeline.set_cursor(index)
        self.time_label.config(text=f"{take.times[index]:6.2f} / {take.times[-1]:.2f} s")
        self._shown(index)

    def close(self):
        """The program is being closed."""
        self.closed = True
        self.pause()
        if self.progress is not None:
            self.progress.close()          # a job that runs is cancelled
        if self.take is not None:
            self.take.close()
