"""
interface/components/view_area.py

ViewArea: a View card and what hangs off it, for the poses of one whole take:

    View card (interface/components/widgets.py)  Show skeleton, Show corrected (on the video, if
                                                  it has them), Plots, Signals
    plots window (interface/components/playback.py)  the plots of the take, cursor at the frame shown;
                                                  its Save video writes them (interface/processes/plot_video.py)
    Signals window (interface/components/signals_window.py)  the ticked signals and their numbers
    3D bodies (interface/components/body_view.py)  each seen from its own torso, trails of the ticked points

The poses are given as two versions, "original" and "corrected", as everywhere else; where
they come from is the tab's. Replay has one area (the take's poses); Population has two (the
take's, and the generated subject's).
"""

import re
import time
import tkinter as tk

import numpy as np

import constants as C
from lib.common.drawing import draw_poses, put_label
from lib.modeling import kinematics
from lib.recordings import subjects
from lib.ui import signals
from interface.components.body_view import BodyView
from interface.components.signals_window import SignalsWindow
from interface.components.widgets import ViewCard


def video_path(path, kind: str = "plots"):
    """Where the next saved video of a take goes; numbers start at 1."""
    folder = subjects.person_folder(path)
    start = f"{folder.name}_" if folder is not None else ""
    start += f"{path.stem}_{kind}_"
    found = (re.fullmatch(f"{re.escape(start)}([0-9]+){re.escape(C.VIDEO_EXT)}", p.name)
             for p in C.EXPORTS_DIR.iterdir())
    number = max((int(m[1]) for m in found if m), default=0) + 1
    return C.EXPORTS_DIR / f"{start}{number:0{C.TAKE_NUMBER_DIGITS}d}{C.VIDEO_EXT}"


class ViewArea:
    """
    cards: the row its card goes in; bodies: where its 3D view is made (the tab packs
    body.frame). plot: the PlotWindow it fills. selection, on_signals(selection): the ticked
    signals to start with, and what is called when they change. run(title, function, *args,
    then=then) runs a job of the worker and calls then(result, note) when it ended; say(text)
    writes the status line. on_video() is called by the video boxes; with video=False there
    are none. kind: the part of a saved video's name before its number. empty: shown while it
    has no poses. names: version -> what it is called in the plots, the 3D view and the
    Signals window, None: "original" and "corrected".
    """

    def __init__(self, cards, bodies, plot, selection: dict, on_signals, run, say,
                 title="View", video=True, on_video=None, kind="plots", empty="No video",
                 names=None):
        self.plot, self.on_signals, self.run, self.say = plot, on_signals, run, say
        self.kind, self.empty, self.names = kind, empty, names
        if names is not None:
            plot.set_names(names)
        self.signals = SignalsWindow(cards, selection, self._ticked, self._show_numbers, names)
        self.card = ViewCard(cards, plot.open, on_video, self.signals.open, title, video,
                             on_units=self._units)
        self.card.frame.pack(side=tk.LEFT, fill=tk.Y, padx=(C.UI_PADDING, 0))
        self.body = BodyView(bodies, names)
        self.body.show_reason(empty)
        self.take = None          # the ReplayTake the poses are of, None: no poses
        self.corrected = []       # the corrected version, per frame
        self.name = ""            # shown in the plots window's title
        self.index = 0            # frame shown
        self.mass_kg = None       # the person's, for forces in N; None: not known
        self.show_floor = lambda: False   # the tab's: the overlay "Floor and forces" is ticked
        self.history = signals.History()
        self._cursor_at = 0.0     # perf_counter time the cursor was last moved

    # ------------------------------------------------------------------
    # What is shown
    # ------------------------------------------------------------------
    def set_poses(self, take, originals, corrected, original_length, corrected_length,
                  reason: str, name: str, mass_kg: float | None = None):
        """
        The poses of a take, PoseResults or None per frame. original_length: metres of the
        original body for the 3D view, None to measure it; corrected_length None: no
        corrected body in the 3D view, for reason. mass_kg: the person's, None if not known.
        """
        self.take, self.corrected, self.name = take, list(corrected), name
        self.mass_kg = mass_kg
        self.index = min(self.index, len(take.times) - 1)
        self.history = signals.History(self._mass())
        for t, original, fixed in zip(take.times, originals, corrected):
            self.history.append(t, original, fixed)
        self.show_plots()
        original_body, corrected_body = None, None
        if take.unit == "m":
            seen = self._positions(originals)
            length = (original_length if original_length is not None
                      else kinematics.seen_length(seen))
            original_body = self._relative(seen, length)
            if corrected_length is not None:
                corrected_body = self._relative(self._positions(corrected), corrected_length)
        self.body.set_take(take.times, original_body, corrected_body, reason)
        self._mark()
        self._show_numbers()
        self.sync()

    def clear(self, text: str | None = None):
        """No poses; text says why."""
        self.take, self.corrected, self.name, self.mass_kg = None, [], "", None
        self.history = signals.History()
        self.body.show_reason(text or self.empty)
        self.show_plots(text)
        self._show_numbers()
        self.sync()

    def show_plots(self, text: str | None = None):
        """Fill the plots window, while it belongs to this area."""
        if self.take is None:
            self.plot.show_text(text or self.empty)
        else:
            self.plot.show_take(self.history, self.take.unit, self.name,
                                self.take.times[self.index])

    def _mass(self) -> float | None:
        """The History's mass: the person's when the box of forces in N is ticked."""
        return self.mass_kg if self.card.absolute.get() else None

    def _units(self):
        """The box of forces in N was clicked."""
        self.history.mass_kg = self._mass()
        if self.take is not None:
            self.show_plots()
            self._show_numbers()

    def sync(self):
        """The boxes that need a corrected pose, or the person's mass."""
        has = self.take is not None and any(c is not None for c in self.corrected)
        if self.card.chk_corrected is not None:
            self.card.chk_corrected.config(state=tk.NORMAL if has else tk.DISABLED)
        self.card.chk_absolute.config(
            state=tk.NORMAL if has and self.mass_kg else tk.DISABLED)
        self.signals.set_available(has)

    @staticmethod
    def _positions(results):
        blank = np.full((len(C.POINT_NAMES), 3), np.nan)
        return np.array([r.pos if r is not None and r.found and r.pos is not None else blank
                         for r in results], float)

    @staticmethod
    def _relative(positions, length):
        return np.array([kinematics.body_relative(p, length) if np.isfinite(p).all() else p
                         for p in positions])

    def _ticked(self, selection: dict):
        """Other signals are ticked."""
        self._mark()
        self._show_numbers()
        self.on_signals(selection)

    def _mark(self):
        """The points of the ticked signals, for the trails."""
        marked = {}
        for key, entry in self.signals.selection.items():
            name = key.rpartition(".")[0]
            if name in C.POINT_NAMES:
                marked.setdefault(C.POINT_NAMES.index(name), entry["colour"])
        self.body.set_marked(marked.items())

    def _show_numbers(self):
        """jitter, at rest and range of the ticked signals, over the whole take."""
        if not self.signals.is_open:
            return
        rows = []
        if self.take is not None:
            tracks = {v: self.history.track(v) for v in signals.History.VERSIONS}
            for key, entry in self.signals.selection.items():
                rows.append((signals.SIGNALS[key].label, {
                    v: signals.summary(key, tracks[v], self.take.unit) if entry[v] else None
                    for v in tracks}))
        self.signals.show_numbers(rows)

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def shown(self, index: int, playing: bool):
        """A frame of the take has been shown."""
        self.index = index
        if self.take is None:
            return
        self.body.show_frame(index)
        now = time.perf_counter()
        if not playing or now - self._cursor_at >= 1 / C.PLOT_CURSOR_FPS:
            self._cursor_at = now
            self.plot.set_cursor(self.take.times[index])

    def pause(self):
        if self.take is not None:
            self.plot.set_cursor(self.take.times[self.index])

    # ------------------------------------------------------------------
    # The video
    # ------------------------------------------------------------------
    def on_video(self) -> tuple[bool, bool]:
        """Whether the original and the corrected skeleton are drawn on the video."""
        return self.card.show_skeleton.get(), self.card.show_corrected.get()

    def draw(self, img, index: int):
        """The take's skeletons on a frame of its video, at its full size, as the boxes say."""
        take = self.take
        draw_poses(img, take.results[index], take.corrected[index], *self.on_video())

    def draw_text(self, img, index: int, yaw: bool = True, lines=()):
        """
        The model's name and, with yaw, the body angles, on a frame at the size it is shown;
        lines are written top left below the name (or in its place without the skeleton).
        """
        take = self.take
        names = [C.POSE_MODELS[take.model_key]] if self.card.show_skeleton.get() else []
        put_label(img, names + list(lines))
        if yaw:
            put_label(img, kinematics.yaw_lines(take.results[index], take.corrected[index]),
                      right=True)

    def save_video(self, show=None):
        """
        Write the plots shown, the camera's video and the 3D bodies of the take to a video;
        show: whether the original and the corrected skeleton are on the camera's video,
        None: as this card's boxes say.
        """
        show = self.on_video() if show is None else show
        show = (*show[:2], self.show_floor())
        take = self.take
        if take is None:
            return
        layouts, look = self.plot.layouts, self.body.current_look()
        try:
            C.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
            target = video_path(take.path, self.kind)
        except OSError as err:
            self.say(f"Not saved: {err}")
            return
        self.run("Saving video", "interface.processes.plot_video:save", target, take,
                 self.history, self.body.bodies, layouts.shown, layouts.style, look, show,
                 self.names, then=lambda saved, note: self.say(
                     f"Saved {saved}" if saved else f"Not saved: {target.name}   {note}"))

    def close(self):
        self.signals.close()
        self.body.close()
