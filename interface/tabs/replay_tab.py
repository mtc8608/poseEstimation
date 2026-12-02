"""
interface/tabs/replay_tab.py

The Replay tab of interface/user_interface.py:

    +-----------+-----------------------------------------------------------+
    |  tree of  |  [|<] [<] [Play] [>] [>|]   3.2 / 11 s | [x] Show skeleton  |  Playback
    |  folders  |  ------------o-----------------------  | [ ] Show corrected |  and View
    |  and      |  [x] Loop   Speed ----o----   1.0x     | [Plots]            |  cards
    |  videos   |                                        | [Signals]          |
    |           +--------------------+------------------+-------------------+
    +-----------+  video             |  3D bodies and   |  correction       |
    | facts     |                    |  their controls  |                   |
    | [Refresh] |                    |                  |                   |
    | [Other]   |                    |                  |                   |
    +-----------+--------------------+------------------+-------------------+

The tree (interface/components/file_tree.py) shows the recordings folder, and below it what the
selected video is; Other file opens a video that is not in it. The divider beside it can be dragged.
The tree and the Playback card are those of interface/tabs/video_tab.py; the View card, the plots,
the Signals window and the 3D bodies are a ViewArea (interface/components/view_area.py).

A video is opened whole before it can be played (lib.recordings.replay.open_take): its poses come
from its raw CSV, or else the model selected in the top bar is run on it, and they are
corrected together, which the Live tab cannot do. That is done in another process
(worker, a lib.common.worker.Worker). So the corrected curves of a take can
differ from those seen live. Opening and playing are those of interface/tabs/video_tab.py. The 3D bodies (interface/components/body_view.py) are the original and the corrected pose at
the frame shown, each seen from its own torso.

Plots opens the window with the plots of the whole take, with cursors at the frame shown
(interface/components/playback.py); it only follows this tab. Its Save video writes them, with
the video and the 3D bodies as they are seen here, to the exports folder
(interface/processes/plot_video.py). Signals opens the one in which the signals
of the 3D view's trails and of the table of numbers are ticked (interface/components/signals_window.py).

The Correction panel (interface/components/correction_panel.py) holds the parameters of the
correction; Reanalyze corrects the poses of the open take again with them. Opening a
take goes back to the saved ones.
"""

import tkinter as tk

import constants as C
from lib.modeling import kinematics
from interface.components.correction_panel import CorrectionPanel
from interface.components.view_area import ViewArea
from interface.tabs.video_tab import VideoTab


class ReplayTab(VideoTab):
    """
    context(path) gives (kinematic_model block or None, field of view, reason why none,
    key of the model to run) for a video. on_signals(selection) is called when the ticked
    signals change; selection holds the ones to start with. on_save(values)
    stores parameters of the correction, by field key, and returns a text if it cannot.
    plot: the PlotWindow, which is this tab's while it is selected.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, on_save, plot):
        super().__init__(parent, worker, tree=True, playback=True)
        self.context, self.plot = context, plot
        self.locked = False       # the Settings window is open

        pad = C.UI_PADDING
        middle = tk.Frame(self.main)
        self.area = ViewArea(self.playback.cards, middle, plot, selection, on_signals,
                             self.job, self.say, on_video=self.refresh)
        middle.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self._video_label(middle).pack(side=tk.LEFT, anchor="n")
        self.area.body.frame.pack(side=tk.LEFT, anchor="n", padx=(pad, 0))
        card = tk.LabelFrame(middle, text="Correction")
        card.pack(side=tk.LEFT, anchor="n", fill=tk.BOTH, expand=True, padx=(3 * pad, pad))
        self.correction = CorrectionPanel(card, self.reanalyze, on_save)
        self.correction.frame.pack(fill=tk.BOTH, expand=True)
        self._status_label()
        self.files.reload()          # what it reports needs the status line
        self._sync()

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        super()._sync()
        self.area.sync()
        self.correction.set_state(
            self.take is not None and self.take.body_model is not None, not self.locked)

    def lock(self, locked: bool):
        """The Settings window is open or not: both must not store the parameters."""
        self.locked = locked
        self._sync()

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def _arguments(self, path):
        self.correction.reset()      # what was tried counts for the take it was tried on
        body_model, hfov, reason, model_key = self.context(path)
        return model_key, body_model, hfov, reason

    def _opened(self):
        take = self.take
        self.playback.reset_speed()
        self.files.select(take.path)
        self._show_poses()
        self.say(f"{take.path.name}   {len(take.times)} frames   poses: {take.source}"
                 + (f"   corrected: {take.corrected_reason}" if take.corrected_reason else ""))

    def reanalyze(self):
        """Correct the poses of the open take again with the parameters of the panel."""
        take = self.take
        if self._steps is not None or self.closed or take is None or take.body_model is None:
            return
        correction = self.correction.correction()
        if correction is None:       # a value is wrong, and marked
            return
        self.pause()
        corrected = self._run("Correcting", self.worker.run(
            "lib.recordings.replay:correct", take.results, take.times, take.w, take.h, take.body_model,
            take.hfov, correction))
        if self.closed:
            return
        if corrected is None:
            self.say(f"Not corrected again   {self.worker.note}")
            return
        take.corrected = corrected
        self._show_poses()
        self.say(f"{take.path.name}   corrected again")
        self.go(self.index)

    def _show_poses(self):
        """The poses of the open take, in the plots, the numbers and the 3D view."""
        take = self.take
        length = (kinematics.body_length(take.body_model) if take.body_model is not None
                  else None)
        self.area.set_poses(take, take.results, take.corrected, length, length,
                            take.corrected_reason, take.path.stem)
        self._sync()

    def show_plots(self):
        """Fill the plots window, while this tab is selected."""
        self.area.show_plots()

    def save_video(self):
        """Write the plots shown, the video and the 3D bodies of the open take to a video."""
        self.area.save_video()

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def pause(self):
        self.area.pause()
        super().pause()

    def _draw(self, img, index):
        self.area.draw(img, index)

    def _draw_text(self, img):
        self.area.draw_text(img, self.index)

    def _shown(self, index):
        self.area.shown(index, self.playing)

    def close(self):
        super().close()
        self.area.close()
