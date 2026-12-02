"""
interface/tabs/population_tab.py

The Population tab of interface/user_interface.py: a take played back as on Replay, and beside
it a generated subject that makes the same movement with other body lengths:

    +-----------+------------------------------------------------------------------+
    |  tree of  |  Playback card  | View          | ViewGenerated | Generate          |
    |  folders  |                 | [x] Show ...  | [Plots]       | Sex [male v]      |
    |  and      |                 | [Plots] ...   | [Signals]     | [Generate]        |
    |           |                 |               |               | [Add noise]       |
    |           |                 |               |               | a box per kind    |
    |  videos   +-----------------+---------------+---------------+-------------------+
    +-----------+  video          |  3D bodies of  |  3D bodies of the generated   |
    | facts     |                 |  the take      |  subject                      |
    +-----------+-----------------+----------------+-------------------------------+

The tree, the Playback card, the video and the View area (interface/components/view_area.py) are
those of Replay (interface/tabs/replay_tab.py): a take is opened and corrected with its person's
model the same way. There is no Correction panel.

Generate draws a subject (lib.modeling.kinematics.draw_subject, around the take's person) and puts
the take's corrected poses on it (kinematics.retarget): the same joint angles, other bones.
Add noise varies the movement on that subject (kinematics.vary_movement) as its boxes say
(C.GENERATED_VARIATIONS: amplitude, offset, tempo, delay, wobble, start pose; 0 is off), new noise on
each press; a new subject keeps it. It is
shown by a second View area, ViewGenerated (the same component as View), with its own plots window, Signals window and 3D
bodies; there the take's corrected pose is called "original model" and the generated one
"generated model" (C.GENERATED_VERSION_NAMES). Its
plots window's Save video writes its plots, the camera's video as it is shown here and its 3D
bodies. Nothing is drawn on the video for it, and nothing is stored.
"""

import secrets
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

import constants as C
from lib.common.values import parse_number
from lib.modeling import kinematics
from interface.components.view_area import ViewArea
from interface.components.widgets import check_form
from interface.tabs.video_tab import VideoTab


class PopulationTab(VideoTab):
    """
    context(path) is that of the Replay tab. on_signals(selection) is called when the ticked
    signals change; selection holds the ones to start with. plot: the PlotWindow shared with the
    other tabs, this tab's while it is selected; plot_generated: the generated subject's own.
    """

    def __init__(self, parent, context, on_signals, selection: dict, worker, plot,
                 plot_generated):
        super().__init__(parent, worker, tree=True, playback=True)
        self.context = context
        self.generated = None     # what draw_subject gave, None before Generate
        self.noise_seed = None    # of the movement's noise, None: the take's own movement
        self.variation = None     # the kinematics.Variation it was drawn with

        pad = C.UI_PADDING
        cards, middle = self.playback.cards, tk.Frame(self.main)
        self.area = ViewArea(cards, middle, plot, selection, on_signals, self.job, self.say,
                             on_video=self.refresh)
        self.area_generated = ViewArea(
            cards, middle, plot_generated, selection, on_signals, self.job, self.say,
            title="ViewGenerated", video=False, kind="generated_plots", empty="Press Generate",
            names=C.GENERATED_VERSION_NAMES)
        card = tk.LabelFrame(cards, text="Generate", padx=pad, pady=pad)
        card.pack(side=tk.LEFT, fill=tk.Y, padx=(pad, 0))
        row = tk.Frame(card)
        row.pack(side=tk.TOP, anchor="w")
        tk.Label(row, text="Sex").pack(side=tk.LEFT)
        self.sex = tk.StringVar(self.frame, value=C.GENERATED_SEX_CHOICES[0])
        ttk.Combobox(row, textvariable=self.sex, values=C.GENERATED_SEX_CHOICES, width=8,
                     state="readonly").pack(side=tk.LEFT, padx=pad)
        self.btn_generate = tk.Button(card, text="Generate",
                                      width=10, command=self.generate)
        self.btn_generate.pack(side=tk.TOP, anchor="w", pady=(pad, 0))
        self.btn_noise = tk.Button(card, text="Add noise", width=10, command=self.add_noise)
        self.btn_noise.pack(side=tk.TOP, anchor="w")
        grid = tk.Frame(card)
        grid.pack(side=tk.TOP, anchor="w")
        self.noise_fields = [SimpleNamespace(key=key, label=label, lo=lo, hi=hi)
                             for key, (label, _, lo, hi, *_) in C.GENERATED_VARIATIONS.items()]
        self.noise_boxes = {}
        grey = ("TkDefaultFont", 8)
        for row, (key, (label, start, _, _, unit, text)) in enumerate(
                C.GENERATED_VARIATIONS.items()):
            tk.Label(grid, text=label).grid(row=row, column=0, sticky="w")
            box = tk.Entry(grid, width=5)
            box.insert(0, f"{start:g}")
            box.grid(row=row, column=1, sticky="w", padx=pad)
            self.noise_boxes[key] = box
            tk.Label(grid, text=unit).grid(row=row, column=2, sticky="w")
            tk.Label(grid, text=text, font=grey, fg="grey30").grid(
                row=row, column=3, sticky="w", padx=(pad, 0))
        tk.Label(card, text="0 = off", font=grey, fg="grey30").pack(side=tk.TOP, anchor="w")

        middle.pack(side=tk.TOP, fill=tk.X, padx=pad, pady=pad)
        self._video_label(middle).pack(side=tk.LEFT, anchor="n")
        for area in (self.area, self.area_generated):
            area.body.frame.pack(side=tk.LEFT, anchor="n", padx=(pad, 0))
        self._status_label()
        self.files.reload()          # what it reports needs the status line
        self._sync()

    @property
    def _can_generate(self) -> bool:
        take = self.take
        return (take is not None and take.body_model is not None
                and any(c is not None and c.q is not None for c in take.corrected))

    def _sync(self):
        """Set the widgets from the current state, in one place."""
        super()._sync()
        self.area.sync()
        self.area_generated.sync()
        self.btn_generate.config(state=tk.NORMAL if self._can_generate else tk.DISABLED)
        self.btn_noise.config(state=tk.NORMAL if self._can_generate and self.generated
                              else tk.DISABLED)

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------
    def _arguments(self, path):
        body_model, hfov, reason, model_key = self.context(path)
        return model_key, body_model, hfov, reason

    def _opened(self):
        take = self.take
        self.playback.reset_speed()
        self.files.select(take.path)
        length = (kinematics.body_length(take.body_model) if take.body_model is not None
                  else None)
        self.area.set_poses(take, take.results, take.corrected, length, length,
                            take.corrected_reason, take.path.stem)
        self.generated, self.noise_seed, self.variation = None, None, None
        self.area_generated.clear(
            "Press Generate" if self._can_generate
            else f"Nothing to generate from: {take.corrected_reason or 'no corrected pose'}")
        sex = (take.body_model or {}).get("sex")
        self.sex.set(sex if sex in C.GENERATED_SEX_CHOICES else "pooled")
        self._sync()
        self.say(f"{take.path.name}   {len(take.times)} frames   poses: {take.source}"
                 + (f"   corrected: {take.corrected_reason}" if take.corrected_reason else ""))

    def generate(self):
        """Draw a new subject; the movement keeps its noise, if it has one."""
        if self._steps is not None or self.closed or not self._can_generate:
            return
        try:
            generated = kinematics.draw_subject(self.take.body_model, self.sex.get(),
                                                secrets.randbits(32))
        except (OSError, KeyError, ValueError) as err:
            self.say(f"Not generated: {err}")
            return
        self._pose(generated, self.noise_seed, self.variation)

    def add_noise(self):
        """New noise on the take's movement, as much as the box says, on the subject there is."""
        if self._steps is not None or self.closed or self.generated is None:
            return
        values, _, text = check_form(
            self.noise_fields, lambda f, raw: parse_number(raw, f.lo, f.hi),
            {key: box.get() for key, box in self.noise_boxes.items()}, self.noise_boxes)
        if text:
            self.say(f"Not added: {text}")
            return
        self._pose(self.generated, secrets.randbits(32), kinematics.Variation(**values))

    def _pose(self, generated, noise_seed, variation):
        """Put the take's corrected poses on a generated subject, with noise_seed's noise."""
        take = self.take
        self.pause()
        try:
            poses = kinematics.retarget(generated, take.corrected, take.w, take.h, take.hfov,
                                        take.times, noise_seed, variation)
        except (OSError, KeyError, ValueError) as err:
            self.say(f"Not generated: {err}")
            return
        self.generated, self.noise_seed, self.variation = generated, noise_seed, variation
        name = f"{take.path.stem} generated {generated['seed']}"
        noise = "none" if noise_seed is None else f"{variation.text()}, seed {noise_seed}"
        if noise_seed is not None:
            name += f" noise {noise_seed}"
        self.area_generated.set_poses(
            take, take.corrected, poses, kinematics.body_length(take.body_model),
            kinematics.body_length(generated), "", name)
        self._sync()
        self.go(self.index)
        self.say(f"Generated: {generated['sex']}   seed {generated['seed']}   "
                 f"height {generated['height_cm']:.1f} cm   body {generated['body_cm']:.1f} cm"
                 f"   noise: {noise}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    def show_plots(self):
        """Fill the shared plots window, while this tab is selected."""
        self.area.show_plots()

    def show_generated_plots(self):
        """Fill the generated subject's plots window."""
        self.area_generated.show_plots()

    def save_video(self):
        """Save video of the shared plots window, while this tab is selected."""
        self.area.save_video()

    def save_generated_video(self):
        """The generated subject's plots, the video as shown here and its 3D bodies."""
        self.area_generated.save_video(self.area.on_video())

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def pause(self):
        self.area.pause()
        self.area_generated.pause()
        super().pause()

    def _draw(self, img, index):
        self.area.draw(img, index)

    def _draw_text(self, img):
        self.area.draw_text(img, self.index)

    def _shown(self, index):
        self.area.shown(index, self.playing)
        self.area_generated.shown(index, self.playing)

    def close(self):
        super().close()
        self.area.close()
        self.area_generated.close()
