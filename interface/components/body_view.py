"""
interface/components/body_view.py

BodyView: the 3D bodies of the Replay tab, drawn by lib/ui/body_scene.py, with their
controls: the original and the corrected pose, each shown or not, in its colour; views;
thickness; trails of the points of the ticked signals. The points come from
lib.modeling.kinematics.body_relative, so each body's torso stays still. Dragging turns the view,
the wheel zooms and a double click puts it back. The image fills the room the view gets (pack
frame with fill=tk.BOTH, expand=True); it is drawn again at a new size once that stops changing.
"""

import tkinter as tk
from tkinter import colorchooser

import numpy as np
from PIL import Image, ImageTk

import constants as C
from lib.ui.body_scene import VERSIONS, BodyLook, BodyScene, drawable


class BodyView:
    """
    set_take gives the bodies of a take, show_frame says which frame is seen and
    show_reason a text instead; close() frees the graphics.
    """

    def __init__(self, parent, names: dict | None = None):
        """names: version -> what its box says, None: the version's own name."""
        w, h = C.BODY_VIEW_SIZE
        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        self.size = (w, h)                # of the image, that of the room it is in
        self._resize_job = None
        holder = tk.Frame(self.frame, width=w, height=h)
        holder.pack_propagate(False)      # the same size with an image and with text
        holder.bind("<Configure>", self._resized)
        holder.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.holder = holder
        self.label = tk.Label(holder, bg=C.BODY_VIEW_COLOUR, wraplength=w - 20,
                              borderwidth=0, highlightthickness=0, padx=0, pady=0)
        self.label.pack(fill=tk.BOTH, expand=True)
        self.label.bind("<Button-1>", self._pressed)
        self.label.bind("<B1-Motion>", self._dragged)
        self.label.bind("<Double-Button-1>", lambda _e: self.reset())
        self.label.bind("<Button-4>", lambda _e: self.zoom(-1))
        self.label.bind("<Button-5>", lambda _e: self.zoom(1))
        self.label.bind("<MouseWheel>", lambda e: self.zoom(-1 if e.delta > 0 else 1))

        # --- controls -----------------------------------------------------
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X, pady=(pad, 0))
        self.visible, self.colours, self.swatches = {}, {}, {}
        self.names = {v: (names or {}).get(v, v).capitalize() for v in VERSIONS}
        for version, colour in zip(VERSIONS, (C.BODY_VIEW_ORIGINAL, C.BODY_VIEW_CORRECTED)):
            self.visible[version] = tk.BooleanVar(self.frame, value=version == "corrected")
            self.colours[version] = colour
            tk.Checkbutton(row, text=self.names[version], variable=self.visible[version],
                           command=self.redraw).pack(side=tk.LEFT)
            self.swatches[version] = tk.Button(
                row, width=2, pady=0, bg=colour, activebackground=colour,
                command=lambda v=version: self.pick_colour(v))
            self.swatches[version].pack(side=tk.LEFT, padx=(0, pad))
        self.by_side = tk.BooleanVar(self.frame, value=True)
        tk.Checkbutton(row, text="by side", variable=self.by_side,
                       command=self.redraw).pack(side=tk.LEFT)
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X)
        for name in C.BODY_VIEW_PRESETS:
            tk.Button(row, text=name, pady=0, command=lambda n=name: self.look(n)) \
                .pack(side=tk.LEFT)
        tk.Button(row, text="Reset", pady=0, command=self.reset).pack(side=tk.LEFT)
        self.trails = tk.BooleanVar(self.frame, value=False)
        tk.Checkbutton(row, text="Trails", variable=self.trails, command=self.redraw) \
            .pack(side=tk.LEFT, padx=(pad, 0))
        row = tk.Frame(self.frame)
        row.pack(side=tk.TOP, fill=tk.X)
        self.scales = {}
        for name, (start, least, most) in (("Bones", C.BODY_VIEW_THICKNESS),
                                           ("Joints", C.BODY_VIEW_THICKNESS),
                                           ("Trail (s)", C.BODY_VIEW_TRAIL_S)):
            tk.Label(row, text=name).pack(side=tk.LEFT)
            scale = tk.Scale(row, orient=tk.HORIZONTAL, from_=least, to=most, resolution=0.1,
                             length=80, showvalue=False)
            scale.set(start)
            scale.config(command=lambda _v: self.redraw())
            scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.scales[name] = scale

        self.bodies = {}        # version -> (n, 18, 3) of the take, NaN without a pose
        self.times = np.zeros(0)
        self.reason = ""        # why there is no corrected body
        self.index = 0          # frame seen
        self.marked = []        # (point index, colour "#rrggbb"), for the trails
        self.active = False     # bodies are shown, not a reason
        self.image = None       # last image drawn
        self.drawn = {}         # version -> points of the last image
        self.error = ""         # why it cannot be drawn
        self._photo = None
        self._mouse = (0, 0)
        self._scene = None      # graphics, made when first needed
        self._put_back()

    def min_width(self) -> int:
        """The width the view needs: its controls', and at least C.BODY_VIEW_MIN_WIDTH_PX."""
        rows = [w for w in self.frame.winfo_children() if w is not self.holder]
        return max([C.BODY_VIEW_MIN_WIDTH_PX, *(w.winfo_reqwidth() for w in rows)])

    def _resized(self, event):
        """The room changed: draw at its size once it stops changing."""
        size = (max(event.width, 1), max(event.height, 1))
        if size == self.size:
            return
        self.size = size
        self.label.config(wraplength=max(size[0] - 20, 1))
        if self._resize_job is not None:
            self.frame.after_cancel(self._resize_job)
        self._resize_job = self.frame.after(C.RESIZE_DELAY_MS, self._new_size)

    def _new_size(self):
        self._resize_job = None
        self._free()                      # the graphics are made for one size
        self.redraw()

    # ------------------------------------------------------------------
    # What is seen
    # ------------------------------------------------------------------
    def set_take(self, times, original, corrected, reason: str):
        """
        The bodies of a take, (n, 18, 3) of lib.modeling.kinematics.body_relative with NaN where
        there is no pose, or None; reason: why there is no corrected one.
        """
        self.times = np.asarray(times, float)
        self.bodies = {v: p for v, p in zip(VERSIONS, (original, corrected)) if p is not None}
        self.reason = reason

    def set_marked(self, marked):
        """The points whose trails are drawn, (index, colour)."""
        self.marked = list(marked)
        self.redraw()

    def show_frame(self, index: int):
        self.index, self.active = index, True
        self._draw()

    def show_reason(self, text: str):
        """A text instead of a body."""
        self.active = False
        self._text(text)

    def redraw(self):
        if self.active:
            self._draw()

    def _text(self, text):
        self._photo = None
        self.label.config(image="", text=text)

    def pick_colour(self, version):
        _, colour = colorchooser.askcolor(self.colours[version], parent=self.frame,
                                          title=version.capitalize())
        if colour:
            self.set_colour(version, colour)

    def set_colour(self, version, colour: str):
        self.colours[version] = colour
        self.swatches[version].config(bg=colour, activebackground=colour)
        if version == "corrected":
            self.by_side.set(False)     # else the colour would not be seen
        self.redraw()

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def _put_back(self):
        self.azimuth, self.elevation = C.BODY_VIEW_ANGLES
        self.distance = C.BODY_VIEW_DISTANCE[0]

    def reset(self):
        self._put_back()
        self.redraw()

    def look(self, name: str):
        """One of constants.BODY_VIEW_PRESETS."""
        self.azimuth, self.elevation = C.BODY_VIEW_PRESETS[name]
        self.redraw()

    def rotate(self, dx: float, dy: float):
        """Turn the view as dragged by dx, dy pixels."""
        self.azimuth = (self.azimuth - dx * C.BODY_VIEW_DEG_PER_PX) % 360
        self.elevation = float(np.clip(
            self.elevation - dy * C.BODY_VIEW_DEG_PER_PX, -89, 89))
        self.redraw()

    def zoom(self, steps: float):
        """Positive steps move away."""
        _, least, most = C.BODY_VIEW_DISTANCE
        self.distance = float(np.clip(
            self.distance * C.BODY_VIEW_ZOOM ** -steps, least, most))
        self.redraw()

    def _pressed(self, event):
        self._mouse = event.x, event.y

    def _dragged(self, event):
        dx, dy = event.x - self._mouse[0], event.y - self._mouse[1]
        self._mouse = event.x, event.y
        self.rotate(dx, dy)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def current_look(self) -> BodyLook:
        """What is seen now, for drawing it elsewhere too."""
        return BodyLook(
            tuple(v for v in VERSIONS if self.visible[v].get()), dict(self.colours),
            self.by_side.get(), self.scales["Bones"].get(), self.scales["Joints"].get(),
            self.scales["Trail (s)"].get() if self.trails.get() else None, tuple(self.marked),
            self.azimuth, self.elevation, self.distance)

    def _draw(self):
        look = self.current_look()
        self.drawn = drawable(look, self.bodies, self.index)
        if not self.drawn:
            self._text(self._missing())
            return
        if not self.error:
            try:
                if self._scene is None:
                    self._scene = BodyScene(*self.size)
                self.image = self._scene.render(look, self.times, self.bodies, self.index)
            except Exception as err:     # drivers fail in many ways; the tab goes on
                self.error = f"The 3D view needs EGL: {err}"
                self._free()
        if self.error:
            self._text(self.error)
            return
        self._photo = ImageTk.PhotoImage(Image.fromarray(self.image))
        self.label.config(image=self._photo, text="")

    def _missing(self) -> str:
        """Why nothing is drawn."""
        if not any(v.get() for v in self.visible.values()):
            return f"Tick {self.names['original']} or {self.names['corrected']}"
        if self.visible["corrected"].get() and self.reason:
            return f"No corrected pose: {self.reason}"
        if not self.visible["corrected"].get() and "original" not in self.bodies:
            return "The original pose is 2D"
        return "No pose in this frame"

    def _free(self):
        if self._scene is not None:
            self._scene.free()
            self._scene = None

    def close(self):
        self._free()
        self.active = False
