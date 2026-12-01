"""
interface/components/body_view.py

BodyView: the 3D bodies of the Replay tab, drawn by MuJoCo into an image, with their
controls: the original and the corrected pose, each shown or not, in its colour; views;
thickness; trails of the points of the ticked signals. The points come from
lib.modeling.kinematics.body_relative, so each body's torso stays still. Dragging turns the view,
the wheel zooms and a double click puts it back.
"""

import tkinter as tk
from tkinter import colorchooser

import mujoco
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image, ImageTk

import constants as C
from lib.common.drawing import side_colour

VERSIONS = ("original", "corrected")


def make_context(width: int, height: int):
    """An OpenGL context that needs no window. Fails where there is no EGL."""
    from mujoco.egl import GLContext      # only now: it must not stop the program
    return GLContext(width, height)


def _scene_model():
    """An empty MuJoCo model, as a scene needs one; it has the background."""
    w, h = C.BODY_VIEW_SIZE
    rgb = " ".join(f"{v:.3f}" for v in to_rgb(C.BODY_VIEW_COLOUR))
    return mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <visual><global offwidth="{w}" offheight="{h}"/></visual>
          <asset><texture type="skybox" builtin="flat" rgb1="{rgb}" rgb2="{rgb}"
                          width="16" height="96"/></asset>
        </mujoco>""")


class BodyView:
    """
    set_take gives the bodies of a take, show_frame says which frame is seen and
    show_reason a text instead; close() frees the graphics.
    """

    def __init__(self, parent):
        w, h = C.BODY_VIEW_SIZE
        pad = C.UI_PADDING
        self.frame = tk.Frame(parent)
        holder = tk.Frame(self.frame, width=w, height=h)
        holder.pack_propagate(False)      # the same size with an image and with text
        holder.pack(side=tk.TOP)
        self.label = tk.Label(holder, bg=C.BODY_VIEW_COLOUR, wraplength=w - 20)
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
        for version, colour in zip(VERSIONS, (C.BODY_VIEW_ORIGINAL, C.BODY_VIEW_CORRECTED)):
            self.visible[version] = tk.BooleanVar(self.frame, value=version == "corrected")
            self.colours[version] = colour
            tk.Checkbutton(row, text=version.capitalize(), variable=self.visible[version],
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
        self._gl = None         # graphics, made when first needed
        self._context = None
        self.camera = mujoco.MjvCamera()
        self._put_back()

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
        self.camera.lookat[:] = C.BODY_VIEW_LOOKAT
        self.camera.azimuth, self.camera.elevation = C.BODY_VIEW_ANGLES
        self.camera.distance = C.BODY_VIEW_DISTANCE[0]

    def reset(self):
        self._put_back()
        self.redraw()

    def look(self, name: str):
        """One of constants.BODY_VIEW_PRESETS."""
        self.camera.azimuth, self.camera.elevation = C.BODY_VIEW_PRESETS[name]
        self.redraw()

    def rotate(self, dx: float, dy: float):
        """Turn the view as dragged by dx, dy pixels."""
        self.camera.azimuth = (self.camera.azimuth - dx * C.BODY_VIEW_DEG_PER_PX) % 360
        self.camera.elevation = float(np.clip(
            self.camera.elevation - dy * C.BODY_VIEW_DEG_PER_PX, -89, 89))
        self.redraw()

    def zoom(self, steps: float):
        """Positive steps move away."""
        _, least, most = C.BODY_VIEW_DISTANCE
        self.camera.distance = float(np.clip(
            self.camera.distance * C.BODY_VIEW_ZOOM ** -steps, least, most))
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
    def _prepare(self):
        """Make the graphics, once."""
        w, h = C.BODY_VIEW_SIZE
        self._gl = make_context(w, h)
        self._gl.make_current()
        self._model = _scene_model()
        self._data = mujoco.MjData(self._model)
        mujoco.mj_forward(self._model, self._data)
        self._scene = mujoco.MjvScene(self._model, maxgeom=C.BODY_VIEW_MAX_SHAPES)
        self._option, self._perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
        self._context = mujoco.MjrContext(self._model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._context)

    def _draw(self):
        wanted = {v: self.bodies[v][self.index] for v in VERSIONS
                  if self.visible[v].get() and v in self.bodies}
        self.drawn = {v: p for v, p in wanted.items() if np.isfinite(p).all()}
        if not self.drawn:
            self._text(self._missing())
            return
        if not self.error:
            try:
                if self._context is None:
                    self._prepare()
                self.image = self._render()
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
            return "Tick Original or Corrected"
        if self.visible["corrected"].get() and self.reason:
            return f"No corrected pose: {self.reason}"
        if not self.visible["corrected"].get() and "original" not in self.bodies:
            return "The original pose is 2D"
        return "No pose in this frame"

    def _render(self):
        self._gl.make_current()
        scene = self._scene
        mujoco.mjv_updateScene(self._model, self._data, self._option, self._perturb,
                               self.camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        names = C.POINT_NAMES
        bone = C.BODY_VIEW_BONE_RADIUS * self.scales["Bones"].get()
        joint = C.BODY_VIEW_JOINT_RADIUS * self.scales["Joints"].get()
        for version, points in self.drawn.items():
            at = self._upright(points)
            own = np.array(to_rgb(self.colours[version]))
            sides = version == "corrected" and self.by_side.get()

            def colour(a, b):
                return np.array(side_colour(a, b)[::-1]) / 255 if sides else own
            for a, b in C.POINT_EDGES:
                self._add(mujoco.mjtGeom.mjGEOM_CAPSULE, bone, colour(names[a], names[b]),
                          at[a], at[b])
            for name, p in zip(names, at):
                self._add(mujoco.mjtGeom.mjGEOM_SPHERE, joint, colour(name, name), p)
        if self.trails.get():
            self._draw_trails()
        w, h = C.BODY_VIEW_SIZE
        view = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_render(view, scene, self._context)
        out = np.empty((h, w, 3), np.uint8)
        mujoco.mjr_readPixels(out, None, view, self._context)
        return np.flipud(out).copy()      # OpenGL's first row is the lowest

    @staticmethod
    def _upright(points):
        """MuJoCo's z is up; the points have y down and z backwards."""
        return np.asarray(points)[..., [0, 2, 1]] * (1, 1, -1)

    def _draw_trails(self):
        start = self.times[self.index] - self.scales["Trail (s)"].get()
        first = int(np.searchsorted(self.times, start))
        for version in self.drawn:
            path = self._upright(self.bodies[version][first:self.index + 1])
            for point, colour in self.marked:
                rgb = np.array(to_rgb(colour))
                if version == "original":       # a lighter shade, as in the plots
                    rgb = rgb + (1 - rgb) * C.PLOT_ORIGINAL_TINT
                for a, b in zip(path[:-1, point], path[1:, point]):
                    if np.isfinite(a).all() and np.isfinite(b).all():
                        self._add(mujoco.mjtGeom.mjGEOM_LINE, C.BODY_VIEW_TRAIL_PX, rgb, a, b)

    def _add(self, kind, radius, rgb, start, end=None):
        """Add a sphere, or a connection between two points, to the scene, if it fits."""
        scene = self._scene
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        rgba = np.array([*rgb, 1], np.float32)
        mujoco.mjv_initGeom(geom, kind, np.full(3, radius), np.asarray(start, float),
                            np.eye(3).ravel(), rgba)
        if end is not None:
            mujoco.mjv_connector(geom, kind, radius, np.asarray(start, float),
                                 np.asarray(end, float))
        scene.ngeom += 1

    def _free(self):
        if self._context is not None:
            self._gl.make_current()
            self._context.free()
            self._context = None
        if self._gl is not None:
            self._gl.free()
            self._gl = None

    def close(self):
        self._free()
        self.active = False
