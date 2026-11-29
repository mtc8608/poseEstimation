"""
interface/body_view.py

BodyView: the 3D body of the Replay tab, drawn by MuJoCo into an image. The points come
from lib.kinematics.body_relative, so the torso stays still. Dragging turns the view,
the wheel zooms and a double click puts it back.
"""

import tkinter as tk

import mujoco
import numpy as np
from PIL import Image, ImageTk

import constants as C
from lib.utils import side_colour


def make_context(width: int, height: int):
    """An OpenGL context that needs no window. Fails where there is no EGL."""
    from mujoco.egl import GLContext      # only now: it must not stop the program
    return GLContext(width, height)


def _scene_model():
    """An empty MuJoCo model, as a scene needs one; it has the background."""
    w, h = C.BODY_VIEW_SIZE
    rgb = " ".join(f"{int(C.BODY_VIEW_COLOUR[i:i + 2], 16) / 255:.3f}" for i in (1, 3, 5))
    return mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <visual><global offwidth="{w}" offheight="{h}"/></visual>
          <asset><texture type="skybox" builtin="flat" rgb1="{rgb}" rgb2="{rgb}"
                          width="16" height="96"/></asset>
        </mujoco>""")


class BodyView:
    """show(points) or show_reason(text) says what is seen; close() frees the graphics."""

    def __init__(self, parent):
        w, h = C.BODY_VIEW_SIZE
        self.frame = tk.Frame(parent, width=w, height=h)
        self.frame.pack_propagate(False)      # the same size with an image and with text
        self.label = tk.Label(self.frame, bg=C.BODY_VIEW_COLOUR, wraplength=w - 20)
        self.label.pack(fill=tk.BOTH, expand=True)
        self.label.bind("<Button-1>", self._pressed)
        self.label.bind("<B1-Motion>", self._dragged)
        self.label.bind("<Double-Button-1>", lambda _e: self.reset())
        self.label.bind("<Button-4>", lambda _e: self.zoom(-1))
        self.label.bind("<Button-5>", lambda _e: self.zoom(1))
        self.label.bind("<MouseWheel>", lambda e: self.zoom(-1 if e.delta > 0 else 1))

        self.points = None      # (18, 3) shown, None while there is a reason instead
        self.image = None       # last image drawn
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
    def show(self, points):
        """Show a body: points (18, 3) of lib.kinematics.body_relative."""
        self.points = points
        self._draw()

    def show_reason(self, text: str):
        """Say why there is no body."""
        self.points = None
        self._photo = None
        self.label.config(image="", text=text)

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def _put_back(self):
        self.camera.lookat[:] = C.BODY_VIEW_LOOKAT
        self.camera.azimuth, self.camera.elevation = C.BODY_VIEW_ANGLES
        self.camera.distance = C.BODY_VIEW_DISTANCE[0]

    def reset(self):
        self._put_back()
        self._draw()

    def rotate(self, dx: float, dy: float):
        """Turn the view as dragged by dx, dy pixels."""
        self.camera.azimuth = (self.camera.azimuth - dx * C.BODY_VIEW_DEG_PER_PX) % 360
        self.camera.elevation = float(np.clip(
            self.camera.elevation - dy * C.BODY_VIEW_DEG_PER_PX, -89, 89))
        self._draw()

    def zoom(self, steps: float):
        """Positive steps move away."""
        _, least, most = C.BODY_VIEW_DISTANCE
        self.camera.distance = float(np.clip(
            self.camera.distance * C.BODY_VIEW_ZOOM ** -steps, least, most))
        self._draw()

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
        self._scene = mujoco.MjvScene(self._model, maxgeom=200)
        self._option, self._perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
        self._context = mujoco.MjrContext(self._model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._context)

    def _draw(self):
        if self.points is None:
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
            self._photo = None
            self.label.config(image="", text=self.error)
            return
        self._photo = ImageTk.PhotoImage(Image.fromarray(self.image))
        self.label.config(image=self._photo, text="")

    def _render(self):
        self._gl.make_current()
        scene = self._scene
        mujoco.mjv_updateScene(self._model, self._data, self._option, self._perturb,
                               self.camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        # MuJoCo's z is up; the points have y down and z backwards.
        at = self.points[:, [0, 2, 1]] * (1, 1, -1)
        names = C.POINT_NAMES
        for a, b in C.POINT_EDGES:
            self._add(mujoco.mjtGeom.mjGEOM_CAPSULE, C.BODY_VIEW_BONE_RADIUS,
                      side_colour(names[a], names[b]), at[a], at[b])
        for name, p in zip(names, at):
            self._add(mujoco.mjtGeom.mjGEOM_SPHERE, C.BODY_VIEW_JOINT_RADIUS,
                      side_colour(name, name), p)
        w, h = C.BODY_VIEW_SIZE
        view = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_render(view, scene, self._context)
        out = np.empty((h, w, 3), np.uint8)
        mujoco.mjr_readPixels(out, None, view, self._context)
        return np.flipud(out).copy()      # OpenGL's first row is the lowest

    def _add(self, kind, radius, bgr, start, end=None):
        """Add a sphere, or a capsule between two points, to the scene."""
        scene = self._scene
        geom = scene.geoms[scene.ngeom]
        rgba = np.array([*reversed(bgr), 255], np.float32) / 255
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
        self.points = None
