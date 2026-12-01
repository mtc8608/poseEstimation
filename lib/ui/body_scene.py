"""
lib/ui/body_scene.py

The 3D bodies, drawn by MuJoCo into an image, without a window:

    BodyLook   what is drawn and how, and from where it is seen
    drawable   the bodies of a frame that can be drawn
    BodyScene  draws them

The points come from lib.modeling.kinematics.body_relative. Used by the 3D view of the
Replay tab (interface/components/body_view.py) and by the saved videos
(interface/processes/plot_video.py). Nothing here may import Tkinter.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from matplotlib.colors import to_rgb

import constants as C
from lib.common.drawing import side_colour

VERSIONS = ("original", "corrected")


@dataclass(frozen=True)
class BodyLook:
    visible: tuple           # of VERSIONS, those that are drawn
    colours: dict            # version -> "#rrggbb"
    by_side: bool            # the corrected body is coloured by side instead
    bone: float              # thickness, as factors
    joint: float
    trail_s: float | None    # length of the trails, None: no trails
    marked: tuple            # (point index, "#rrggbb") of the points with a trail
    azimuth: float           # degrees
    elevation: float
    distance: float          # body lengths


def make_context(width: int, height: int):
    """An OpenGL context that needs no window. Fails where there is no EGL."""
    from mujoco.egl import GLContext      # only now: it must not stop the program
    return GLContext(width, height)


def _scene_model(width: int, height: int):
    """An empty MuJoCo model, as a scene needs one; it has the background."""
    rgb = " ".join(f"{v:.3f}" for v in to_rgb(C.BODY_VIEW_COLOUR))
    return mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <visual><global offwidth="{width}" offheight="{height}"/></visual>
          <asset><texture type="skybox" builtin="flat" rgb1="{rgb}" rgb2="{rgb}"
                          width="16" height="96"/></asset>
        </mujoco>""")


def drawable(look: BodyLook, bodies: dict, index: int) -> dict:
    """version -> points, of a frame; bodies: version -> (n, 18, 3), NaN without a pose."""
    wanted = {v: bodies[v][index] for v in VERSIONS if v in look.visible and v in bodies}
    return {v: p for v, p in wanted.items() if np.isfinite(p).all()}


class BodyScene:
    """The graphics, made here; free() gives them back. Any error: they cannot be made."""

    def __init__(self, width: int, height: int):
        self.size = width, height
        self._gl = self._context = None
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = C.BODY_VIEW_LOOKAT
        try:
            self._gl = make_context(width, height)
            self._gl.make_current()
            self._model = _scene_model(width, height)
            self._data = mujoco.MjData(self._model)
            mujoco.mj_forward(self._model, self._data)
            self._scene = mujoco.MjvScene(self._model, maxgeom=C.BODY_VIEW_MAX_SHAPES)
            self._option, self._perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
            self._context = mujoco.MjrContext(self._model, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._context)
        except BaseException:
            self.free()
            raise

    def render(self, look: BodyLook, times, bodies: dict, index: int) -> np.ndarray:
        """(h, w, 3) RGB of a frame; only the background if no body can be drawn."""
        self._gl.make_current()
        scene, camera = self._scene, self.camera
        camera.azimuth, camera.elevation = look.azimuth, look.elevation
        camera.distance = look.distance
        mujoco.mjv_updateScene(self._model, self._data, self._option, self._perturb,
                               camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        names = C.POINT_NAMES
        bone = C.BODY_VIEW_BONE_RADIUS * look.bone
        joint = C.BODY_VIEW_JOINT_RADIUS * look.joint
        drawn = drawable(look, bodies, index)
        for version, points in drawn.items():
            at = self._upright(points)
            own = np.array(to_rgb(look.colours[version]))
            sides = version == "corrected" and look.by_side

            def colour(a, b):
                return np.array(side_colour(a, b)[::-1]) / 255 if sides else own
            for a, b in C.POINT_EDGES:
                self._add(mujoco.mjtGeom.mjGEOM_CAPSULE, bone, colour(names[a], names[b]),
                          at[a], at[b])
            for name, p in zip(names, at):
                self._add(mujoco.mjtGeom.mjGEOM_SPHERE, joint, colour(name, name), p)
        if look.trail_s is not None:
            self._draw_trails(look, times, bodies, drawn, index)
        w, h = self.size
        view = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_render(view, scene, self._context)
        out = np.empty((h, w, 3), np.uint8)
        mujoco.mjr_readPixels(out, None, view, self._context)
        return np.flipud(out).copy()      # OpenGL's first row is the lowest

    @staticmethod
    def _upright(points):
        """MuJoCo's z is up; the points have y down and z backwards."""
        return np.asarray(points)[..., [0, 2, 1]] * (1, 1, -1)

    def _draw_trails(self, look, times, bodies, drawn, index):
        first = int(np.searchsorted(times, times[index] - look.trail_s))
        for version in drawn:
            path = self._upright(bodies[version][first:index + 1])
            for point, colour in look.marked:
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

    def free(self):
        if self._context is not None:
            self._gl.make_current()
            self._context.free()
            self._context = None
        if self._gl is not None:
            self._gl.free()
            self._gl = None
