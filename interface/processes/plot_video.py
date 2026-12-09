"""
interface/processes/plot_video.py

save: the video of a take's plots, with their moving cursor, and beside them the camera's
video with its landmarks, above the 3D bodies, seen from a camera that goes round them:

    +--------+-----------+
    | video  |           |
    +--------+   plots   |
    | bodies |           |
    +--------+-----------+

A job for lib.common.worker.Worker; nothing here
may import Tkinter. Fixed values are in constants.py.
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb

import constants as C
from interface.processes.plot_process import SignalFigure, cursor_at
from lib.common.drawing import draw_floor, draw_poses, put_label
from lib.modeling import kinematics
from lib.recordings import video
from lib.ui.body_scene import BodyScene


def _bgr(colour: str) -> tuple:
    return tuple(round(255 * v) for v in to_rgb(colour)[::-1])


def _picture(history, unit, layout, style, size, names=None):
    """The plots without cursors, at a size (BGR), and the marks and times of them."""
    large = tuple(round(n * C.PLOT_VIDEO_OVERSAMPLE) for n in size)
    figure = SignalFigure()
    figure.names = names
    figure.set_style(style)
    figure.set_layout(layout)
    figure.resize(*large)
    figure.show_take(history, unit)
    canvas = FigureCanvasAgg(figure.fig)
    figure.update()
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba())[:, :, 2::-1]
    sx, sy = size[0] / image.shape[1], size[1] / image.shape[0]
    marks = []
    for kind, where, *colour in figure.marks():
        scale = (sx, sy, sx, sy) if kind == "line" else (sx, sy)
        marks.append((kind, np.asarray(where) * scale, *colour))
    return (cv2.resize(image, size, interpolation=cv2.INTER_AREA), marks,
            figure.history.t.copy())


def _draw_cursors(picture, marks, times, t, style):
    colour = _bgr(style.cursor_colour)
    for mark in marks:
        at = cursor_at(mark, times, t)
        if mark[0] == "line":
            x, top, bottom = at
            cv2.line(picture, (round(x), round(top)), (round(x), round(bottom)), colour, 1)
        elif at is not None:
            centre = round(at[0]), round(at[1])
            cv2.circle(picture, centre, style.dot_px, _bgr(mark[2]), -1, cv2.LINE_AA)
            cv2.circle(picture, centre, style.dot_px, colour, 1, cv2.LINE_AA)


def _camera(take, i, size, show):
    """Frame i of the camera's video as on Replay, whole, in a picture of a size."""
    image = take.reader.frame(i).copy()
    if len(show) > 2 and show[2] and take.corrected[i] is not None:
        draw_floor(image, take.corrected[i].overlay)
    draw_poses(image, take.results[i], take.corrected[i], *show[:2])
    (width, height), scale = size, min(size[0] / take.w, size[1] / take.h)
    w, h = round(take.w * scale), round(take.h * scale)
    picture = np.full((height, width, 3), C.PLOT_VIDEO_BAR_COLOUR, np.uint8)
    x, y = (width - w) // 2, (height - h) // 2
    picture[y:y + h, x:x + w] = cv2.resize(
        image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if show[0]:
        put_label(picture, [C.POSE_MODELS[take.model_key]])
    put_label(picture, kinematics.yaw_lines(take.results[i], take.corrected[i]), right=True)
    return picture


def _images(plots, style, take, bodies, look, show, camera_size, scene):
    """Generator of (t_s, frame, fraction done)."""
    picture, marks, plot_times = plots
    times = take.times
    for i, t in enumerate(times):
        frame = picture.copy()
        _draw_cursors(frame, marks, plot_times, t, style)
        left = _camera(take, i, camera_size, show)
        if scene is not None:
            turned = look.azimuth + 360 * (t - times[0]) / C.PLOT_VIDEO_TURN_S
            body = scene.render(replace(look, azimuth=float(turned % 360)), times, bodies, i)
            left = np.vstack([left, body[:, :, ::-1]])
        yield t - times[0], np.hstack([left, frame]), (i + 1) / len(times)


def save(dst: Path, take, history, bodies: dict, layout, style, look, show, names=None):
    """
    Generator of (fraction done, text) that writes the video of a lib.recordings.replay
    ReplayTake and returns dst. history: its poses as a lib.ui.signals.History; bodies:
    version -> (n, 18, 3) of kinematics.body_relative; look: the lib.ui.body_scene.BodyLook it
    starts with; show: whether the original and the corrected skeleton are on the camera's
    video; names: of the versions in the legends, None: the usual ones. Without a body to
    show, the camera's video has the whole left side. ValueError if it cannot
    be made. The take is this process's own: its file is closed.
    """
    scene = None
    try:
        yield 0.0, "Drawing the plots"
        width, height = C.PLOT_VIDEO_SIZE
        left = round(width * C.PLOT_VIDEO_LEFT_SHARE)
        plots = _picture(history, take.unit, layout, style, (width - left, height), names)
        camera_height = height
        if any(v in bodies for v in look.visible):
            camera_height = round(height * C.PLOT_VIDEO_CAMERA_SHARE)
            try:
                scene = BodyScene(left, height - camera_height)
            except Exception as err:     # drivers fail in many ways
                raise ValueError(f"The 3D view needs EGL: {err}") from None
        images = _images(plots, style, take, bodies, look, show, (left, camera_height), scene)
        for done in video.write(dst, C.PLOT_VIDEO_FORMAT, images, faststart=True):
            yield done, dst.name
        return dst
    finally:
        if scene is not None:
            scene.free()
        take.close()
