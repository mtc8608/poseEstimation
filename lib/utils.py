"""
lib/utils.py

The general technical parts:

    open_camera    opens a V4L2 webcam with sensible settings
    HeldCamera     a webcam that keeps its frame rate
    side_colour    colour of a bone or joint by body side
    draw_skeleton  draws bones and joints onto a frame
    put_label      writes readable text lines onto a frame
    Ema            exponential moving average for smoothed readouts
    write_rows     appends one model's joints for one frame to the raw CSV
    write_pose_row appends the 18 points of one frame to the pose CSV

All fixed values come from constants.py.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import cv2          # OpenCV: camera, drawing
import numpy as np

import constants as C

if TYPE_CHECKING:   # type hint only; keeps MediaPipe and LiteRT out of this import
    from lib.models import PoseResult


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------
class HeldCamera:
    """
    A camera (read() and release()) that may not lower its frame rate to expose longer:
    its images are darker instead. release() gives that back. note says why, if the camera
    cannot do so.
    """

    GET, SET = 0xC008561B, 0xC008561C      # VIDIOC_G_CTRL, VIDIOC_S_CTRL
    CONTROL = 0x009A0903                   # V4L2_CID_EXPOSURE_AUTO_PRIORITY

    def __init__(self, cap, index: int):
        self._cap, self._device = cap, f"/dev/video{index}"
        self._old, self.note = None, ""
        try:
            self._old = self._control(self.GET, 0)
            self._control(self.SET, 0)
        except (OSError, ImportError) as err:
            self._old, self.note = None, f"The camera's frame rate cannot be held: {err}"

    def _control(self, request: int, value: int) -> int:
        import fcntl     # not on every system
        with open(self._device, "rb", buffering=0) as device:
            reply = fcntl.ioctl(device, request, struct.pack("Ii", self.CONTROL, value))
        return struct.unpack("Ii", reply)[1]

    def read(self):
        return self._cap.read()

    def release(self):
        if self._old is not None:
            try:
                self._control(self.SET, self._old)
            except OSError:      # it was unplugged
                pass
            self._old = None
        self._cap.release()


def open_camera(index: int, width: int, height: int, hold_fps: bool = False):
    """
    Open /dev/video<index> and request a capture size; hold_fps: as a HeldCamera. Exits
    if it fails.
    """
    # CAP_V4L2 forces the Linux Video4Linux2 backend, which avoids OpenCV
    # trying GStreamer first and printing warnings.
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    # MJPG lets most USB/laptop webcams deliver 30 fps at 640x480 and above;
    # with raw YUYV they are often limited by USB bandwidth.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index} (/dev/video{index})")
    return HeldCamera(cap, index) if hold_fps else cap


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def side_colour(name_a: str, name_b: str):
    """Colour a bone by body side: both ends left, both right, or mixed/centre."""
    if name_a.startswith("left") and name_b.startswith("left"):
        return C.COLOUR_LEFT
    if name_a.startswith("right") and name_b.startswith("right"):
        return C.COLOUR_RIGHT
    return C.COLOUR_CENTRE


def draw_skeleton(img: np.ndarray, res: PoseResult, names, edges, colour=None, scale=1.0):
    """
    Draw bones then joints onto img in place. Low-confidence joints are skipped.
    colour is used for everything; None colours by body side. scale is the size of
    lines and dots relative to the usual one.
    """
    if not res.found:
        return
    thickness = max(1, int(C.BONE_THICKNESS_PX * scale))
    radius = max(1, int(C.JOINT_RADIUS_PX * scale))
    h, w = img.shape[:2]
    # Normalised -> integer pixel coordinates for OpenCV's drawing functions.
    # Joints the model does not have are NaN with score 0, so never drawn.
    pts = np.nan_to_num(res.xy_norm * np.array([w, h])).astype(int)
    ok = res.score >= C.DRAW_SCORE_THRESHOLD

    # Bones first, so the joint dots sit on top of the lines.
    for a, b in edges:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]),
                     colour or side_colour(names[a], names[b]), thickness, cv2.LINE_AA)

    for i, (x, y) in enumerate(pts):
        if ok[i]:
            fill = colour or side_colour(names[i], names[i])
            centre = (int(x), int(y))
            cv2.circle(img, centre, radius, fill, -1, cv2.LINE_AA)   # filled
            if radius >= C.OUTLINE_MIN_RADIUS_PX:
                cv2.circle(img, centre, radius, (0, 0, 0), 1, cv2.LINE_AA)   # outline


def put_label(img: np.ndarray, lines, origin=(10, 25)):
    """Write text lines with a dark backing box so they stay readable."""
    x, y = origin
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, C.FONT_SCALE, 1)
        cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 6), C.COLOUR_TEXT_BG, -1)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, C.FONT_SCALE,
                    C.COLOUR_TEXT, 1, cv2.LINE_AA)
        y += th + 14   # move down one line


# ----------------------------------------------------------------------------
# Smoothing for the on-screen readouts
# ----------------------------------------------------------------------------
class Ema:
    """
    Exponential moving average, used to smooth the displayed fps and inference
    time so the numbers are readable. alpha is the weight of the newest sample.
    """

    def __init__(self, alpha: float = C.EMA_ALPHA):
        self.alpha = alpha
        self.value = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value


# ----------------------------------------------------------------------------
# CSV dump
# ----------------------------------------------------------------------------
def _field_cells(res: PoseResult, i, w, h) -> list[str]:
    """The cells of constants.POINT_FIELDS for joint i; empty where the model has none."""
    x_n, y_n = float(res.xy_norm[i, 0]), float(res.xy_norm[i, 1])
    cells = [
        f"{x_n:.5f}", f"{y_n:.5f}", f"{x_n * w:.1f}", f"{y_n * h:.1f}",
        f"{res.z[i]:.5f}" if res.z is not None else "",
        f"{res.score[i]:.4f}",
    ]
    if res.world is not None:
        return cells + [f"{v:.5f}" for v in res.world[i]]
    return cells + ["", "", ""]


def write_rows(writer, frame_idx, t_s, model_name, res: PoseResult, names, w, h):
    """
    Append one row per joint for this model and frame, in the column order of
    constants.RAW_CSV_HEADER. When no person was found nothing is written for that
    model, so a missing frame in the CSV means "not detected".
    """
    if not res.found:
        return
    for i, name in enumerate(names):
        writer.writerow([frame_idx, f"{t_s:.4f}", model_name, i, name]
                        + _field_cells(res, i, w, h))


def write_pose_row(writer, frame_idx, t_s, model_name, res: PoseResult, w, h):
    """
    Append the row of this frame, in the column order of
    constants.POSE_CSV_HEADER. The cells of a point the model cannot give (NaN)
    are empty, and all of them when no person was found. The kinematic-state
    cells are always empty for now.
    """
    row = [frame_idx, f"{t_s:.4f}", model_name]
    for i in range(len(C.POINT_NAMES)):
        if res.found and not np.isnan(res.xy_norm[i, 0]):
            row += _field_cells(res, i, w, h)
        else:
            row += [""] * len(C.POINT_FIELDS)
    writer.writerow(row + [""] * len(C.STATE_COLUMNS))
