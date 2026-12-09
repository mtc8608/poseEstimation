"""
lib/common/drawing.py

Drawing onto frames:

    side_colour    colour of a bone or joint by body side
    draw_skeleton  draws bones and joints onto a frame
    put_label      writes readable text lines onto a frame
    draw_poses     draws the original and the corrected skeleton
    draw_floor     the floor, very light, and the centre of mass, ground force and feet on it

All fixed values come from constants.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2          # OpenCV: drawing
import numpy as np

import constants as C

if TYPE_CHECKING:   # type hint only; keeps MediaPipe and LiteRT out of this import
    from lib.modeling.models import PoseResult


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


def draw_poses(img: np.ndarray, original: PoseResult, corrected: PoseResult | None,
               show_original: bool, show_corrected: bool):
    """Draw the skeletons that are wanted onto img in place, the corrected one on top."""
    if show_original:
        draw_skeleton(img, original, C.POINT_NAMES, C.POINT_EDGES)
    if corrected is not None and show_corrected:
        draw_skeleton(img, corrected, C.POINT_NAMES, C.POINT_EDGES, C.COLOUR_CORRECTED,
                      C.CORRECTED_SCALE)


def put_label(img: np.ndarray, lines, origin=(10, 25), right=False, bottom=False):
    """
    Write text lines, C.FONT_HEIGHT_PX high, with a dark backing box so they stay readable.
    right: they end at the right edge, as far from it as origin says. bottom: the last one's
    box ends as far above the bottom edge as origin[0] says. origin[1] is the first line's
    baseline when that is lower than the text is high.
    """
    font = C.FONT_HEIGHT_PX / cv2.getTextSize("H", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0][1]
    sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font, 1)[0] for line in lines]
    x, y = origin
    if sizes:
        y = max(y, sizes[0][1] + 6 + origin[0])     # the first line stays inside the image
    if bottom and sizes:
        y = img.shape[0] - origin[0] - 6 - sum(th + 14 for _, th in sizes[:-1])
    for line, (tw, th) in zip(lines, sizes):
        if right:
            x = img.shape[1] - origin[0] - tw
        cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 6), C.COLOUR_TEXT_BG, -1)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font,
                    C.COLOUR_TEXT, 1, cv2.LINE_AA)
        y += th + 14   # move down one line


def draw_floor(img: np.ndarray, overlay: dict | None):
    """
    The overlay "Floor and forces" onto img in place, under the skeletons: the floor as a
    light fill (C.FLOOR_ALPHA), the centre of mass with a line down to the floor, the ground
    force as an arrow from the centre of pressure, the heel and toe points on the floor.
    overlay: PoseResult.overlay, normalised points; None: nothing.
    """
    if not overlay:
        return
    h, w = img.shape[:2]

    def px(p):
        return np.round(np.asarray(p, float) * (w, h)).astype(int)

    if "floor" in overlay:
        shade = img.copy()
        cv2.fillPoly(shade, [px(overlay["floor"]).reshape(-1, 1, 2)], C.COLOUR_FLOOR,
                     cv2.LINE_AA)
        cv2.addWeighted(shade, C.FLOOR_ALPHA, img, 1 - C.FLOOR_ALPHA, 0, dst=img)
    if "com" in overlay:
        com = tuple(px(overlay["com"]).tolist())
        if "com_floor" in overlay:
            cv2.line(img, com, tuple(px(overlay["com_floor"]).tolist()), C.COLOUR_COM, 1,
                     cv2.LINE_AA)
        cv2.circle(img, com, C.JOINT_RADIUS_PX + 2, C.COLOUR_COM, -1, cv2.LINE_AA)
    if "cop" in overlay and "grf_tip" in overlay:
        cv2.arrowedLine(img, tuple(px(overlay["cop"]).tolist()),
                        tuple(px(overlay["grf_tip"]).tolist()), C.COLOUR_GRF,
                        C.BONE_THICKNESS_PX, cv2.LINE_AA, tipLength=0.15)
    for p in px(overlay.get("contacts", np.empty((0, 2)))).reshape(-1, 2):
        cv2.circle(img, tuple(p.tolist()), C.JOINT_RADIUS_PX + 1, C.COLOUR_CONTACT, -1,
                   cv2.LINE_AA)
