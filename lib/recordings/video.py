"""
lib/recordings/video.py

Video files:

    open_capture  OpenCV's reader of a file
    frame_step    seconds from a frame to the next, as far as the file tells
    codec         name of a file's video codec
    size          width and height of its frames, as read
    frames        its frames with their times
    write         writes frames to a file
    convert       writes a copy in another format, optionally with something drawn on it
    skeleton      draws the points of a take's CSV, for convert

Frames are read with OpenCV, as everywhere else, so they are the frames the models
see (turned upright if the file says so). Files are written with PyAV, because
OpenCV cannot write H.264. Fixed values are in constants.py.
"""

import csv
import os
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

import constants as C
from lib.common.drawing import draw_skeleton
from lib.common.take_csv import cell
from lib.modeling.models import PoseResult


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def codec(path: Path) -> str:
    """FFmpeg's name of the video codec ("h264", "mpeg4", ...); ValueError if unreadable."""
    try:
        with av.open(str(path)) as file:
            return file.streams.video[0].codec_context.name
    except (av.FFmpegError, IndexError) as err:
        raise ValueError(f"{path.name}: not a readable video ({err})") from None


def open_capture(path: Path):
    """ValueError if it is not a readable video."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"{path.name}: not a readable video")
    return cap


def frame_step(fps: float) -> float:
    """1 / fps, or that of constants.VIDEO_FPS if the file gives no usable fps."""
    return 1 / (fps if np.isfinite(fps) and fps > 0 else C.VIDEO_FPS)


def size(path: Path) -> tuple[int, int]:
    """(width, height); ValueError if the file has no frame that can be read."""
    cap = open_capture(path)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"{path.name}: no frames could be read")
    return frame.shape[1], frame.shape[0]


def frames(path: Path, first: int = 0, last: int | None = None):
    """
    Generator of (t_s, frame, fraction done); t_s is the file's own time, from 0 and
    always increasing. first, last: the frames wanted, as FrameReader numbers them, t_s
    then counts from the first one; while those before it are passed over, frame is None
    now and then. ValueError if no frame, or not the last one, can be read.
    """
    cap = open_capture(path)
    try:
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) if last is None else last - first + 1
        step = frame_step(cap.get(cv2.CAP_PROP_FPS))
        for k in range(first):
            if not cap.grab():
                break
            if k % 30 == 0:
                yield 0.0, None, 0.0
        start = before = None
        n = 0
        while last is None or n < total:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            start = t if start is None else start
            t -= start
            if before is not None and t <= before:    # a file without usable times
                t = before + step
            before = t
            n += 1
            yield t, frame, min(1.0, n / total) if total > 0 else 0.0
    finally:
        cap.release()
    if not n:
        raise ValueError(f"{path.name}: no frames could be read")
    if last is not None and n < total:
        raise ValueError(f"{path.name}: it ends before frame {last}")


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------
def _even(frame):
    """yuv420p needs even sizes: repeat the last row or column if needed."""
    h, w = frame.shape[:2]
    return cv2.copyMakeBorder(frame, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE) \
        if h % 2 or w % 2 else frame


def write(dst: Path, fmt: str, images, faststart=False):
    """
    Generator yielding the fraction done while it writes a video without sound in a format
    of constants.VIDEO_FORMATS. images gives (t_s, frame in BGR or None, fraction done);
    a time that is not after the one before is put just after it. faststart: the file can
    be played while it is still being received. dst appears only when complete;
    FileExistsError if it is there already, ValueError if it cannot be made.
    """
    if dst.exists():
        raise FileExistsError(f"{dst.name} already exists")
    _, encoder, options = C.VIDEO_FORMATS[fmt]
    # Ticks of the written times; MPEG-4 allows at most 65535 per second.
    tick = Fraction(1, 30000)
    tmp = dst.with_name(f"{dst.name}{C.PART_SUFFIX}")
    written, before = 0, None
    try:
        try:
            with av.open(str(tmp), "w", format="mp4",
                         options={"movflags": "+faststart"} if faststart else {}) as out:
                stream = None
                for t, frame, done in images:
                    if frame is None:
                        yield done
                        continue
                    frame = _even(frame)
                    if stream is None:
                        stream = out.add_stream(encoder, rate=round(C.VIDEO_FPS),
                                                options=dict(options))
                        stream.width, stream.height = frame.shape[1], frame.shape[0]
                        stream.pix_fmt = "yuv420p"
                        stream.codec_context.time_base = tick
                    at = round(t / tick)
                    before = at if before is None else max(at, before + 1)
                    image = av.VideoFrame.from_ndarray(frame, format="bgr24")
                    image.pts, image.time_base = before, tick
                    out.mux(stream.encode(image))
                    written += 1
                    yield done
                if stream is None:
                    raise ValueError(f"{dst.name}: there are no frames")
                out.mux(stream.encode())
            # Yields go on, so that it can be cancelled until the file appears.
            yield done
            found = 0
            with av.open(str(tmp)) as check:
                for _ in check.decode(video=0):
                    found += 1
                    if found % 30 == 0:
                        yield done
            yield done
        except av.FFmpegError as err:
            raise ValueError(f"{dst.name}: could not be written ({err})") from None
        if found != written:
            raise ValueError(f"{dst.name}: {found} of {written} frames were written")
        if dst.exists():
            raise FileExistsError(f"{dst.name} already exists")
        os.rename(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def convert(src: Path, dst: Path, fmt: str, draw=None, first=0, last=None):
    """
    Generator yielding the fraction done while it writes src to dst with write(), frame by
    frame at their own times. draw(n, frame) may change frame n in place; first, last as
    for frames.
    """
    def images():
        n = 0
        for t, frame, done in frames(src, first, last):
            if frame is not None:
                if draw is not None:
                    draw(n, frame)
                n += 1
            yield t, frame, done
    yield from write(dst, fmt, images())


def skeleton(csv_path: Path):
    """
    A draw function for convert: the skeleton of each frame, from the pose CSV of a
    take. OSError or ValueError if the file is missing or not in that layout.
    """
    results = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not set(C.POSE_CSV_HEADER[:3] + [
                f"{p}_{k}" for p in C.POINT_NAMES for k in ("x_norm", "y_norm", "score")
                ]) <= set(reader.fieldnames):
            raise ValueError(f"{csv_path.name}: not a pose CSV with the 18 points")
        try:
            for n, row in enumerate(reader):
                if int(row["frame"]) != n:
                    raise ValueError(f"frame {n} is missing")
                xy = np.array([[cell(row[f"{p}_{k}"]) for k in ("x_norm", "y_norm")]
                               for p in C.POINT_NAMES])
                score = np.nan_to_num([cell(row[f"{p}_score"]) for p in C.POINT_NAMES])
                results.append(PoseResult(None if np.isnan(xy).all() else xy, score))
        except (TypeError, ValueError) as err:
            raise ValueError(f"{csv_path.name}: {err}") from None

    def draw(n, frame):
        if n >= len(results):
            raise ValueError(f"{csv_path.name}: no row for frame {n}")
        draw_skeleton(frame, results[n], C.POINT_NAMES, C.POINT_EDGES)
    return draw
