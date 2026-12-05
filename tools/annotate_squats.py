"""
tools/annotate_squats.py

Labels the reps of squat takes from the hip height of their CSV, as the Annotate tab would
store them: Squat > arm type > phase, with Nothing where no rep is. From the project folder:

    .venv/bin/python -m tools.annotate_squats P001 [take ...] [options]

    --check   score the detection against the takes that already have labels; nothing written
    --save    write the labels of the takes that have none yet

Without an option it only prints what it would write. Squat takes are those whose note
contains C.SQUAT_NOTE_MATCH, in the subject's folder only (not its subfolders). A take that
has labels is never overwritten.

A rep is a dip of the hips below the standing height. Its phases, as in the hand labels:

    Setup       standing before the descent (the gap since the last rep, at most
                C.SQUAT_SETUP_MAX_S; a longer one is Nothing but for its last C.SQUAT_SETUP_S)
    Eccentric   from the start of the descent to the lowest point
    Isometric   only if the hips stay at the bottom at least C.SQUAT_HOLD_MIN_S
    Concentric  from the lowest point (or the end of the hold) back to standing

Neighbouring segments share their boundary frame, as those made by hand do. The arm type of
each rep (ArmsStraight, ArmsCross, ArmsBar) is a guess from the wrists and elbows; KneesAppart
and KneesClosed are never guessed. Needs MediaPipe takes (world coordinates).
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

import constants as C
from lib.recordings import annotations


# ----------------------------------------------------------------------------
# Reading a take
# ----------------------------------------------------------------------------

def read_columns(path: Path) -> dict[str, np.ndarray]:
    """Every column of a take's wide CSV as floats; blank cells (not detected) are NaN."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    names = rows[0].keys() if rows else []
    out = {}
    for name in names:
        if name == "model":                    # the one text column
            continue
        out[name] = np.array([float(r[name]) if r[name] else np.nan for r in rows])
    return out


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN frames, so that smoothing and searches do not break."""
    good = ~np.isnan(x)
    if not good.any():
        return x
    idx = np.arange(len(x))
    return np.interp(idx, idx[good], x[good])


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average over `window` frames (odd), edges padded with their own value."""
    window = max(1, window | 1)
    pad = window // 2
    padded = np.pad(x, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def mid(cols, joint: str, axis: str) -> np.ndarray:
    """The mean of the left and right joint's coordinate, e.g. mid(cols, "hip", "y_norm")."""
    return (cols[f"left_{joint}_{axis}"] + cols[f"right_{joint}_{axis}"]) / 2


# ----------------------------------------------------------------------------
# Finding reps and their phases
# ----------------------------------------------------------------------------

def find_reps(hip_y: np.ndarray, torso: float, fps: float):
    """
    The reps in a hip height curve (normalised y, down positive): a list of
    (start, bottom_first, bottom_last, end) frames. bottom_first == bottom_last unless the
    bottom is held long enough to be Isometric.
    """
    # Bottoms are the peaks of the hip y (hips lowest) that stand out from their surroundings
    # by more than the minimum depth; the standing height drifts in long takes, so it is
    # taken locally, never over the whole take.
    bottoms, _ = find_peaks(hip_y, prominence=C.SQUAT_MIN_DEPTH * torso,
                            distance=max(1, round(C.SQUAT_MIN_GAP_S * fps)))
    n = len(hip_y)
    reps = []
    for i, bottom in enumerate(bottoms):
        # The standing points on each side: the highest hips (min y) before the previous
        # bottom and after the next one, or the take's ends.
        lo = bottoms[i - 1] if i > 0 else 0
        hi = bottoms[i + 1] if i + 1 < len(bottoms) else n - 1
        left = lo + int(np.argmin(hip_y[lo:bottom + 1]))
        right = bottom + int(np.argmin(hip_y[bottom:hi + 1]))
        # Walk out from the bottom until the hips are within the edge share of the depth of
        # their standing height on that side; never past that standing point.
        start = bottom
        edge = hip_y[left] + C.SQUAT_EDGE_FRACTION * (hip_y[bottom] - hip_y[left])
        while start > left and hip_y[start - 1] > edge:
            start -= 1
        end = bottom
        edge = hip_y[right] + C.SQUAT_EDGE_FRACTION * (hip_y[bottom] - hip_y[right])
        while end < right and hip_y[end + 1] > edge:
            end += 1
        # A held bottom: the frames around the lowest point within the hold band of it.
        depth = hip_y[bottom] - min(hip_y[left], hip_y[right])
        band = hip_y[bottom] - C.SQUAT_HOLD_BAND * depth
        b0 = b1 = bottom
        while b0 > start and hip_y[b0 - 1] >= band:
            b0 -= 1
        while b1 < end and hip_y[b1 + 1] >= band:
            b1 += 1
        if (b1 - b0) / fps < C.SQUAT_HOLD_MIN_S:
            b0 = b1 = bottom                    # not held: switch at the lowest point
        # Reps directly after one another share at most their boundary frame.
        if reps and start < reps[-1][3]:
            start = reps[-1][3]
        if start < b0 and b1 < end:
            reps.append((start, b0, b1, end))
    return reps


def arm_type(cols, first: int, last: int) -> str:
    """The guessed arm type of the frames first..last, from medians over them."""
    s = slice(first, last + 1)
    sh_y = mid(cols, "shoulder", "y_norm")[s]
    torso = mid(cols, "hip", "y_norm")[s] - sh_y
    shoulder_w = np.abs(cols["left_shoulder_x_norm"][s] - cols["right_shoulder_x_norm"][s])
    # Heights below the shoulders, in torso lengths (negative: above them).
    wrist_h = np.nanmedian((mid(cols, "wrist", "y_norm")[s] - sh_y) / torso)
    elbow_h = np.nanmedian((mid(cols, "elbow", "y_norm")[s] - sh_y) / torso)
    # Wrists' horizontal distance, in shoulder widths.
    wrist_w = np.nanmedian(np.abs(cols["left_wrist_x_norm"][s] - cols["right_wrist_x_norm"][s])
                           / shoulder_w)
    # Wrists' depth before the shoulders, world metres (negative: towards the camera).
    wrist_z = np.nanmedian(mid(cols, "wrist", "world_z_m")[s] - mid(cols, "shoulder", "world_z_m")[s])
    if wrist_z < C.SQUAT_STRAIGHT_WRIST_Z_M:
        return "ArmsStraight"
    if wrist_w > C.SQUAT_BAR_WRIST_WIDTH and wrist_h < C.SQUAT_BAR_WRIST_HEIGHT:
        return "ArmsBar"
    if elbow_h > C.SQUAT_CROSS_ELBOW_HEIGHT:
        return "ArmsCross"
    return "ArmsStraight"


def detect(csv_path: Path) -> tuple[int, list[annotations.Segment]]:
    """(frames, segments) of one take."""
    cols = read_columns(csv_path)
    t = cols["t_s"]
    n = len(t)
    fps = 1 / np.median(np.diff(t))
    hip_y = smooth(fill_gaps(mid(cols, "hip", "y_norm")), round(C.SQUAT_SMOOTH_S * fps))
    torso = np.nanmedian(mid(cols, "hip", "y_norm") - mid(cols, "shoulder", "y_norm"))
    reps = find_reps(hip_y, torso, fps)

    segments = []

    def add(first, last, labels):
        # A segment needs at least two frames (first < last), as annotations checks.
        # Plain ints: the frames come from numpy, which the JSON writer refuses.
        first, last = int(first), int(last)
        if last > first:
            segments.append(annotations.Segment(first, last, float(t[first]), float(t[last]),
                                                tuple(labels)))

    setup_max = round(C.SQUAT_SETUP_MAX_S * fps)
    setup_len = round(C.SQUAT_SETUP_S * fps)
    prev_end = 0
    for start, b0, b1, end in reps:
        kind = arm_type(cols, start, end)
        # The gap since the last rep: all Setup if short, else Nothing then a short Setup.
        setup_first = prev_end if start - prev_end <= setup_max else start - setup_len
        add(prev_end, setup_first, ["Nothing"])
        add(setup_first, start, ["Squat", kind, "Setup"])
        add(start, b0, ["Squat", kind, "Eccentric"])
        add(b0, b1, ["Squat", kind, "Isometric"])
        add(b1, end, ["Squat", kind, "Concentric"])
        prev_end = end
    # After the last rep: a short tail is the closing stance (Setup of no rep: Nothing).
    add(prev_end, n - 1, ["Nothing"])
    return n, segments


# ----------------------------------------------------------------------------
# Checking against hand labels
# ----------------------------------------------------------------------------

def frame_labels(n: int, segments) -> list[tuple]:
    """The label of each frame; at a shared boundary the later segment wins."""
    out = [("",)] * n
    for s in sorted(segments, key=lambda s: s.first):
        for k in range(s.first, min(s.last, n - 1) + 1):
            out[k] = s.labels
    return out


def check(csv_path: Path, video: Path):
    """Print how far the detection agrees with the hand labels of one take."""
    frames, hand = annotations.load(video)
    n, found = detect(csv_path)
    a, b = frame_labels(n, hand), frame_labels(n, found)
    phase = np.mean([x[-1] == y[-1] for x, y in zip(a, b)])
    squat = [(x, y) for x, y in zip(a, b) if len(x) == 3 and len(y) == 3]
    kind = np.mean([x[1] == y[1] for x, y in squat]) if squat else float("nan")
    reps_hand = sum(1 for s in hand if s.labels[-1] == "Eccentric")
    reps_found = sum(1 for s in found if s.labels[-1] == "Eccentric")
    print(f"{video.stem}: reps hand {reps_hand}, found {reps_found}; "
          f"phase agrees on {phase:.1%} of frames, arm type on {kind:.1%} of squat frames")
    confusion = Counter((x[1], y[1]) for x, y in squat if x[1] != y[1])
    for (h, d), count in confusion.most_common():
        print(f"    {count:5d} frames: hand {h}, found {d}")


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------

def squat_takes(folder: Path, names) -> list[Path]:
    """The squat takes' videos in a folder (not its subfolders), or those named."""
    videos = sorted(folder.glob("pose_*.mp4"))
    if names:
        return [v for v in videos if v.stem in names]
    return [v for v in videos if C.SQUAT_NOTE_MATCH in v.stem.lower()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("subject", help="the subject's folder in recordings, e.g. P001")
    parser.add_argument("takes", nargs="*", help="stems of the takes; all squat takes if none")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="score against existing labels")
    mode.add_argument("--save", action="store_true", help="write labels of unlabelled takes")
    args = parser.parse_args()

    folder = C.RECORDINGS_DIR / args.subject
    for video in squat_takes(folder, args.takes):
        csv_path = video.with_suffix(".csv")
        labelled = annotations.path_of(video).is_file()
        if args.check:
            if labelled:
                check(csv_path, video)
            continue
        if labelled:
            print(f"{video.stem}: has labels, left alone")
            continue
        frames, segments = detect(csv_path)
        kinds = Counter(s.labels[1] for s in segments if s.labels[-1] == "Eccentric")
        holds = sum(1 for s in segments if s.labels[-1] == "Isometric")
        print(f"{video.stem}: {sum(kinds.values())} reps {dict(kinds)}, {holds} held, "
              f"{sum(1 for s in segments if s.labels == ('Nothing',))} Nothing")
        if args.save:
            annotations.save(video, frames, segments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
