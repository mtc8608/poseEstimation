"""
lib/common/take_csv.py

The CSV files of a take:

    TakeWriter     writes the two CSVs of a take
    write_rows     appends one model's joints for one frame to the raw CSV
    write_pose_row appends the 18 points of one frame to the pose CSV
    raw_rows       the rows of a raw CSV
    cell           a number in one of its cells

All fixed values come from constants.py.
"""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import numpy as np

import constants as C

if TYPE_CHECKING:   # type hint only; keeps MediaPipe and LiteRT out of this import
    from lib.modeling.models import PoseResult


class TakeWriter:
    """The two CSVs of a take. mode is that of open(); OSError if one cannot be opened."""

    def __init__(self, pose_path, raw_path, mode: str):
        self._files = [open(pose_path, mode, newline="")]
        try:
            self._files.append(open(raw_path, mode, newline=""))
        except OSError:
            self.close()
            pose_path.unlink(missing_ok=True)
            raise
        self._pose, self._raw = map(csv.writer, self._files)
        self._pose.writerow(C.POSE_CSV_HEADER)
        self._raw.writerow(C.RAW_CSV_HEADER)

    def write(self, frame_idx, t_s, model_name, res: PoseResult, joint_names, w, h):
        """The rows of a frame, in both files."""
        write_pose_row(self._pose, frame_idx, t_s, model_name, res, w, h)
        if res.found:
            write_rows(self._raw, frame_idx, t_s, model_name, res.raw, joint_names, w, h)

    def close(self):
        """Close both files, whatever the first one does."""
        try:
            self._files[0].close()
        finally:
            self._files[-1].close()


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


def cell(text: str) -> float:
    return float(text) if text else np.nan


def raw_rows(path):
    """
    The rows of a raw CSV, read as they are asked for. At once ValueError if it is not
    one, OSError if it cannot be read.
    """
    file = open(path, newline="")
    reader = csv.DictReader(file)
    try:
        if reader.fieldnames != C.RAW_CSV_HEADER:
            raise ValueError(f"{path.name}: not a raw CSV of a take")
    except BaseException:
        file.close()
        raise

    def rows():
        with file:
            yield from reader
    return rows()
