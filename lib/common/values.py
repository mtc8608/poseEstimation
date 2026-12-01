"""
lib/common/values.py

Checked values and the files that hold them:

    parse_number  a number of a form or a JSON file
    read_json     a JSON object from a file
    write_json    and into one

settings.py uses these while constants.py is being imported, so nothing here may import
constants.
"""

import json
import os
from pathlib import Path


def parse_number(raw, lo: float, hi: float, whole: bool = False):
    """Checked number of a form string or JSON value; ValueError says what is wrong."""
    number, what = (int, "a whole number") if whole else (float, "a number")
    # bool is an int in Python, and int(2.5) would silently truncate.
    if isinstance(raw, bool) or (whole and isinstance(raw, float)):
        raise ValueError(f"must be {what}")
    try:
        value = number(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"must be {what}") from None
    if not lo <= value <= hi:    # also rejects nan and inf
        raise ValueError(f"must be between {lo:g} and {hi:g}")
    return value


def read_json(path: Path) -> dict:
    """The object in a file; OSError, or ValueError if it is not one that can be used."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Broken \u escapes parse, but cannot be shown or written again.
        json.dumps(data, ensure_ascii=False).encode("utf-8")
    except RecursionError:
        raise ValueError("nested too deeply") from None
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def write_json(path: Path, data: dict, ensure_ascii: bool = False):
    """Replace a file. OSError if it cannot be written."""
    # Write aside, then swap in, so a failed write cannot damage the old file.
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=ensure_ascii) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
