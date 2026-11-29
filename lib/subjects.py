"""
lib/subjects.py

The individuals who are recorded. Each one has a folder in the recordings
folder, named by an ID that never changes (P001, P002, ...), holding their takes
and a subject.json with their demographics. The folders are the list of
individuals; there is no index file.

    parse, parse_all   check form or JSON values
    scan, load         read the individuals from disk
    create, save       write them
    takes              names of an individual's recordings

Lengths are in cm, joint centre to joint centre; mass in kg; left and right are
the person's own sides. Blank values are stored as null. Keys in subject.json
that are not in FIELDS are kept.

No user interface here; interface/subjects_tab.py is the form. Fixed values are in
constants.py.
"""

import json
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import constants as C


@dataclass(frozen=True)
class Field:
    key: str                 # name in subject.json
    label: str
    kind: str                # "text", "notes", "date", "choice" or "float"
    lo: float = 0
    hi: float = 0
    choices: tuple = ()
    required: bool = False


FIELDS = [
    Field("name", "Name", "text", required=True),
    Field("birth_date", "Birth date (YYYY-MM-DD)", "date"),
    Field("sex", "Sex", "choice", choices=C.SUBJECT_SEX_CHOICES),
    Field("height_cm", "Height (cm)", "float", *C.SUBJECT_HEIGHT_RANGE_CM),
    Field("mass_kg", "Mass (kg)", "float", *C.SUBJECT_MASS_RANGE_KG),
    Field("dominant_hand", "Dominant hand", "choice", choices=C.SUBJECT_HAND_CHOICES),
    *(Field(f"{part}_{side}_cm", f"{part.replace('_', ' ').capitalize()}, {side} (cm)",
            "float", *C.SUBJECT_LENGTH_RANGE_CM)
      for part in ("upper_arm", "forearm", "thigh", "shank") for side in ("left", "right")),
    Field("shoulder_width_cm", "Shoulder width (cm)", "float", *C.SUBJECT_LENGTH_RANGE_CM),
    Field("hip_width_cm", "Hip width (cm)", "float", *C.SUBJECT_LENGTH_RANGE_CM),
    Field("notes", "Notes", "notes"),
]

_ID = re.compile(re.escape(C.SUBJECT_ID_PREFIX) + r"([0-9]+)")


@dataclass
class Subject:
    id: str
    folder: Path
    data: dict         # contents of subject.json; {} when there is none
    error: str = ""    # why subject.json could not be read

    @property
    def _name(self) -> str:
        name = self.data.get("name")
        return name.strip() if isinstance(name, str) else ""

    @property
    def label(self) -> str:
        return f"{self.id}  {'(unreadable)' if self.error else self._name or '(no data)'}"

    @property
    def ready(self) -> bool:
        """Can be recorded: readable and named."""
        return not self.error and bool(self._name)


# ----------------------------------------------------------------------------
# Checking values
# ----------------------------------------------------------------------------
def parse(field: Field, raw):
    """Checked value of a form string or JSON value, None if blank; ValueError says what is wrong."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if field.required:
            raise ValueError("must not be empty")
        return None

    if field.kind == "float":
        # bool is an int in Python.
        if isinstance(raw, bool):
            raise ValueError("must be a number")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("must be a number") from None
        if not field.lo <= value <= field.hi:    # also rejects nan and inf
            raise ValueError(f"must be between {field.lo:g} and {field.hi:g}")
        return value

    if not isinstance(raw, str):
        raise ValueError("must be text")
    text = raw.strip()

    if field.kind == "date":
        try:
            # The pattern excludes the other ISO forms fromisoformat accepts.
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
                raise ValueError
            day = date.fromisoformat(text)
        except ValueError:
            raise ValueError("must be a date like 1990-12-31") from None
        if day > date.today():
            raise ValueError("must not be in the future")
    elif field.kind == "choice" and text not in field.choices:
        raise ValueError(f"must be one of {', '.join(field.choices)}")
    return text


def parse_all(raw: dict) -> tuple[dict, dict]:
    """Check every field of raw: (values, {key: what is wrong})."""
    values, errors = {}, {}
    for field in FIELDS:
        try:
            values[field.key] = parse(field, raw.get(field.key))
        except ValueError as err:
            errors[field.key] = str(err)
    return values, errors


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def _read(folder: Path) -> dict:
    """Contents of subject.json, {} if there is none; OSError or ValueError."""
    try:
        data = json.loads((folder / C.SUBJECT_FILE).read_text(encoding="utf-8"))
        # Broken \u escapes parse, but cannot be shown or written again.
        json.dumps(data, ensure_ascii=False).encode("utf-8")
    except FileNotFoundError:
        return {}
    except RecursionError:
        raise ValueError("nested too deeply") from None
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def load(folder: Path) -> Subject:
    """Values are not checked here, so a bad hand edit can be fixed in the form."""
    try:
        return Subject(folder.name, folder, _read(folder))
    except (OSError, ValueError) as err:
        return Subject(folder.name, folder, {}, f"{C.SUBJECT_FILE}: {err}")


def _numbered(root: Path) -> list[tuple[int, Path]]:
    """Individuals' folders in root with their number, in order."""
    if not root.is_dir():
        return []
    return sorted((int(m[1]), p) for p in root.iterdir()
                  if (m := _ID.fullmatch(p.name)) and p.is_dir())


def scan(root: Path) -> list[Subject]:
    return [load(folder) for _, folder in _numbered(root)]


def takes(subject: Subject) -> list[str]:
    """Names of the individual's recordings, without extension."""
    if not subject.folder.is_dir():
        return []
    return sorted({p.stem for p in subject.folder.iterdir()
                   if p.suffix in (".csv", C.VIDEO_EXT)
                   and not p.name.endswith(C.RAW_CSV_SUFFIX)})


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------
def _write(folder: Path, data: dict):
    # Write aside, then swap in, so a failed write cannot damage the old file.
    tmp = folder / f"{C.SUBJECT_FILE}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, folder / C.SUBJECT_FILE)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def next_id(root: Path) -> str:
    numbered = _numbered(root)
    number = numbered[-1][0] + 1 if numbered else 1
    return f"{C.SUBJECT_ID_PREFIX}{number:0{C.SUBJECT_ID_DIGITS}d}"


def create(root: Path, values: dict) -> Subject:
    """New individual with parsed values. OSError if it cannot be written."""
    folder = root / next_id(root)
    root.mkdir(parents=True, exist_ok=True)
    folder.mkdir()     # never an existing folder
    try:
        _write(folder, {f.key: values.get(f.key) for f in FIELDS})
    except OSError:
        folder.rmdir()
        raise
    return load(folder)


def save(subject: Subject, values: dict) -> Subject:
    """
    Store parsed values over those on disk, which are read again so that edits
    made by hand are kept. Fields in neither become null. ValueError or OSError, with the file untouched, if
    it cannot be read or written.
    """
    blank = {f.key: None for f in FIELDS}
    _write(subject.folder, {**blank, **_read(subject.folder), **values})
    return load(subject.folder)
