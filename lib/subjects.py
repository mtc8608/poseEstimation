"""
lib/subjects.py

The individuals who are recorded. Each one has a folder in the recordings
folder, named by an ID that never changes (P001, P002, ...), holding their takes
and a subject.json with their demographics. The folders are the list of
individuals; there is no index file.

    parse, parse_all   check form or JSON values
    scan, load         read the individuals from disk
    create, save       write them
    save_model         writes a fitted kinematic model (lib.kinematics.fit)
    takes, take_files  an individual's recordings, and the files of one
    usable_model       the fitted model, or why it cannot be used
    person_folder      the individual's folder that a file is in
    model_sources      names of the takes the model was fitted from
    info, info_path    camera angle and source of a take, and the file they are in
    info_text          contents of that file
    import_time        when an outside video was made, as far as the file tells
    take_name, take_kind  name of a take, and the kind it says
    delete_files       deletes takes for good, only on the user's request

Lengths are in cm, joint centre to joint centre; mass in kg; left and right are
the person's own sides. Blank values are stored as null. Keys in subject.json
that are not in FIELDS are kept.

No user interface here; interface/subjects_tab.py is the form. Fixed values are in
constants.py.
"""

import json
import math
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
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

# Not a field of the person: the angle of an imported take.
HFOV = Field("camera_hfov_deg", "Field of view (°)", "float", *C.FOV_RANGE_DEG, required=True)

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


def take_files(subject: Subject, name: str) -> list[Path]:
    """The files of one take that exist, in the order to delete them."""
    # The raw file first: alone it would not be listed by takes.
    paths = [subject.folder / f"{name}{C.RAW_CSV_SUFFIX}"]
    if not f"{name}.csv".endswith(C.RAW_CSV_SUFFIX):    # that is another take's raw file
        paths.append(subject.folder / f"{name}.csv")
    paths.append(info_path(subject.folder, name))
    paths.append(subject.folder / f"{name}{C.VIDEO_EXT}")
    return [p for p in paths if p.is_file()]


def info_path(folder: Path, name: str) -> Path:
    return folder / f"{name}{C.INFO_SUFFIX}"


def info(folder: Path, name: str) -> dict:
    """
    What is stored about an imported take, {} if nothing is. OSError or ValueError
    if it cannot be read or the angle is not valid.
    """
    path = info_path(folder, name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        if data.get("camera_hfov_deg") is not None:
            data["camera_hfov_deg"] = parse(HFOV, data["camera_hfov_deg"])
    except FileNotFoundError:
        return {}
    except (ValueError, RecursionError) as err:
        raise ValueError(f"{path.name}: {err}") from None
    return data


def info_text(hfov_deg: float, source: Path) -> str:
    return json.dumps({"camera_hfov_deg": hfov_deg, "source_file": source.name},
                      indent=2, ensure_ascii=False) + "\n"


def import_time(path: Path) -> datetime:
    """The date and time in the file's name if it has them, else when it was modified."""
    part = "([0-9]{2})"
    found = re.search(f"([0-9]{{4}})-?{part}-?{part}[^0-9]{{0,4}}"
                      f"{part}[^0-9]?{part}[^0-9]?{part}", path.stem)
    if found:
        try:
            return datetime(*map(int, found.groups()))
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def take_name(kind: str, when: datetime) -> str:
    return f"{kind}_{when:%Y%m%d_%H%M%S}"


def take_kind(name: str) -> str | None:
    """Key of constants.TAKE_KINDS of a take's name, None if it is not such a name."""
    found = re.fullmatch(f"({'|'.join(C.TAKE_KINDS)})_[0-9]{{8}}_[0-9]{{6}}", name)
    return found[1] if found else None


def usable_model(subject: Subject | None, lengths) -> tuple[dict | None, str]:
    """
    The individual's kinematic model if its fit converged and it has these lengths;
    else None and the reason.
    """
    if subject is None:
        return None, "no individual selected"
    if subject.error:
        return None, f"{subject.id} unreadable"
    model = _model(subject.data)
    if not model:
        return None, f"{subject.id} has no fitted model"
    if model.get("converged") is not True:
        return None, f"{subject.id}: the fit did not converge"
    cm = model.get("lengths_cm")
    if not isinstance(cm, dict) or not all(
            isinstance(cm.get(k), (int, float)) and 0 < cm[k] < math.inf for k in lengths):
        return None, f"{subject.id}: the model's lengths are not usable"
    return model, ""


def person_folder(path: Path) -> Path | None:
    """The individual's folder a file is directly in, None if it is not in one."""
    folder = path.resolve().parent
    if folder.parent == C.RECORDINGS_DIR.resolve() and _ID.fullmatch(folder.name):
        return folder
    return None


def model_sources(subject: Subject) -> set[str]:
    """Names of the takes the individual's kinematic model was fitted from."""
    names = _model(subject.data).get("source_takes")
    return {n.removesuffix(C.RAW_CSV_SUFFIX).removesuffix(".csv")
            for n in (names if isinstance(names, list) else []) if isinstance(n, str)}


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


def length_key(length: str) -> str | None:
    """The field that holds a length of the kinematic model, None if there is none."""
    key = f"{length}_cm"
    return key if any(f.key == key for f in FIELDS) else None


def _model(data: dict) -> dict:
    """The kinematic_model block, {} if there is none or it is not an object."""
    model = data.get("kinematic_model")
    return model if isinstance(model, dict) else {}


def _filled(model: dict) -> list:
    """Fields an older version of save_model copied fitted lengths into."""
    filled = model.get("filled_fields")
    return filled if isinstance(filled, list) else []


def typed_lengths(data: dict) -> dict:
    """The lengths in a subject's data, by field, that were not put there by a fit."""
    model = _model(data)
    filled, lengths = _filled(model), model.get("lengths_cm")
    if not isinstance(lengths, dict):
        lengths = {}
    typed = {}
    for field in FIELDS:
        value = data.get(field.key)
        if field.key == "height_cm" or not field.key.endswith("_cm") or value is None:
            continue
        if field.key not in filled or value != lengths.get(field.key.removesuffix("_cm")):
            typed[field.key] = value
    return typed


def save_model(subject: Subject, model: dict) -> Subject:
    """
    Store a fitted model as the next version. The length fields hold typed values
    only: copies of a fit, which older versions put there, are cleared.
    ValueError or OSError, with the file untouched, as in save.
    """
    data = _read(subject.folder)
    typed = typed_lengths(data)
    old = _model(data)
    values = {f.key: None for f in FIELDS if f.key in _filled(old) and f.key not in typed}
    values["kinematic_model"] = {"version": old.get("version", 0) + 1, **model}
    return save(subject, values)


def save(subject: Subject, values: dict) -> Subject:
    """
    Store parsed values over those on disk, which are read again so that edits
    made by hand are kept. Fields in neither become null. ValueError or OSError, with the file untouched, if
    it cannot be read or written.
    """
    blank = {f.key: None for f in FIELDS}
    data = _read(subject.folder)
    model = _model(data)
    if _filled(model):      # a length stored here is typed, even if it equals the fit
        filled = [key for key in _filled(model) if key not in values]
        data["kinematic_model"] = {**model, "filled_fields": filled}
    _write(subject.folder, {**blank, **data, **values})
    return load(subject.folder)


def delete_files(paths: list[Path]):
    """Delete files of takes; they cannot be recovered. OSError at the first failure."""
    for path in paths:
        path.unlink(missing_ok=True)
