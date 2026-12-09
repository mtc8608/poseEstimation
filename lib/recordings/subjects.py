"""
lib/recordings/subjects.py

The individuals who are recorded. Each one has a folder in the recordings
folder, named by an ID that never changes (P001, P002, ...), holding their takes
and a subject.json with their demographics. The folders are the list of
individuals; there is no index file.

    parse              checks form or JSON values
    scan, load         read the individuals from disk
    create, save       write them
    save_model         writes a fitted kinematic model (lib.modeling.kinematics.fit)
    takes, take_files  an individual's recordings, and the files of one
    fit_problem        why a fitted model is not accepted
    usable_model       the fitted model, or why it cannot be used
    person_folder      the individual's folder that a file is in
    model_sources      names of the takes the model was fitted from
    info, info_path    camera angle and source of a take, and the file they are in
    info_text          contents of that file
    save_note          the note of a take, in that file
    read_floor, save_floor   the floor of a take, in <stem>_floor.json
    take_name          a name for a new take, from its kind and note
    take_kind          the kind that a take's name says
    rename_take        gives a take the name of its new note
    delete_files       deletes takes for good, only on the user's request

Lengths are in cm, joint centre to joint centre; mass in kg; left and right are
the person's own sides. Blank values are stored as null. Keys in subject.json
that are not in FIELDS are kept.

No user interface here; interface/tabs/subjects_tab.py is the form. Fixed values are in
constants.py.
"""

import json
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import constants as C
from lib.common.values import parse_number, read_json, write_json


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
        return parse_number(raw, field.lo, field.hi)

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


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def _read(folder: Path) -> dict:
    """Contents of subject.json, {} if there is none; OSError or ValueError."""
    try:
        return read_json(folder / C.SUBJECT_FILE)
    except FileNotFoundError:
        return {}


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
    paths.append(subject.folder / f"{name}{C.ANNOTATION_SUFFIX}")     # its labelled segments
    paths.append(subject.folder / f"{name}{C.PREDICTED_SUFFIX}")      # its labels made live
    paths.append(floor_path(subject.folder, name))                     # its floor
    paths.append(subject.folder / f"{name}{C.VIDEO_EXT}")
    return [p for p in paths if p.is_file()]


def info_path(folder: Path, name: str) -> Path:
    return folder / f"{name}{C.INFO_SUFFIX}"


def floor_path(folder: Path, name: str) -> Path:
    return folder / f"{name}{C.FLOOR_SUFFIX}"


def read_floor(folder: Path, name: str) -> dict | None:
    """The floor saved for a take (lib.modeling.dynamics.Floor.to_dict's form), None if
    there is none. ValueError or OSError if it cannot be read."""
    path = floor_path(folder, name)
    try:
        data = read_json(path)
    except FileNotFoundError:
        return None
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: not a floor")
    return data


def save_floor(folder: Path, name: str, floor: dict):
    """Store the floor of a take, over the one there was. OSError if it cannot be written."""
    write_json(floor_path(folder, name), floor)


def info(folder: Path, name: str) -> dict:
    """
    What is stored about an imported take, {} if nothing is. OSError or ValueError
    if it cannot be read or the angle is not valid.
    """
    path = info_path(folder, name)
    try:
        data = read_json(path)
        if data.get("camera_hfov_deg") is not None:
            data["camera_hfov_deg"] = parse(HFOV, data["camera_hfov_deg"])
    except FileNotFoundError:
        return {}
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None
    return data


def info_text(hfov_deg: float, source: Path, extra: dict) -> str:
    return json.dumps({"camera_hfov_deg": hfov_deg, "source_file": source.name, **extra},
                      indent=2, ensure_ascii=False) + "\n"


def save_note(subject: Subject, name: str, note: str):
    """
    Store the note of a take, blank for none; whatever else its info file holds is kept.
    ValueError or OSError, with the file untouched, if it cannot be read or written.
    """
    path = info_path(subject.folder, name)
    try:
        data = read_json(path)
    except FileNotFoundError:
        data = {}
        if not note:
            return
    except ValueError as err:
        raise ValueError(f"{path.name}: {err}") from None
    data.pop("note", None)
    write_json(path, {**data, "note": note} if note else data)


def _name_note(note: str) -> str:
    """A note as it is in a name: its letters and digits, each word capitalised."""
    words = re.findall(r"[^\W_]+", note)
    return "".join(w[0].upper() + w[1:] for w in words)[:C.NOTE_NAME_CHARS] or C.NO_NOTE_NAME


def take_name(folder: Path, kind: str, note: str = "") -> str:
    """The name of the next take in folder of that kind and note; numbers start at 1."""
    start = f"{kind}_{_name_note(note)}_"
    ends = "|".join(map(re.escape, (C.RAW_CSV_SUFFIX, C.INFO_SUFFIX, ".csv", C.VIDEO_EXT,
                                         C.ANNOTATION_SUFFIX)))
    found = (re.fullmatch(f"{re.escape(start)}([0-9]+)(?:{ends})", p.name)
             for p in folder.iterdir())
    number = max((int(m[1]) for m in found if m), default=0) + 1
    return f"{start}{number:0{C.TAKE_NUMBER_DIGITS}d}"


def take_kind(name: str) -> str | None:
    """
    Key of constants.TAKE_KINDS of a take's name, None if it is not such a name. Older
    names, with the date and time instead of note and number, also count.
    """
    found = re.fullmatch(f"({'|'.join(C.TAKE_KINDS)})_[^\\W_]+_"
                         f"[0-9]{{{C.TAKE_NUMBER_DIGITS},}}", name)
    return found[1] if found else None


def rename_take(subject: Subject, name: str, note: str) -> str:
    """
    Give a take's files the name of a note; returns the name, the same one if it is that
    note's already or not a take's name. A model fitted from the take then names it so.
    ValueError or OSError, with the old name kept, if a file cannot be changed.
    """
    kind = take_kind(name)
    if kind is None or name.rpartition("_")[0] == f"{kind}_{_name_note(note)}":
        return name
    new = take_name(subject.folder, kind, note)
    data = _read(subject.folder)
    moved = []
    try:
        for path in take_files(subject, name):
            target = path.with_name(new + path.name.removeprefix(name))
            path.rename(target)
            moved.append((path, target))
        if name in model_sources(Subject(subject.id, subject.folder, data)):
            model = _model(data)
            sources = [new + n.removeprefix(name)
                       if n in (name, f"{name}.csv", f"{name}{C.RAW_CSV_SUFFIX}") else n
                       for n in model["source_takes"]]
            write_json(subject.folder / C.SUBJECT_FILE,
                       {**data, "kinematic_model": {**model, "source_takes": sources}})
    except OSError:
        for path, target in moved:
            target.rename(path)
        raise
    return new


def fit_problem(model: dict) -> str:
    """
    Why a kinematic_model block is not accepted, "" if it is: its fit must not have stalled,
    and must say that it is close enough to the video.
    """
    if model.get("stalled") is True:
        return "the fit stalled: the body lengths could not be improved"
    rms, worst = model.get("rms_percent"), model.get("worst_percent")
    if not all(isinstance(v, (int, float)) for v in (rms, worst)):
        return "the fit does not say how close it is to the video"
    if rms <= C.FIT_MAX_RMS_PERCENT and worst <= C.FIT_MAX_WORST_PERCENT:
        return ""
    return f"the fit misses the video by {rms:.1f}% (worst frame {worst:.1f}%)"


def usable_model(subject: Subject | None, lengths) -> tuple[dict | None, str]:
    """
    The individual's kinematic model if its fit is accepted and it has these lengths;
    else None and the reason.
    """
    if subject is None:
        return None, "no individual selected"
    if subject.error:
        return None, f"{subject.id} unreadable"
    model = _model(subject.data)
    if not model:
        return None, f"{subject.id} has no fitted model"
    problem = fit_problem(model)
    if problem:
        return None, f"{subject.id}: {problem}"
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
        write_json(folder / C.SUBJECT_FILE, {f.key: values.get(f.key) for f in FIELDS})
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


def typed_lengths(data: dict) -> dict:
    """The tape measurements in a subject's data, by field."""
    return {f.key: data[f.key] for f in FIELDS
            if f.key.endswith("_cm") and f.key != "height_cm" and data.get(f.key) is not None}


def save_model(subject: Subject, model: dict) -> Subject:
    """
    Store a fitted model as the next version. The length fields, which are the tape
    measurements, stay. ValueError or OSError, with the file untouched, as in save.
    """
    version = _model(_read(subject.folder)).get("version", 0) + 1
    return save(subject, {"kinematic_model": {"version": version, **model}})


def save(subject: Subject, values: dict) -> Subject:
    """
    Store parsed values over those on disk, which are read again so that edits
    made by hand are kept. Fields in neither become null. ValueError or OSError, with the file untouched, if
    it cannot be read or written.
    """
    blank = {f.key: None for f in FIELDS}
    write_json(subject.folder / C.SUBJECT_FILE, {**blank, **_read(subject.folder), **values})
    return load(subject.folder)


def delete_files(paths: list[Path]):
    """Delete files of takes; they cannot be recovered. OSError at the first failure."""
    for path in paths:
        path.unlink(missing_ok=True)
