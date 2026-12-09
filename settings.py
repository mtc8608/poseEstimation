"""
settings.py

User-editable settings: which constants can be edited, how a value is checked,
and how the edits are stored.

constants.py holds the defaults. Edits are kept in settings.json next to this
file, holding only the values that differ from those defaults. The last line of
constants.py calls load(), which overlays the file on the constants. So this
module must never import constants; it works on the namespace it is handed.

interface/components/settings_window.py is the form; it calls parse(), current(), defaults() and save().

The file also holds the signals ticked for the trails and the table of Replay
(plot_signals(), save_plot_signals()), which are not in the form: signal id -> {"original": bool,
"corrected": bool, "colour": "#rrggbb"}. It also holds the ticks of what Replay writes on its video
(overlay(), save_overlay()): key -> bool. And the network tabs of the Train tab as last trained
(train_networks(), save_train_networks()): {"selected": kind, "tabs": {kind: {"net": {...},
"inputs": [...]}}}, checked by the Train tab (lib/learning/net_config.py). And the Predict card
of the Live tab (live_predict(), save_live_predict()): {"model": name, "tuned": bool,
"threshold": text, "hold": text, "every": text, "on": bool, "reps_method": key of
C.REPS_METHODS (the Reps card's), "reps_periodic": {field of lib.learning.reps.Periodic: text}
(its boxes)}, checked by those cards. And the Train tab's search boxes
(train_search(), save_train_search()): {"models": text, "gpu": text, "cpu": text}, checked by
that tab; an older "parallel" is its starting GPU value.

Values are handled as plain JSON types: numbers, booleans, "#rrggbb" for colours
and text for paths (relative to the project folder when inside it). _apply()
converts them to what the constants hold (BGR tuples, Path objects).
"""

import copy
import re
from dataclasses import dataclass
from pathlib import Path

from lib.common.values import parse_number, read_json, write_json

PROJECT_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = PROJECT_DIR / "settings.json"


@dataclass(frozen=True)
class Field:
    tab: str
    label: str
    const: str               # name in constants.py
    kind: str                # "int", "float", "bool", "colour", "file" or "folder"
    lo: float = 0
    hi: float = 0
    restart: bool = False    # only read at start-up: applies at next launch
    index: int | None = None # edits this element of a tuple constant
    shown: bool = True       # in the Settings window and Correction panel; False: set by radios on the tabs

    @property
    def key(self) -> str:
        """Name in settings.json."""
        return self.const if self.index is None else f"{self.const}.{self.index}"


# The tabs of the parameters of correcting poses (lib.modeling.kinematics.Correction), one per
# model: also the windows and buttons of Replay's Correction panel.
KINEMATIC_TAB, PHYSICAL_TAB = "Kinematic model", "Physical model"
CORRECTION_TABS = (KINEMATIC_TAB, PHYSICAL_TAB)

FIELDS = [
    Field("Paths", "MediaPipe model", "MEDIAPIPE_MODEL", "file", restart=True),
    Field("Paths", "MoveNet model", "MOVENET_MODEL", "file", restart=True),
    Field("Paths", "YOLO model", "YOLO_MODEL", "file", restart=True),
    Field("Paths", "Recordings folder", "RECORDINGS_DIR", "folder"),
    Field("Paths", "Exports folder", "EXPORTS_DIR", "folder"),

    Field("Camera", "Camera index (/dev/videoN)", "CAMERA_INDEX", "int", 0, 63, restart=True),
    Field("Camera", "Capture width (px)", "CAPTURE_WIDTH", "int", 16, 7680, restart=True),
    Field("Camera", "Capture height (px)", "CAPTURE_HEIGHT", "int", 16, 4320, restart=True),
    Field("Camera", "Hold frame rate (darker; from the next opening)", "CAMERA_HOLD_FPS", "bool"),
    Field("Camera", "Horizontal field of view (°)", "CAMERA_HFOV_DEG", "float", 10, 170),

    Field("Models", "MediaPipe detection confidence", "MP_MIN_DETECTION_CONFIDENCE", "float", 0, 1, restart=True),
    Field("Models", "MediaPipe presence confidence", "MP_MIN_PRESENCE_CONFIDENCE", "float", 0, 1, restart=True),
    Field("Models", "MediaPipe tracking confidence", "MP_MIN_TRACKING_CONFIDENCE", "float", 0, 1, restart=True),
    Field("Models", "MoveNet CPU threads", "MN_NUM_THREADS", "int", 1, 64, restart=True),
    Field("Models", "YOLO detection confidence", "YOLO_MIN_CONFIDENCE", "float", 0, 1, restart=True),

    Field("Thresholds", "Draw score threshold", "DRAW_SCORE_THRESHOLD", "float", 0, 1),
    Field("Thresholds", "Signal score threshold", "SIGNAL_SCORE_THRESHOLD", "float", 0, 1),
    Field("Thresholds", "Readout smoothing (EMA weight)", "EMA_ALPHA", "float", 0.01, 1, restart=True),
    Field("Thresholds", "Speed smoothing (EMA weight)", "SPEED_EMA_ALPHA", "float", 0.01, 1, restart=True),

    Field(KINEMATIC_TAB, "Whole take at once (Replay)", "CORRECT_WHOLE_TAKE", "bool"),
    Field(KINEMATIC_TAB, "Inertia", "INERTIA_ON", "bool"),
    Field(KINEMATIC_TAB, "Limbs: acceleration (°/s², less is steadier)", "INERTIA_SD_LIMBS", "float", 100, 1e6),
    Field(KINEMATIC_TAB, "Neck: acceleration (°/s²)", "INERTIA_SD_NECK", "float", 100, 1e6),
    Field(KINEMATIC_TAB, "Trunk: acceleration (°/s²)", "INERTIA_SD_TRUNK", "float", 100, 1e6),
    Field(KINEMATIC_TAB, "Body turn: acceleration (°/s²)", "INERTIA_SD_ROOT_ROT", "float", 100, 1e6),
    Field(KINEMATIC_TAB, "Body position: acceleration (m/s²)", "INERTIA_SD_ROOT_POS", "float", 0.1, 1000),
    Field(KINEMATIC_TAB, "Velocity kept (0 to 1)", "INERTIA_VELOCITY_KEEP", "float", 0, 1),
    Field(KINEMATIC_TAB, "Image points may be off by (px)", "IK_SD_PX", "float", 0.1, 100),
    Field(KINEMATIC_TAB, "Depth may be off by (m)", "IK_SD_DEPTH_M", "float", 0.005, 10),
    Field(KINEMATIC_TAB, "Hold parts at rest", "REST_ON", "bool"),
    Field(KINEMATIC_TAB, "At rest: image movement below (% of torso)", "REST_MOVE_PERCENT", "float", 0.1, 50),
    Field(KINEMATIC_TAB, "Smoothing (Replay)", "SMOOTH_ON", "bool"),
    Field(KINEMATIC_TAB, "Smoothing width (s)", "SMOOTH_SD_S", "float", 0.01, 2),
    Field(PHYSICAL_TAB, "Physical model (masses, gravity, floor)", "PHYSICAL_MODEL", "bool",
          shown=False),
    Field(PHYSICAL_TAB, "Physical: mass-weighted inertia", "PHYS_MASS_INERTIA", "bool"),
    Field(PHYSICAL_TAB, "Physical: judge foot contacts from MediaPipe points", "PHYS_CONTACTS_MEDIAPIPE", "bool"),
    Field(PHYSICAL_TAB, "Physical: feet on the floor within (m)", "PHYS_CONTACT_SD_M", "float", 0.001, 1),
    Field(PHYSICAL_TAB, "Physical: force from nowhere within (body weights, Replay)", "PHYS_FORCE_SD_BW", "float", 0.01, 100),
    Field(PHYSICAL_TAB, "Physical: balance margin kept above (m, Replay)", "PHYS_BALANCE_MARGIN_M", "float", -1, 1),
    Field(PHYSICAL_TAB, "Physical: balance margin within (m)", "PHYS_BALANCE_SD_M", "float", 0.001, 10),

    Field("Floor", "Foot on the floor: below (m)", "CONTACT_HEIGHT_M", "float", 0.001, 0.5),
    Field("Floor", "Foot on the floor: lowest foot below (m)", "CONTACT_LOWEST_M", "float", 0.001, 2),
    Field("Floor", "Foot on the floor: slower than (m/s)", "CONTACT_SPEED_M_S", "float", 0.01, 10),
    Field("Floor", "Frames to change contact", "CONTACT_HYSTERESIS_FRAMES", "int", 1, 30),
    Field("Floor", "Floor drawn with opacity (0 to 1)", "FLOOR_ALPHA", "float", 0, 1),
    Field("Floor", "Ground force arrow (m per body weight)", "GRF_ARROW_M_PER_BW", "float", 0.01, 10),

    Field("Fit", "Steps at most, per stage", "FIT_ITERATIONS", "int", 10, 5000),
    Field("Fit", "Starting poses: frames tried on each side", "FIT_START_FRAMES", "int", 0, 15),
    Field("Fit", "Starting poses: raised-arm poses per arm", "FIT_START_RAISED", "int", 0, 500),
    Field("Fit", "Processes", "FIT_PROCESSES", "int", 1, 64),
    Field("Fit", "Frames used per take", "FIT_FRAMES", "int", 2, 300),
    Field("Fit", "Image points may be off by (px)", "FIT_SD_PX", "float", 0.1, 100),
    Field("Fit", "Depth may be off by (m)", "FIT_SD_DEPTH_M", "float", 0.005, 10),
    Field("Fit", "Literature may be off by (share of body, extra)", "SD_ENDPOINT_RATIO", "float", 0, 0.5),
    Field("Fit", "Shoulder below the acromion by (share of body)", "ACROMION_OFFSET_RATIO", "float", 0, 0.1),
    Field("Fit", "Left and right may differ by (share of body)", "SD_LEFT_RIGHT_RATIO", "float", 0.0001, 0.5),
    Field("Fit", "Accept up to: average error (% of torso)", "FIT_MAX_RMS_PERCENT", "float", 0.1, 50),
    Field("Fit", "Accept up to: worst frame (% of torso)", "FIT_MAX_WORST_PERCENT", "float", 0.1, 100),

    Field("Capture", "Countdown (s)", "COUNTDOWN_S", "int", 0, 60),
    Field("Capture", "Take length (s)", "CAPTURE_DURATION_S", "float", 0.5, 3600),
    Field("Capture", "Red countdown at end (s)", "CAPTURE_HIGHLIGHT_S", "int", 0, 60),
    Field("Capture", "Nominal video fps", "VIDEO_FPS", "float", 1, 240),

    Field("Display", "Mirror live view", "UI_MIRROR", "bool"),
    Field("Display", "Frame interval (ms)", "UI_TICK_MS", "int", 1, 1000),
    Field("Display", "Widget padding (px)", "UI_PADDING", "int", 0, 50, restart=True),
    Field("Display", "Joint radius (px)", "JOINT_RADIUS_PX", "int", 1, 50),
    Field("Display", "Bone thickness (px)", "BONE_THICKNESS_PX", "int", 2, 30),
    Field("Display", "Overlay text height (px)", "FONT_HEIGHT_PX", "int", 6, 200),
    Field("Display", "Countdown digit scale", "COUNTDOWN_FONT_SCALE", "float", 0.5, 20),
    Field("Display", "Countdown digit thickness (px)", "COUNTDOWN_THICKNESS", "int", 1, 60),

    Field("Plots", "Time window (s)", "PLOT_WINDOW_S", "float", 1, 600),
    Field("Plots", "Redraw every N frames", "PLOT_REDRAW_EVERY", "int", 1, 1000),
    Field("Plots", "Width (in)", "PLOT_FIGSIZE_IN", "float", 4, 40, restart=True, index=0),
    Field("Plots", "Height (in)", "PLOT_FIGSIZE_IN", "float", 1, 20, restart=True, index=1),
    Field("Plots", "Resolution (dpi)", "PLOT_DPI", "int", 40, 300, restart=True),
    Field("Plots", "Results window text (pt)", "RESULTS_FONT_PT", "int", 4, 72),

    Field("Colours", "Left side", "COLOUR_LEFT", "colour", restart=True),
    Field("Colours", "Right side", "COLOUR_RIGHT", "colour", restart=True),
    Field("Colours", "Centre", "COLOUR_CENTRE", "colour"),
    Field("Colours", "Overlay text", "COLOUR_TEXT", "colour"),
    Field("Colours", "Overlay text background", "COLOUR_TEXT_BG", "colour"),
    Field("Colours", "Red countdown", "COLOUR_HIGHLIGHT", "colour"),
]

_namespace = {}   # globals of constants.py
_defaults = {}    # key -> value as written in constants.py
_current = {}     # key -> saved value (restart fields: what the next launch uses)
_plot_signals = {}    # the ticked signals, see plot_signals()
PLOT_SIGNALS_KEY = "plot_signals"    # their name in settings.json
_overlay = {}         # the ticks of Replay's overlays, see overlay()
OVERLAY_KEY = "replay_overlay"       # their name in settings.json
_train_networks = {}  # the Train tab's network tabs, see train_networks()
TRAIN_NETWORKS_KEY = "train_networks"    # their name in settings.json
_live_predict = {}    # the Live tab's Predict card, see live_predict()
LIVE_PREDICT_KEY = "live_predict"        # its name in settings.json
_train_search = {}    # the Train tab's search boxes, see train_search()
TRAIN_SEARCH_KEY = "train_search"        # their name in settings.json


def defaults() -> dict:
    return dict(_defaults)


def current() -> dict:
    return dict(_current)


def snapshot() -> dict:
    """The values in use now, to give to another process, which calls apply()."""
    return {f.key: _read(f) for f in FIELDS}


def apply(values: dict):
    """Use the values of a snapshot(); nothing is stored."""
    for f in FIELDS:
        _apply(f, values[f.key])


def path_text(path) -> str:
    """Path as stored: relative to the project folder when inside it."""
    path = Path(path)
    return str(path.relative_to(PROJECT_DIR) if path.is_relative_to(PROJECT_DIR) else path)


def parse(field: Field, raw):
    """Checked value of a form string or JSON value; ValueError says what is wrong."""
    if field.kind == "bool":
        if not isinstance(raw, bool):
            raise ValueError("must be true or false")
        return raw

    if field.kind in ("int", "float"):
        return parse_number(raw, field.lo, field.hi, whole=field.kind == "int")

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("must not be empty")
    text = raw.strip()

    if field.kind == "colour":
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", text):
            raise ValueError("must look like #rrggbb")
        return text.lower()

    path = PROJECT_DIR / Path(text).expanduser()
    if field.kind == "file" and not path.is_file():
        raise ValueError("file does not exist")
    if field.kind == "folder" and path.exists() and not path.is_dir():
        raise ValueError("is not a folder")
    return path_text(path)


def _read(field: Field):
    """The constant's value in the plain form used by the form and the file."""
    value = _namespace[field.const]
    if field.index is not None:
        value = value[field.index]
    if field.kind == "colour":
        b, g, r = value
        return f"#{r:02x}{g:02x}{b:02x}"
    if field.kind in ("file", "folder"):
        return path_text(value)
    return value


def _apply(field: Field, value):
    """Write a plain value into the constants."""
    if field.kind == "colour":
        value = tuple(int(value[i:i + 2], 16) for i in (5, 3, 1))   # BGR
    elif field.kind in ("file", "folder"):
        value = PROJECT_DIR / value
    if field.index is not None:
        items = list(_namespace[field.const])
        items[field.index] = value
        value = tuple(items)
    _namespace[field.const] = value


def load(namespace: dict):
    """Remember the defaults in namespace, then overlay settings.json on it."""
    global _namespace
    _namespace = namespace
    _defaults.clear()
    _defaults.update({f.key: _read(f) for f in FIELDS})
    _current.clear()
    _current.update(_defaults)
    _plot_signals.clear()
    _overlay.clear()
    _train_networks.clear()
    _live_predict.clear()
    _train_search.clear()

    try:
        stored = read_json(SETTINGS_FILE)
    except FileNotFoundError:
        return
    except (OSError, ValueError) as err:
        print(f"settings.json ignored: {err}")
        return

    by_key = {f.key: f for f in FIELDS}
    for key, raw in stored.items():
        if key == PLOT_SIGNALS_KEY:
            _load_plot_signals(raw)
            continue
        if key == OVERLAY_KEY:
            _load_overlay(raw)
            continue
        if key == TRAIN_NETWORKS_KEY:
            _load_train_networks(raw)
            continue
        if key == LIVE_PREDICT_KEY:
            if isinstance(raw, dict):     # the card checks the values
                _live_predict.update(raw)
            else:
                print(f"settings.json: {LIVE_PREDICT_KEY} ignored")
            continue
        if key == TRAIN_SEARCH_KEY:
            if isinstance(raw, dict):     # the tab checks the values
                _train_search.update(raw)
            else:
                print(f"settings.json: {TRAIN_SEARCH_KEY} ignored")
            continue
        if key not in by_key:
            print(f"settings.json: unknown setting {key} ignored")
            continue
        try:
            value = parse(by_key[key], raw)
        except ValueError as err:
            print(f"settings.json: {key} {err}; using the default")
            continue
        _current[key] = value
        _apply(by_key[key], value)


def _load_plot_signals(raw):
    """Keep the well-formed entries; the caller checks whether the ids exist."""
    if not isinstance(raw, dict):
        print(f"settings.json: {PLOT_SIGNALS_KEY} ignored")
        return
    for key, entry in raw.items():
        if (isinstance(entry, dict) and set(entry) == {"original", "corrected", "colour"}
                and isinstance(entry["original"], bool) and isinstance(entry["corrected"], bool)
                and (entry["original"] or entry["corrected"])
                and isinstance(entry["colour"], str)
                and re.fullmatch(r"#[0-9a-fA-F]{6}", entry["colour"])):
            _plot_signals[key] = dict(entry)
        else:
            print(f"settings.json: {PLOT_SIGNALS_KEY} entry {key} ignored")


def _load_overlay(raw):
    """Keep the boolean entries; the caller knows which keys exist."""
    if not isinstance(raw, dict):
        print(f"settings.json: {OVERLAY_KEY} ignored")
        return
    for key, value in raw.items():
        if isinstance(value, bool):
            _overlay[key] = value
        else:
            print(f"settings.json: {OVERLAY_KEY} entry {key} ignored")


def _load_train_networks(raw):
    """Keep it if it has the right shape; the Train tab checks the values."""
    if (isinstance(raw, dict) and isinstance(raw.get("selected"), str)
            and isinstance(raw.get("tabs"), dict)
            and all(isinstance(t, dict) and isinstance(t.get("net"), dict)
                    and isinstance(t.get("inputs"), list) for t in raw["tabs"].values())):
        _train_networks.update(copy.deepcopy(raw))
    else:
        print(f"settings.json: {TRAIN_NETWORKS_KEY} ignored")


def train_networks() -> dict:
    """The Train tab's network tabs as last trained, {} if never stored."""
    return copy.deepcopy(_train_networks)


def save_train_networks(value: dict):
    """
    Store the Train tab's network tabs, as save_overlay stores the overlays' ticks. OSError if
    it cannot be written, ValueError if what is there is not valid.
    """
    try:
        stored = read_json(SETTINGS_FILE)
    except FileNotFoundError:
        stored = {}
    except ValueError as err:
        raise ValueError(f"{SETTINGS_FILE.name} is not valid: {err}") from None
    _train_networks.clear()
    _train_networks.update(copy.deepcopy(value))
    _write(stored, _plot_signals)


def live_predict() -> dict:
    """The Live tab's Predict card as last stored, {} if never stored."""
    return dict(_live_predict)


def save_live_predict(value: dict):
    """
    Store the Live tab's Predict card, as save_overlay stores the overlays' ticks. OSError if
    it cannot be written, ValueError if what is there is not valid.
    """
    try:
        stored = read_json(SETTINGS_FILE)
    except FileNotFoundError:
        stored = {}
    except ValueError as err:
        raise ValueError(f"{SETTINGS_FILE.name} is not valid: {err}") from None
    _live_predict.clear()
    _live_predict.update(value)
    _write(stored, _plot_signals)


def train_search() -> dict:
    """The Train tab's search boxes as last stored, {} if never stored."""
    return dict(_train_search)


def save_train_search(value: dict):
    """
    Store the Train tab's search boxes, as save_live_predict stores the Predict card. OSError
    if it cannot be written, ValueError if what is there is not valid.
    """
    try:
        stored = read_json(SETTINGS_FILE)
    except FileNotFoundError:
        stored = {}
    except ValueError as err:
        raise ValueError(f"{SETTINGS_FILE.name} is not valid: {err}") from None
    _train_search.clear()
    _train_search.update(value)
    _write(stored, _plot_signals)


def overlay() -> dict:
    """The stored ticks of Replay's overlays, key -> bool; those never stored are missing."""
    return dict(_overlay)


def save_overlay(value: dict):
    """
    Store the ticks of Replay's overlays, as save_plot_signals stores the ticked signals.
    OSError if it cannot be written, ValueError if what is there is not valid.
    """
    try:
        stored = read_json(SETTINGS_FILE)
    except FileNotFoundError:
        stored = {}
    except ValueError as err:
        raise ValueError(f"{SETTINGS_FILE.name} is not valid: {err}") from None
    ticks = {key: bool(v) for key, v in value.items()}
    _write(stored, _plot_signals, ticks)
    _overlay.clear()
    _overlay.update(ticks)


def plot_signals() -> dict:
    """The ticked signals."""
    return {key: dict(entry) for key, entry in _plot_signals.items()}


def save_plot_signals(value: dict):
    """
    Store the ticked signals. The rest of the file stays as it is, also
    what load() could not use. OSError if it cannot be written, ValueError if what is
    there is not valid.
    """
    try:
        stored = read_json(SETTINGS_FILE)
    except FileNotFoundError:
        stored = {}
    except ValueError as err:
        raise ValueError(f"{SETTINGS_FILE.name} is not valid: {err}") from None
    entries = {key: dict(entry) for key, entry in value.items()}
    _write(stored, entries)
    _plot_signals.clear()
    _plot_signals.update(entries)


def _write(stored: dict, signals: dict, ticks: dict | None = None):
    """Replace settings.json by the stored values, the ticked signals, the overlays' ticks,
    the Train tab's network tabs and search boxes and Live's Predict card."""
    stored = {k: v for k, v in stored.items()
              if k not in (PLOT_SIGNALS_KEY, OVERLAY_KEY, TRAIN_NETWORKS_KEY, LIVE_PREDICT_KEY,
                           TRAIN_SEARCH_KEY)}
    if signals:
        stored[PLOT_SIGNALS_KEY] = signals
    ticks = _overlay if ticks is None else ticks
    if ticks:
        stored[OVERLAY_KEY] = dict(ticks)
    if _train_networks:
        stored[TRAIN_NETWORKS_KEY] = copy.deepcopy(_train_networks)
    if _live_predict:
        stored[LIVE_PREDICT_KEY] = dict(_live_predict)
    if _train_search:
        stored[TRAIN_SEARCH_KEY] = dict(_train_search)
    write_json(SETTINGS_FILE, stored, ensure_ascii=True)


def save(values: dict) -> int:
    """
    Store parsed values (one per field) and apply the live ones. Returns how
    many changed values wait for the next launch. OSError if it cannot write.
    """
    _write({k: v for k, v in values.items() if v != _defaults[k]}, _plot_signals)

    waiting = sum(f.restart and values[f.key] != _current[f.key] for f in FIELDS)
    _current.update(values)
    for f in FIELDS:
        if not f.restart:
            _apply(f, values[f.key])
    return waiting
