---
name: individuals-plan
description: "Approved design and implementation plan (2026-11-29): tabbed UI, one recordings/P### folder per individual with subject.json, Capture files takes under a chosen person"
metadata:
  type: project
---

# Individuals and Recordings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax. The user picks the method; spawn no agents unless they choose it.

**Goal:** Give each recorded person a folder and a JSON file, edited in a new Individuals tab, and save every take under the person chosen at Capture.

**Architecture:** `lib/subjects.py` (no Tk) owns fields, validation and files. `interface/subjects_tab.py` is the list/form and the Capture prompt. `interface/user_interface.py` puts the current screen in a Notebook tab and wires the two together.

**Tech stack:** Python 3.12 (project `.venv`), Tkinter/ttk, standard library. No new dependencies.

**Spec:** the Design section below, approved by the user 2026-11-29.

## Design (approved)

```
recordings/
  P001/  subject.json  pose_20261129_115727.csv + .mp4   (P001)
  P002/  subject.json  pose_20261129_121842.csv + .mp4   (P002)

[ Live ] [ Individuals ]
+------------------+------------------------------------------+
| P001  P001     |  form (read-only until Edit or Add new)  |
| P002  P002      |  takes list                              |
| [Add new]        |  error line       [Edit] [Save] [Cancel] |
+------------------+------------------------------------------+
```

- The folder scan is the list; there is no index file. IDs are automatic and never change. Names live only in the JSON.
- Why per-person data: keep takes apart, and later feed [[kinematic-model-proposal]].
- Selecting a person in the list makes them active. The Live tab shows the active person, read-only.
- Capture ALWAYS opens a prompt, active person preselected, with an Add new button asking for a name only. The countdown then starts and the take goes to that person's folder. The chosen person becomes active.
- Leaving Live stops a playing file and releases the camera. Returning opens the camera (live view).
- Tabs lock during the prompt, countdown, take, Load dialog and Settings.
- Leaving with unsaved edits (other person, other tab, closing the window) asks first.
- Lengths are joint centre to joint centre, because [[rom-anthropometry-references]] mixes endpoints.
- Load still opens at `recordings/`. The existing `FileClock` finds the CSV beside the video, so it needs no change.

**Approaches:** A, own typed field list in `lib/` (picked: headless, type and unit checks). B, extend `settings.Field` (mixes app config with people data). C, free-form key/value (no checks).

**Non-goals:** delete button, assigning loose files in the UI, command-line runner (deleted 2026-11-29), kinematic code, a committed test suite.

## Global Constraints

- Not a git repo: no commits. Before editing an existing file, copy it to `$S/bak/`, where `$S` is the session scratchpad.
- Tests are scratch scripts in `$S`, run from there with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/cabsman/Documents/projects/poseSandbox <project>/.venv/bin/python <script>`. They use a temp folder, never `recordings/`.
- Fixed values in `constants.py`; UI on one thread; button and tab state only in `_sync_*` methods; follow `.claude/rules/`.
- Units: cm and kg. Left/right are anatomical. Blank is `null`. Files are UTF-8, `ensure_ascii=False`, `indent=2`, written to a temp file then `os.replace`d.
- Never write over an unreadable `subject.json`. Keep unknown keys.
- Any step not pinned here: ask the user first.

## Review Focus

1. `subject.json` hand-edited while the form is open: keys added on disk survive Save (Task 1).
2. Corrupt JSON, or valid JSON that is not an object: listed with an error, other people still load, never overwritten (Task 1).
3. A person's folder disappears between prompt and take: status message, frame loop keeps running, folder not recreated (Task 3).
4. Answering "no" to discarding edits: the user stays on Individuals and the camera is not opened (Task 3).
5. Recordings folder changed in Settings: list reloads and a stale active person is dropped (Task 3).

---

### Task 1: Subject model

**Files:** Create `lib/subjects.py`. Modify `constants.py` (new region before "CSV layout"). Test `$S/test_subjects.py`.

**Interfaces (produces):**

```python
# constants.py
SUBJECT_FILE = "subject.json"
SUBJECT_ID_PREFIX = "P"
SUBJECT_ID_DIGITS = 3                  # minimum; P1000 follows P999
SUBJECT_SEX_CHOICES = ("female", "male", "other")
SUBJECT_HAND_CHOICES = ("left", "right", "both")
SUBJECT_HEIGHT_RANGE_CM = (30, 250)
SUBJECT_MASS_RANGE_KG = (1, 400)
SUBJECT_LENGTH_RANGE_CM = (2, 100)     # segments and widths

# lib/subjects.py
@dataclass(frozen=True)
class Field:  key: str; label: str; kind: str   # "text" "notes" "date" "choice" "float"
              lo: float = 0; hi: float = 0; choices: tuple = (); required: bool = False
FIELDS: list[Field]
@dataclass
class Subject: id: str; folder: Path; data: dict; error: str = ""
    label: str   # property: "P001  P001", "P003  (no data)", "P004  (unreadable)"
    ready: bool  # property: no error and a non-blank string name; Capture needs it
def parse(field, raw)                     # str|None|number -> value or None; ValueError
def parse_all(raw: dict) -> tuple[dict, dict]          # values, {key: error text}
def load(folder: Path) -> Subject
def scan(root: Path) -> list[Subject]                  # sorted by ID number
def next_id(root: Path) -> str
def create(root: Path, values: dict) -> Subject
def save(subject: Subject, values: dict) -> Subject
def takes(subject: Subject) -> list[str]
```

JSON keys, in order: `name` (required), `birth_date`, `sex`, `height_cm`, `mass_kg`, `dominant_hand`, `upper_arm_left_cm`, `upper_arm_right_cm`, `forearm_left_cm`, `forearm_right_cm`, `thigh_left_cm`, `thigh_right_cm`, `shank_left_cm`, `shank_right_cm`, `shoulder_width_cm`, `hip_width_cm`, `notes`. The ID is the folder name and is not stored.

Behaviour the signatures leave open:
- `scan` takes directories matching `^P\d+$` only; missing root gives `[]`. No JSON: `data={}`, no error, not ready.
- `save` re-reads the file and writes `{**disk, **values}`; a file that is now unreadable raises `ValueError`.
- `create` uses `mkdir(exist_ok=False)`; if writing fails it removes the new folder and re-raises. `next_id` is the highest existing number + 1, gaps not reused.
- `takes` returns sorted unique stems of `*.csv` and `*{C.VIDEO_EXT}`.
- `load` does not validate values: hand-edited bad values show in the form and fail on Save.

- [ ] **Step 1: Write the failing test** with these cases:

```python
root = Path(tempfile.mkdtemp()) / "rec"
assert scan(root) == [] and next_id(root) == "P001"
a = create(root, {"name": "Zoë", "height_cm": 180.0})
assert a.id == "P001" and a.label == "P001  Zoë" and a.ready
assert "Zoë" in (a.folder / "subject.json").read_text(encoding="utf-8")
assert set(a.data) == {f.key for f in FIELDS} and a.data["sex"] is None
(root / "P007").mkdir(); (root / "test").mkdir()
assert [s.id for s in scan(root)] == ["P001", "P007"] and next_id(root) == "P008"
assert scan(root)[1].label == "P007  (no data)" and not scan(root)[1].ready
# unknown keys, and a key added on disk after load (Review Focus 1)
p = a.folder / "subject.json"
p.write_text(json.dumps({**json.loads(p.read_text()), "vo2max": 51}))
assert save(a, {**a.data, "name": "Zo"}).data["vo2max"] == 51
# unreadable files (Review Focus 2)
for bad in ("{broken", "[1]"):
    p.write_text(bad)
    s = scan(root)[0]
    assert s.error and not s.ready and s.label == "P001  (unreadable)"
    with raises(ValueError): save(s, {"name": "x"})
    assert p.read_text() == bad
# parse: by = {f.key: f for f in FIELDS}
assert parse(by["height_cm"], " 180.5 ") == 180.5 and parse(by["height_cm"], "") is None
for k, v in [("height_cm", "1.80"), ("height_cm", "nan"), ("mass_kg", "abc"),
             ("birth_date", "2999-01-01"), ("birth_date", "01/02/1990"),
             ("sex", "x"), ("name", "  "), ("thigh_left_cm", "101")]:
    with raises(ValueError): parse(by[k], v)
assert parse(by["birth_date"], "1990-02-01") == "1990-02-01"
# takes: pose_a.csv, pose_a.mp4, pose_b.csv -> ["pose_a", "pose_b"]
```

(`raises` is a five-line local context manager.)

- [ ] **Step 2: Run it.** Expected: `ModuleNotFoundError: lib.subjects`.
- [ ] **Step 3: Add the constants and implement `lib/subjects.py`.** Reuse the error wording of `settings.parse` ("must be a number", "must be between 30 and 250").
- [ ] **Step 4: Run it.** Expected: exits 0.

### Task 2: Individuals tab and Capture prompt

**Files:** Create `interface/subjects_tab.py`. Test `$S/test_tab.py`.

**Interfaces:** Consumes Task 1. Produces:

```python
class SubjectsTab:
    frame: tk.Frame                      # added to the Notebook
    active: Subject | None
    def __init__(self, parent, on_active_changed): ...   # callback takes no arguments
    def reload(self): ...                # rescan C.RECORDINGS_DIR, keep active if still there
    def select(self, subject_id: str): ...
    def confirm_discard(self) -> bool: ...  # True if nothing unsaved, or the user agreed
    def add(self); def edit(self); def save(self); def cancel(self)
    # for tests: listbox, vars {key: StringVar}, notes (tk.Text), error (tk.Label)

class CapturePrompt:                     # modal Toplevel; blocks until closed
    def __init__(self, parent, subjects: list[Subject], active_id: str | None): ...
    result: Subject | None               # None = cancelled
    # for tests: win, listbox, name_var, start(), add(), cancel()
```

- Listbox uses `exportselection=False`. Form: Entry for text/date/float, readonly Combobox for choice with a leading blank, `tk.Text` for notes. Labels include the unit. `parse_all` runs on Save; bad fields get `interface.settings_window.ERROR_BG` and the first message goes to the error line, as in `SettingsWindow.save`.
- Nobody is active at launch. View mode is read-only. Edit is disabled with nobody selected or with `subject.error`, whose text then shows on the error line. Add new opens a blank form; Save creates and selects. Cancel restores. All states are set in one `_sync`.
- Dirty means the form differs from its values when editing began. Selecting another person while dirty calls `confirm_discard`; on "no" the old selection is restored.
- `OSError` or `ValueError` from files goes to the error line; the form stays open with its text.
- Prompt: buttons "Start", "Add new and start" (with a name entry), "Cancel". Start, or double-click, on someone not `ready` shows why and stays open. With an empty list Start is disabled.
- On a successful add the prompt calls `subjects.create` and returns that person.

- [ ] **Step 1: Write the failing test**: withdrawn root, `C.RECORDINGS_DIR` set to a temp folder, `interface.subjects_tab.messagebox.askyesno` replaced by a stub. Cases:
  - add with name "Ana": one list row "P001  Ana", `active.id == "P001"`, JSON on disk.
  - edit with height "1.80", save: error line starts "Height", file unchanged; then "180": saved as `180.0`.
  - add with blank name: error, no folder created.
  - dirty edit, select P002, stub returns False: active still P001 and the typed text still there; stub returns True: active P002.
  - corrupt P002 JSON, reload, select it: Edit disabled, error line non-empty, P001 still listed.
  - prompt driven by `root.after`: `start()` with P001 preselected gives P001; `name_var="Eva"` then `add()` creates and returns the next ID; `cancel()` gives None; not-ready person leaves the prompt open.
- [ ] **Step 2: Run it.** Expected: `ModuleNotFoundError: interface.subjects_tab`.
- [ ] **Step 3: Implement `interface/subjects_tab.py`.**
- [ ] **Step 4: Run it.** Expected: exits 0.

### Task 3: Notebook, camera handover and Capture routing

**Files:** Modify `interface/user_interface.py` (`PoseApp.__init__`, `_build_widgets`, `_sync_buttons`, `toggle_capture`, `start_capture`, `_settings_saved`, `_on_close`, module docstring). Test `$S/test_app.py`.

**Interfaces:** Consumes Tasks 1 and 2. Produces on `PoseApp`: `notebook`, `live` (Frame), `subjects_tab`, `rec_subject`, `closing`, `_on_tab_changed(event=None)`, `_active_changed()`.

- The current widgets get `self.live` as parent instead of `self.root`, layout otherwise unchanged. A read-only label beside the buttons shows `active.label` or "No individual selected".
- `_sync_buttons` also disables the Individuals tab (`notebook.tab(..., state=)`) during take, countdown, `dialog_open` and `settings_open`.
- `_on_tab_changed` compares with a tracked current tab and returns if equal. To Individuals: `close_source()`, status "Not recording", `reload()`. To Live: if `confirm_discard()` is False, reselect Individuals and stop; else drop the edits and `start_camera()`.
- `toggle_capture`: countdown running cancels as today. Otherwise set `dialog_open`, run `CapturePrompt` on a fresh scan, clear it in `finally`; return if `closing` or no result. Then `reload()`, `select(result.id)`, set `rec_subject`, open the camera if needed, start the countdown.
- `start_capture` writes to `rec_subject.folder` and no longer calls `mkdir`. `OSError` while opening: close what was opened, countdown cleared, message in `status_rec`, `_sync_buttons()`, frame loop continues.
- `_settings_saved` calls `reload()`. `_on_close` returns if `confirm_discard()` is False, else sets `closing` first.
- Known effect: returning to Live restarts the live plot, so a frozen take plot is cleared.

- [ ] **Step 1: Back up `interface/user_interface.py`, write the failing test**: replace `interface.user_interface.open_camera` (fake 640x480 noise camera counting opens and releases), `MediaPipePose` (stub returning `PoseResult()`; give it the attributes `_tick` reads) and `CapturePrompt` (stub with a settable result). Set `COUNTDOWN_S=0`, `CAPTURE_DURATION_S=0.5`, temp recordings folder. Pump with `root.update()`. Cases:
  - launch: two tabs, camera opened once, label "No individual selected".
  - select Individuals: camera released; back to Live: opened twice.
  - capture as P001: one `.csv` and one `.mp4` in `P001/`, none in the root, `active.id == "P001"`, tab enabled again after the take and disabled during it.
  - prompt result None: no countdown, no files.
  - remove P001's folder after the prompt (Review Focus 3): status message, folder absent, frame count still rising.
  - dirty edit, go to Live, answer no (Review Focus 4): still on Individuals, camera opens unchanged, text kept.
  - point `C.RECORDINGS_DIR` at an empty folder and call `_settings_saved(0)` (Review Focus 5): empty list, `active is None`.
  - play a small generated video, switch tab: file released; back: camera live.
- [ ] **Step 2: Run it.** Expected: fails on the missing `notebook`.
- [ ] **Step 3: Implement**, including the docstring sketch, controls and file list.
- [ ] **Step 4: Run all three scripts.** Expected: each exits 0.

### Task 4: Move the two takes and update the rules

**Files:** Move 4 files in `recordings/`. Modify `.claude/rules/recording-csv.md`, `.claude/rules/code-reuse.md`.

- [ ] **Step 1: Confirm the app is closed and list `recordings/`.** If any P### folder exists, or there is another loose take, stop and ask. Record `sha256sum` of the four files.
- [ ] **Step 2: Create P001 "P001" then P002 "P002"** with `subjects.create(C.RECORDINGS_DIR, {"name": ...})`; check the IDs.
- [ ] **Step 3: `mv -n`** `pose_20261129_115727.{csv,mp4}` to P001 and `pose_20261129_121842.{csv,mp4}` to P002. Compare hashes: all four equal. Root holds only P001 and P002.
- [ ] **Step 4: Update the rules.** recording-csv: takes go to `recordings/P###/`; `subject.json` is the one editable file there, written only by `lib/subjects.py`. code-reuse: individuals are `lib/subjects.py`, their UI `interface/subjects_tab.py`.
- [ ] **Step 5: Check with the user on the real camera**: launch, capture as a person, find the take in their folder, Load it, switch tabs. Report as unverified until they have.
