"""
lib/ui/layouts.py

What the plots window shows, as the user arranged it:

    Curve       what is drawn against what
    Plot        curves in some cells of the grid
    Layout      a grid of plots
    Layouts     all of them by name, and the one shown
    versions    the poses a curve is drawn of
    squat       the layout of the legs, there at the first start
    arms        the layout of the arms (curl, pull-down), added once to every file
    load, save  the file that holds them (constants.PLOTS_FILE)

These objects never change; the methods give changed copies. ValueError says why a change
is not possible. No user interface here.
"""

import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import constants as C
from lib.common.values import parse_number, read_json, write_json
from lib.ui import plot_style
from lib.ui.signals import SIGNALS

TIME = "t"      # x of a curve over time
VERSIONS = ("original", "corrected", "both")
AXES = ("left", "right")


@dataclass(frozen=True)
class Curve:
    x: str           # TIME or a signal id
    y: str           # a signal id
    version: str     # one of VERSIONS
    axis: str        # one of AXES: the y axis
    colour: str      # "#rrggbb"


def versions(curve: Curve) -> tuple:
    """The poses a curve is drawn of; the body model's joint angles have no original."""
    wanted = ("original", "corrected") if curve.version == "both" else (curve.version,)
    if all(SIGNALS[key].has_original for key in (curve.x, curve.y) if key != TIME):
        return wanted
    return tuple(v for v in wanted if v == "corrected")


@dataclass(frozen=True)
class Plot:
    row: int         # of the top left cell, from 1
    column: int
    width: int       # in cells
    height: int
    title: str
    legend: bool
    curves: tuple

    @property
    def over_time(self) -> bool:
        return all(curve.x == TIME for curve in self.curves)

    def cells(self) -> set:
        return {(r, c) for r in range(self.row, self.row + self.height)
                for c in range(self.column, self.column + self.width)}


@dataclass(frozen=True)
class Layout:
    rows: int
    columns: int
    plots: tuple
    skipped: tuple = ()      # entries of the file that cannot be used, kept for saving

    def at(self, row: int, column: int) -> Plot | None:
        return next((p for p in self.plots if (row, column) in p.cells()), None)

    def free_cells(self) -> list:
        return [(r, c) for r in range(1, self.rows + 1) for c in range(1, self.columns + 1)
                if self.at(r, c) is None]

    def put(self, plot: Plot, old: Plot | None = None) -> "Layout":
        """With the plot, instead of the old one."""
        others = tuple(p for p in self.plots if p is not old)
        if min(plot.row, plot.column, plot.width, plot.height) < 1:
            raise ValueError("Width and height must be at least 1")
        if not self._holds(plot, self.rows, self.columns):
            raise ValueError("It does not fit in the grid")
        # Corners, not cells: a file could ask for millions of those.
        if any(plot.row < p.row + p.height and p.row < plot.row + plot.height
               and plot.column < p.column + p.width and p.column < plot.column + plot.width
               for p in others):
            raise ValueError("Another plot is in the way")
        if not plot.curves:
            raise ValueError("Add a curve")
        if not plot.over_time and any(c.x == TIME for c in plot.curves):
            raise ValueError("Curves over time and against a signal cannot share a plot")
        return replace(self, plots=(*others, plot))

    def without(self, plot: Plot) -> "Layout":
        return replace(self, plots=tuple(p for p in self.plots if p is not plot))

    @staticmethod
    def _holds(plot, rows, columns) -> bool:
        return (plot.row + plot.height - 1 <= rows
                and plot.column + plot.width - 1 <= columns)

    def lost(self, rows: int, columns: int) -> tuple:
        """The plots that a grid of this size does not hold."""
        return tuple(p for p in self.plots if not self._holds(p, rows, columns))

    def resized(self, rows: int, columns: int) -> "Layout":
        """Without the plots that are lost."""
        if min(rows, columns) < 1:
            raise ValueError("A row and a column must stay")
        lost = self.lost(rows, columns)
        return replace(self, rows=rows, columns=columns,
                       plots=tuple(p for p in self.plots if p not in lost))


@dataclass(frozen=True)
class Layouts:
    current: str             # name of the one shown
    layouts: dict            # name -> Layout, at least one
    skipped: tuple = ()      # (name, entry) of the file that cannot be used
    broken: str = ""         # why the file cannot be used: it is not written then
    style: plot_style.Style = field(default_factory=plot_style.Style)    # of all plots
    seeded: tuple = ()       # names of the built-in layouts the file has had once
    new_built_in: tuple = ()     # built-in layouts added at loading: the file needs saving

    @property
    def shown(self) -> Layout:
        return self.layouts[self.current]

    def _name(self, name: str, old: str | None = None) -> str:
        name = name.strip()
        if not name or not name.isprintable():
            raise ValueError("Type a name")
        if len(name) > C.LAYOUT_NAME_MAX:
            raise ValueError(f"The name is longer than {C.LAYOUT_NAME_MAX} letters")
        if name != old and (name in self.layouts or name in dict(self.skipped)):
            raise ValueError(f"There is a layout {name} already")
        return name

    def changed(self, layout: Layout) -> "Layouts":
        """With another layout in place of the one shown."""
        return replace(self, layouts={**self.layouts, self.current: layout})

    def choose(self, name: str) -> "Layouts":
        return replace(self, current=name)

    def added(self, name: str, layout: Layout) -> "Layouts":
        """With one more, which is shown."""
        name = self._name(name)
        return replace(self, current=name, layouts={**self.layouts, name: layout})

    def renamed(self, old: str, new: str) -> "Layouts":
        new = self._name(new, old)
        return replace(self, current=new if self.current == old else self.current,
                       layouts={new if n == old else n: v for n, v in self.layouts.items()})

    def removed(self, name: str) -> "Layouts":
        left = {n: v for n, v in self.layouts.items() if n != name}
        if not left:
            raise ValueError("The last layout must stay")
        return replace(self, layouts=left,
                       current=self.current if self.current in left else next(iter(left)))


# ----------------------------------------------------------------------------
# The first layout
# ----------------------------------------------------------------------------
def squat() -> Layout:
    """
    Joint angles, depth, coordination, symmetry, knee tracking and tempo of a squat.
    Depth: y is down from the mid-hip, so at 0 the knee is level with the hips.
    """
    blue, orange, green, red = C.PLOT_PALETTE[:4]

    def over_time(*names):
        colours = iter((blue, orange, green, red))
        return tuple(Curve(TIME, f"{side}_{name}", "both", "left", next(colours))
                     for name in names for side in ("left", "right"))

    def against_knee(name):
        return tuple(Curve(f"{side}_knee.angle", f"{side}_{name}", "both", "left", colour)
                     for side, colour in (("left", blue), ("right", orange)))

    plots = (
        ("Knee angles", over_time("knee.angle")),
        ("Hip angles", over_time("hip.angle")),
        ("Ankle angles", over_time("ankle.angle")),
        ("Depth", over_time("knee.y")),
        ("Hip against knee", against_knee("hip.angle")),
        ("Ankle against knee", against_knee("ankle.angle")),
        ("Left against right knee",
         (Curve("right_knee.angle", "left_knee.angle", "both", "left", blue),)),
        ("Knees and ankles sideways", over_time("knee.x", "ankle.x")),
        ("Tempo", over_time("ankle.speed")))
    return Layout(3, 3, tuple(Plot(k // 3 + 1, k % 3 + 1, 1, 1, title, False, curves)
                              for k, (title, curves) in enumerate(plots)))


def arms() -> Layout:
    """
    Elbow and shoulder angles, hand height, shoulder against elbow, symmetry, elbow drift,
    trunk swing, shoulder shrug and tempo of a curl or a pull-down. A strict curl keeps the
    shoulder angle and the trunk still; a pull-down moves the shoulder with the elbow. The
    trunk swing is the body model's, so it has no original.
    """
    blue, orange, green, red = C.PLOT_PALETTE[:4]

    def over_time(*names, version="both"):
        colours = iter((blue, orange, green, red))
        return tuple(Curve(TIME, f"{side}_{name}", version, "left", next(colours))
                     for name in names for side in ("left", "right"))

    plots = (
        ("Elbow angles", over_time("elbow.angle")),
        ("Shoulder angles", over_time("shoulder.angle")),
        ("Hand height", over_time("wrist.y")),
        ("Shoulder against elbow",
         tuple(Curve(f"{side}_elbow.angle", f"{side}_shoulder.angle", "both", "left", colour)
               for side, colour in (("left", blue), ("right", orange)))),
        ("Left against right elbow",
         (Curve("right_elbow.angle", "left_elbow.angle", "both", "left", blue),)),
        ("Elbow drift", over_time("elbow.z", "elbow.x")),
        ("Trunk swing",
         tuple(Curve(TIME, f"q_trunk_swing_{axis}_deg", "corrected", "left", colour)
               for axis, colour in (("x", blue), ("y", orange)))),
        ("Shoulder shrug", over_time("shoulder.y")),
        ("Tempo", over_time("wrist.speed")))
    return Layout(3, 3, tuple(Plot(k // 3 + 1, k % 3 + 1, 1, 1, title, False, curves)
                              for k, (title, curves) in enumerate(plots)))


# Built-in layouts by name: each is added once to a file that has not had it.
BUILT_IN = {"Squat": squat, "Arms": arms}


# ----------------------------------------------------------------------------
# The file
# ----------------------------------------------------------------------------
def _whole(entry, key) -> int:
    # What a screen can never hold is as wrong as a text.
    try:
        return parse_number(entry[key], 1, C.LAYOUT_CELLS_MAX, whole=True)
    except ValueError as err:
        raise ValueError(f"{key} {err}") from None


def _record(entry, keys, what):
    if not isinstance(entry, dict) or set(entry) != set(keys):
        raise ValueError(f"{what} must have {', '.join(keys)}")


def _curve(entry) -> Curve:
    _record(entry, ("x", "y", "version", "axis", "colour"), "a curve")
    if not all(isinstance(value, str) for value in entry.values()):
        raise ValueError("a curve must have texts")
    curve = Curve(**entry)
    for key in (curve.y, *(() if curve.x == TIME else (curve.x,))):
        if key not in SIGNALS:
            raise ValueError(f"there is no signal {key}")
    if curve.version not in VERSIONS or curve.axis not in AXES:
        raise ValueError(f"{curve.version} or {curve.axis} is not known")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", curve.colour):
        raise ValueError(f"{curve.colour} is not a colour")
    return curve


def _plot(entry) -> Plot:
    _record(entry, ("row", "column", "width", "height", "title", "legend", "curves"), "a plot")
    if not (isinstance(entry["title"], str) and isinstance(entry["legend"], bool)
            and isinstance(entry["curves"], list)):
        raise ValueError("title, legend or curves are of the wrong kind")
    return Plot(*(_whole(entry, key) for key in ("row", "column", "width", "height")),
                entry["title"], entry["legend"], tuple(_curve(c) for c in entry["curves"]))


def _layout(name, entry, problems) -> Layout:
    _record(entry, ("rows", "columns", "plots"), "a layout")
    if not isinstance(entry["plots"], list):
        raise ValueError("plots must be a list")
    layout = Layout(_whole(entry, "rows"), _whole(entry, "columns"), ())
    skipped = []
    for k, raw in enumerate(entry["plots"], start=1):
        try:
            layout = layout.put(_plot(raw))
        except ValueError as err:
            skipped.append(raw)
            problems.append(f"plot {k} of {name} left out: {err}")
    return replace(layout, skipped=tuple(skipped))


def load(path: Path):
    """
    (Layouts, problems as texts) of a file; the built-in layouts if there is none. What
    cannot be used is kept in skipped. A file without a style is from before the legends
    could be shown by a button: they are hidden. A built-in layout the file has never had
    is added (Layouts.new_built_in), one it had and lost stays gone; a file without
    "seeded" had only Squat.
    """
    first = Layouts("Squat", {name: make() for name, make in BUILT_IN.items()},
                    seeded=tuple(BUILT_IN))
    try:
        stored = read_json(path)
        if not isinstance(stored.get("layouts"), dict) or not stored["layouts"]:
            raise ValueError("no layouts in it")
    except FileNotFoundError:
        return first, []
    except (OSError, ValueError) as err:
        text = f"{path.name} cannot be used, so plots are not saved: {err}"
        return replace(first, broken=text), [text]
    found, skipped, problems = {}, [], []
    for name, entry in stored["layouts"].items():
        try:
            found[name] = _layout(name, entry, problems)
        except ValueError as err:
            skipped.append((name, entry))
            problems.append(f"layout {name} left out: {err}")
    if not found:
        name = "Squat"
        while name in stored["layouts"]:
            name += " (new)"
        found[name] = squat()
    if "style" in stored:
        style, wrong = plot_style.load(stored["style"])
        problems += wrong
    else:
        style = plot_style.Style()
        found = {name: replace(layout, plots=tuple(replace(p, legend=False)
                                                   for p in layout.plots))
                 for name, layout in found.items()}
    seeded = stored.get("seeded", ["Squat"])
    if not isinstance(seeded, list) or not all(isinstance(n, str) for n in seeded):
        problems.append("seeded is not a list of names: taken as Squat only")
        seeded = ["Squat"]
    new = tuple(name for name in BUILT_IN if name not in seeded
                  and name not in found and name not in dict(skipped))
    found.update((name, BUILT_IN[name]()) for name in new)
    seeded = tuple(dict.fromkeys([*seeded, *BUILT_IN]))
    current = stored.get("current")
    if not isinstance(current, str) or current not in found:
        current = next(iter(found))
    return Layouts(current, found, tuple(skipped), style=style, seeded=seeded,
                   new_built_in=new), problems


def save(path: Path, layouts: Layouts):
    """OSError if it cannot be written, ValueError if what is there must not be replaced."""
    if layouts.broken:
        raise ValueError(layouts.broken)
    entries = {name: {"rows": layout.rows, "columns": layout.columns,
                      "plots": [asdict(plot) for plot in layout.plots] + list(layout.skipped)}
               for name, layout in layouts.layouts.items()}
    write_json(path, {"current": layouts.current, "style": asdict(layouts.style),
                      "seeded": list(layouts.seeded),
                      "layouts": {**entries, **dict(layouts.skipped)}})
