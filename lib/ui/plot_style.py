"""
lib/ui/plot_style.py

How the plots look, the same for all of them:

    Style    sizes, font, lines, colours and legend
    FIELDS   its fields, for the form (interface/components/style_window.py) and the file
    parse    checks a form or JSON value
    scaled   all texts larger or smaller
    load     a Style from the file's entry

lib/ui/layouts.py keeps it in the file of the layouts. The start values are
constants.PLOT_STYLE. No user interface here.
"""

import re
from dataclasses import dataclass, field, replace

import constants as C
from lib.common.values import parse_number

PLACES = ("upper left", "upper center", "upper right", "center left", "center",
          "center right", "lower left", "lower center", "lower right")
SIZES = ("title_px", "label_px", "tick_px", "legend_px")
# Keys of older files, no longer used: skipped when read.
RETIRED = ("original_width", "corrected_width")


@dataclass(frozen=True)
class Field:
    group: str
    key: str                 # name in Style and in the file
    label: str
    kind: str                # "int", "float", "bool", "colour", "choice" or "font"
    lo: float = 0
    hi: float = 0
    choices: tuple = ()


FIELDS = [
    Field("Text", "title_px", "Titles (px)", "int", 4, 200),
    Field("Text", "label_px", "Axis labels (px)", "int", 4, 200),
    Field("Text", "tick_px", "Numbers (px)", "int", 4, 200),
    Field("Text", "legend_px", "Legend (px)", "int", 4, 200),
    Field("Text", "family", "Font", "font"),
    Field("Text", "bold_titles", "Bold titles", "bool"),
    Field("Text", "text_colour", "Text colour", "colour"),
    Field("Lines", "line_width", "Line width (pt)", "float", 0.1, 30),
    Field("Lines", "cursor_colour", "Cursor colour", "colour"),
    Field("Lines", "dot_px", "Cursor dots, radius (px)", "int", 1, 100),
    Field("Background", "background", "Background", "colour"),
    Field("Background", "frame", "Frame around the plots", "bool"),
    Field("Background", "grid", "Grid", "bool"),
    Field("Background", "grid_strength", "Grid strength (0 to 1)", "float", 0, 1),
    Field("Legend", "legend_place", "Place", "choice", choices=PLACES),
    Field("Legend", "legend_opacity", "Opacity (0 to 1)", "float", 0, 1),
    Field("Legend", "legend_per_curve", "One entry per curve", "bool"),
]


def _start(key):
    return field(default_factory=lambda: C.PLOT_STYLE[key])


@dataclass(frozen=True)
class Style:
    title_px: int = _start("title_px")
    label_px: int = _start("label_px")
    tick_px: int = _start("tick_px")
    legend_px: int = _start("legend_px")
    family: str = _start("family")
    bold_titles: bool = _start("bold_titles")
    text_colour: str = _start("text_colour")
    line_width: float = _start("line_width")   # every curve, original and corrected
    cursor_colour: str = _start("cursor_colour")
    dot_px: int = _start("dot_px")
    background: str = _start("background")
    frame: bool = _start("frame")
    grid: bool = _start("grid")
    grid_strength: float = _start("grid_strength")
    legend_place: str = _start("legend_place")
    legend_opacity: float = _start("legend_opacity")
    legend_per_curve: bool = _start("legend_per_curve")


def parse(spec: Field, raw):
    """Checked value of a form string or JSON value; ValueError says what is wrong."""
    if spec.kind in ("int", "float"):
        return parse_number(raw, spec.lo, spec.hi, whole=spec.kind == "int")
    if spec.kind == "bool":
        if not isinstance(raw, bool):
            raise ValueError("must be true or false")
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("must not be empty")
    text = raw.strip()
    if spec.kind == "colour" and not re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        raise ValueError("must look like #rrggbb")
    if spec.kind == "choice" and text not in spec.choices:
        raise ValueError(f"must be one of {', '.join(spec.choices)}")
    return text


def scaled(style: Style, label_px: int) -> Style:
    """With this size of the axis labels, and the other texts in proportion to it."""
    start = C.PLOT_STYLE
    by_key = {spec.key: spec for spec in FIELDS}
    return replace(style, **{
        key: int(min(max(round(start[key] * label_px / start["label_px"]), by_key[key].lo),
                     by_key[key].hi)) for key in SIZES})


def load(entry):
    """(Style, problems as texts) of the file's entry; a start value for what is wrong."""
    if not isinstance(entry, dict):
        return Style(), ["the style is not an object"]
    by_key = {spec.key: spec for spec in FIELDS}
    values, problems = {}, []
    for key, raw in entry.items():
        if key in RETIRED:
            continue
        try:
            if key not in by_key:
                raise ValueError("is not known")
            values[key] = parse(by_key[key], raw)
        except ValueError as err:
            problems.append(f"style: {key} {err}")
    return Style(**values), problems

