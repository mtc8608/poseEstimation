"""
Builds posesandbox_ratio_references.csv, the literature's lengths as ratios.

    python artifacts/build_ratio_references.py ANSUR_II_MALE_Public.csv ANSUR_II_FEMALE_Public.csv

The two files are the individual data of ANSUR II (Gordon et al. 2014), millimetres:
https://www.openlab.psu.edu/ansur2/. They are not kept in this repository.

The reference length is body = acromial height - lateral malleolus height, of the
same person. Every ANSUR II length of posesandbox_anthropometry_rom_references.csv is
divided by it person by person, so mean and SD are those of the ratio. The means of
the raw columns are checked against that file first; a mismatch stops the script.

Studies without a body reference are only divided by what they do have (de Leva by
leg and by stature, Greiner by hand length); their ratios of means have no SD. Those
with neither are left out. Angles are not lengths and stay in degrees.
"""

import csv
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "posesandbox_anthropometry_rom_references.csv"
OUTPUT = HERE / "posesandbox_ratio_references.csv"
HEADER = ["measure", "reference", "sex", "n", "mean", "sd", "p5", "p50", "p95", "source_id",
          "definition", "source_row_ids", "notes"]

# Start of source_dimension_name in the original -> raw column.
COLUMNS = {
    "Biacromial Breadth": "biacromialbreadth", "Bideltoid Breadth": "bideltoidbreadth",
    "Acromion-Radiale": "acromionradialelength", "Radiale-Stylion": "radialestylionlength",
    "Forearm-Hand": "forearmhandlength", "Forearm-Center": "forearmcenterofgriplength",
    "Hand Length (dim": "handlength", "Hand Breadth (dim": "handbreadth",
    "Acromial Height (": "acromialheight", "Trochanterion Height": "trochanterionheight",
    "Suprasternale Height": "suprasternaleheight", "Stature": "stature",
    "Sitting Height": "sittingheight", "Hip Breadth": "hipbreadth",
    "Bicristal Breadth": "bicristalbreadth",
    "Lateral Femoral Epicondyle": "lateralfemoralepicondyleheight",
    "Tibiale Height": "tibialheight", "Knee Height, Midpatella": "kneeheightmidpatella",
    "Lateral Malleolus": "lateralmalleolusheight", "Foot length": "footlength",
}
# The lengths of the kinematic model, in raw columns. torso + thigh + shank = body.
MODEL = {
    "shoulder_width": ("biacromialbreadth",),
    "torso": ("acromialheight", "trochanterionheight"),
    "upper_arm": ("acromionradialelength",),
    "forearm": ("radialestylionlength",),
    "thigh": ("trochanterionheight", "lateralfemoralepicondyleheight"),
    "shank": ("lateralfemoralepicondyleheight", "lateralmalleolusheight"),
    "neck": ("stature", "acromialheight", "tragiontopofhead"),
    "hand_width": ("handbreadth",),
    "ankle_height": ("lateralmalleolusheight",),
    "foot_length": ("footlength",),
    "bicristal_breadth": ("bicristalbreadth",),
    "stature": ("stature",),
}


def main(male, female):
    with open(ORIGINAL, newline="", encoding="utf-8") as f:
        original = list(csv.DictReader(f))
    people = {}
    for sex, path in (("M", male), ("F", female)):
        with open(path, newline="", encoding="latin-1") as f:
            people[sex] = list(csv.DictReader(f))

    def values(sex, columns):
        """First column minus the others, per person, mm."""
        return [float(p[columns[0]]) - sum(float(p[c]) for c in columns[1:]) for p in people[sex]]

    # --- check the original against the raw data, and collect its row_ids ------
    rows_of, unmatched, mismatched = {}, [], []
    for r in original:
        if (r["source_id"], r["record_type"], r["value_type"]) != ("ansur2_2014", "segment", "mean"):
            continue
        name = r["source_dimension_name"]
        col = next((c for start, c in COLUMNS.items() if name.startswith(start)), None)
        if "derived" in name or col is None:
            unmatched.append((r["row_id"], name))
            continue
        mean = st.mean(values(r["sex"], (col,))) / (10 if r["unit"] == "cm" else 1)
        if abs(mean - float(r["value"])) > 0.0051:
            mismatched.append((r["row_id"], name, r["sex"], r["value"], round(mean, 3)))
        rows_of.setdefault((col, r["sex"]), []).append(r["row_id"])
    print("checked against the raw data:", sum(map(len, rows_of.values())), "rows")
    print("not a raw column:", unmatched)
    if mismatched:
        sys.exit(f"mismatch: {mismatched}")

    out = []

    def add(measure, reference, sex, ratios, columns, notes=""):
        ratios = sorted(ratios)
        q = st.quantiles(ratios, n=100, method="inclusive")
        ids = sorted({i for c in columns for i in rows_of.get((c, sex), [])}, key=int)
        out.append([measure, reference, sex, len(ratios), f"{st.mean(ratios):.5f}",
                    f"{st.stdev(ratios):.5f}", f"{q[4]:.5f}", f"{q[49]:.5f}", f"{q[94]:.5f}",
                    "ansur2_2014_raw", " - ".join(columns), " ".join(ids), notes])

    # --- ANSUR II -------------------------------------------------------------
    for sex in "MF":
        body = values(sex, ("acromialheight", "lateralmalleolusheight"))
        for measure, columns in MODEL.items():
            add(measure, "body", sex, [v / b for v, b in zip(values(sex, columns), body)], columns)
        for col in dict.fromkeys(COLUMNS.values()):
            if (col, sex) in rows_of:
                add(col, "body", sex, [v / b for v, b in zip(values(sex, (col,)), body)], (col,))
        stature = values(sex, ("stature",))
        add("body", "stature", sex, [b / s for b, s in zip(body, stature)],
            ("acromialheight", "lateralmalleolusheight"), "turns a typed height into body")

    # --- studies with another reference: ratios of means ------------------------
    by_id = {r["row_id"]: r for r in original}

    def add_means(measure, reference, sex, top, bottom, notes):
        def mm(i):
            return float(by_id[i]["value"]) * (10 if by_id[i]["unit"] == "cm" else 1)
        value = sum(map(mm, top)) / sum(map(mm, bottom))
        out.append([measure, reference, sex, "", f"{value:.5f}", "", "", "", "",
                    by_id[top[0]]["source_id"], "ratio of means", " ".join(dict.fromkeys([*top, *bottom])), notes])

    for sex, thigh, shank, forearm, foot, stature in (
            ("M", "830", "874", "416", "1105", "676"), ("F", "829", "873", "415", "1106", "675")):
        for measure, row in (("thigh", thigh), ("shank", shank), ("forearm", forearm),
                             ("foot_length", foot)):
            for reference, bottom in (("leg", [thigh, shank]), ("stature", [stature])):
                add_means(measure, reference, sex, [row], bottom, "cross-check: no body reference")
    for sex, breadth, length in (("M", "531", "513"), ("F", "522", "504")):
        add_means("hand_breadth", "hand_length", sex, [breadth], [length], "no body reference")

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(out)
    used = {i for row in out for i in row[11].split()}
    print("rows written:", len(out), " original rows behind them:", len(used))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
