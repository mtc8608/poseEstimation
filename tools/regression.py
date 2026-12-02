"""
tools/regression.py

Measures the pose correction on the takes of one person and compares it with a stored
baseline, so that a change which makes something worse is noticed. From the project folder:

    .venv/bin/python -m tools.regression [take ...] [options]

    --whole        also correct whole takes at once, as Replay does
    --scale        also check that multiplying all lengths changes nothing
    --fit          also fit the body lengths from the calibration takes; nothing is saved
    --held-out     only the takes of C.REGRESSION_HELD_OUT, which are left out otherwise
    --saved-model  the body lengths saved now, not the baseline's copy
    --save         make this run the baseline, the held-out takes included

Ends with 1 if something got worse. Settings are the defaults of constants.py, whatever
settings.json says, so runs can be compared. MediaPipe's pose is the reference of the
measures, so they show disagreement with it, not error against the truth. Recordings are
only read; the one file written is C.REGRESSION_BASELINE.
"""

import argparse
import dataclasses
import math
import os
import sys
import time

import numpy as np

import constants as C
import settings
from lib.common.values import read_json, write_json
from lib.common.worker import Helpers
from lib.modeling import kinematics
from lib.modeling.models import PoseResult
from lib.recordings import replay, subjects, video

SIDES = kinematics.SIDES
METHODS = {"frame": "Frame by frame", "whole": "Whole take at once"}
# Measure -> its heading in the table.
COLUMNS = {"px": "px", "behind_left": "behind L%", "behind_right": "behind R%",
           "yaw_mean": "yaw mean", "yaw_p95": "yaw p95",
           "jumps_left": "jumps L%", "jumps_right": "jumps R%"}


def use_defaults():
    """The values of constants.py instead of the edited ones, but for the recordings folder."""
    values = settings.defaults()
    values["RECORDINGS_DIR"] = settings.snapshot()["RECORDINGS_DIR"]
    settings.apply(values)


def person() -> subjects.Subject:
    return subjects.load(C.RECORDINGS_DIR / C.REGRESSION_SUBJECT)


# ----------------------------------------------------------------------------
# Measuring
# ----------------------------------------------------------------------------
def finish(steps):
    """What a generator returns, its steps ignored."""
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def percent(flags) -> float:
    """Share of those that are true, 0 of none."""
    return round(100 * float(np.mean(flags)), 2) if len(flags) else 0.0


def _upper_arm(points, side):
    """Direction of an upper arm in points that are relative to the torso."""
    shoulder, elbow = (points[C.POINT_NAMES.index(f"{side}_{p}")] for p in ("shoulder", "elbow"))
    return (elbow - shoulder) / np.linalg.norm(elbow - shoulder)


def _turn_deg(a, b) -> float:
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


def at_limits(body, state) -> set:
    """Names of the ends of the joint ranges that a state (degrees) is at."""
    values, out = dict(zip(C.STATE_COLUMNS[7:], state)), set()
    margin = C.REGRESSION_LIMIT_DEG

    def ends(name, value, lo, hi):
        if value <= lo + margin:
            out.add(f"{name} low")
        if value >= hi - margin:
            out.add(f"{name} high")

    for h, (lo, hi) in zip(body.hinges, np.degrees(body.hinge_range)):
        name = body.model.joint(h).name
        ends(name, values[f"q_{name}_deg"], lo, hi)
    for ball in body.balls:
        angles = np.array([values[f"q_{ball.name}_{dof}_deg"]
                           for dof in ("swing_x", "swing_y", "twist")])
        if ball.swing_ratio(np.radians(angles)) >= C.REGRESSION_LIMIT_RATIO:
            out.add(f"{ball.name} swing")
        lo, hi = np.degrees((ball.lo[2], ball.hi[2]))
        if lo < hi:          # else the twist is held
            ends(f"{ball.name} twist", angles[2], lo, hi)
    return out


def measures(solver, results, times, corrected) -> dict:
    """The measures of a corrected take."""
    pairs = [(i, res, new) for i, (res, new) in enumerate(zip(results, corrected))
             if new is not None]
    found = [res.pos for res in results if res.found]
    out = {"frames": len(found), "corrected": len(pairs)}
    if not pairs:
        return out
    own = kinematics.seen_length(np.array(found))
    length = solver.scale * C.IK_BODY_M
    distances, yaws, limits = [], [], {}
    behind = {side: [] for side in SIDES}
    jumps = {side: [] for side in SIDES}
    before = None            # (time, number, original, corrected), relative to the torso
    for i, res, new in pairs:
        frame = solver.observed(res)
        off = np.linalg.norm(new.raw.xy_norm * solver.size - frame.px, axis=1)
        distances.append(off[frame.weight > 0])
        old_rel = kinematics.body_relative(res.pos, own)
        new_rel = kinematics.body_relative(new.pos, length)
        yaw, old_yaw = kinematics.body_yaw(new), kinematics.body_yaw(res)
        if yaw is not None and old_yaw is not None:
            yaws.append(abs((yaw - old_yaw + 180) % 360 - 180))
        for name in at_limits(solver.body, new.state):
            limits[name] = limits.get(name, 0) + 1
        dt = None if before is None else float(times[i]) - before[0]
        near = dt is not None and 0 < dt <= C.INERTIA_MAX_GAP_S and before[1] == i - 1
        for side in SIDES:
            wrist = C.POINT_NAMES.index(f"{side}_wrist")
            behind[side].append(new_rel[wrist, 2] > C.REGRESSION_BEHIND
                                and not old_rel[wrist, 2] > C.REGRESSION_BEHIND)
            if near:
                turns = [_turn_deg(_upper_arm(a, side), _upper_arm(b, side)) / dt
                         for a, b in ((before[2], old_rel), (before[3], new_rel))]
                jumps[side].append(turns[1] - turns[0] > C.REGRESSION_JUMP_DEG_S)
        before = float(times[i]), i, old_rel, new_rel
    flat = np.concatenate(distances)
    out["px"] = round(float(np.sqrt(np.mean(flat ** 2))), 3) if len(flat) else 0.0
    for side in SIDES:
        out[f"behind_{side}"] = percent(behind[side])
    out["yaw_mean"] = round(float(np.mean(yaws)), 2) if yaws else 0.0
    out["yaw_p95"] = round(float(np.percentile(yaws, 95)), 2) if yaws else 0.0
    for side in SIDES:
        out[f"jumps_{side}"] = percent(jumps[side])
    out["limits"] = {name: round(100 * n / len(pairs), 2) for name, n in sorted(limits.items())}
    return out


def take_inputs(subject, name):
    """(results, times, w, h, field of view) of a take, from its CSVs."""
    path = subject.folder / f"{name}{C.VIDEO_EXT}"
    w, h = video.size(path)
    _, poses = replay.read_raw(path.with_name(f"{name}{C.RAW_CSV_SUFFIX}"), w, h)
    times = replay.FileClock(path, C.VIDEO_FPS).times
    results = [poses.get(i, PoseResult()) for i in range(len(times))]
    hfov = subjects.info(subject.folder, name).get("camera_hfov_deg") or C.CAMERA_HFOV_DEG
    return results, times, w, h, hfov


class Runner:
    """Measures takes with these body lengths; made in each helper process."""

    def __init__(self, lengths_cm: dict):
        self.model = {"lengths_cm": lengths_cm}

    def measure(self, name: str, whole: bool) -> dict:
        results, times, w, h, hfov = take_inputs(person(), name)
        correction = dataclasses.replace(kinematics.Correction.defaults(), whole=whole)
        corrected = finish(replay.correct(results, times, w, h, self.model, hfov, correction))
        solver = kinematics.PoseSolver(self.model, w, h, hfov, correction)
        return measures(solver, results, times, corrected)


def measure_all(names, whole: bool, lengths_cm: dict, processes: int | None = None) -> dict:
    """Take -> measures, the takes side by side."""
    def chain(name):
        return (yield [(name, whole)])[0]

    folder = person().folder
    names = sorted(names, key=lambda n: -(folder / f"{n}{C.RAW_CSV_SUFFIX}").stat().st_size)
    count = min(C.FIT_PROCESSES, os.cpu_count() or 1, len(names)) if processes is None else processes
    helpers = Helpers(count, "tools.regression:Runner", (lengths_cm,))
    try:
        return dict(zip(names, finish(helpers.run("measure", map(chain, names)))))
    finally:
        helpers.stop()


def fit_measures(names) -> dict:
    """The body lengths fitted from these calibration takes, with the person's height."""
    subject = person()
    takes = []
    for name in sorted(names):
        take = kinematics.read_take(subject.folder / f"{name}{C.RAW_CSV_SUFFIX}")
        take.hfov_deg = subjects.info(subject.folder, name).get("camera_hfov_deg")
        takes.append(take)
    model = finish(kinematics.fit(takes, subject.data.get("height_cm"), subject.data.get("sex")))
    return {key: model[key] for key in ("lengths_cm", "rms_percent", "worst_percent",
                                        "converged", "stalled")}


# ----------------------------------------------------------------------------
# Comparing and printing
# ----------------------------------------------------------------------------
def worse(new: dict, old: dict) -> list:
    """Names of the measures that got worse."""
    out = [key for key, limit in C.REGRESSION_TOLERANCE.items()
           if key in new and key in old and new[key] - old[key] > limit]
    if new.get("corrected", 0) < old.get("corrected", 0):
        out.append("corrected")
    if old.get("corrected") and not new.get("corrected"):
        out.append("no poses")
    out += [key for key, good in (("converged", True), ("stalled", False))
            if old.get(key) is good and new.get(key) is not good]
    return out


def print_takes(title: str, new: dict, old: dict) -> int:
    """The table of a method; how many takes got worse."""
    print(f"\n{title} (value, change from the baseline; ! is worse)")
    print(f"{'take':<26}{'poses':>6}" + "".join(f"{h:>18}" for h in COLUMNS.values()))
    count = 0
    for name in sorted(new):
        bad = worse(new[name], old[name]) if name in old else []
        count += bool(bad)
        cells = ""
        for key in COLUMNS:
            value = new[name].get(key)
            text = "-" if value is None else f"{value:.2f}"
            if value is not None and key in old.get(name, {}):
                change = value - old[name][key]
                text += f" {change:+.2f}" if abs(change) >= 0.005 else " ="
            cells += f"{text + (' !' if key in bad else ''):>18}"
        extra = [key for key in bad if key not in COLUMNS]
        note = "" if name in old or not old else "  new"
        print(f"{name:<26}{new[name]['corrected']:>6}{cells}{note}"
              + (f"  ! {', '.join(extra)}" if extra else ""))
    both = [n for n in new if n in old]
    for label, group in (("mean of all", new), ("mean, baseline", {n: old[n] for n in both})):
        if group:
            cells = "".join(f"{np.mean([m[key] for m in group.values() if key in m] or [0]):>18.2f}"
                            for key in COLUMNS)
            print(f"{label:<32}{cells}")
    return count


def print_limits(new: dict, old: dict):
    """Share of the frames at each limit, all takes pooled; only information."""
    def pooled(group):
        total = sum(m["corrected"] for m in group.values())
        out = {}
        for m in group.values():
            for name, share in m.get("limits", {}).items():
                out[name] = out.get(name, 0.0) + share * m["corrected"]
        return {name: value / total for name, value in out.items()} if total else {}

    now = pooled(new)
    before = pooled({n: old[n] for n in new if n in old})
    print("\nAt a joint limit, percent of the frames (1% or more)")
    for name in sorted(set(now) | set(before), key=lambda n: -now.get(n, 0.0)):
        a, b = now.get(name, 0.0), before.get(name, 0.0)
        if max(a, b) >= 1:
            print(f"   {name:<30}{a:>7.1f}" + (f"   baseline {b:.1f}" if before else ""))


def print_scales(names, lengths_cm: dict, ref: dict) -> int:
    """Measure with all lengths multiplied, against ref, the takes' own; how many differ."""
    print(f"\nScaled lengths, {len(names)} takes (must change nothing)")
    count = 0
    for scale in C.REGRESSION_SCALES:
        new = measure_all(names, False, {k: v * scale for k, v in lengths_cm.items()})
        off = {n: max(abs(new[n].get(key, 0) - ref[n].get(key, 0)) for key in COLUMNS)
               for n in names}
        bad = [n for n in names if off[n] > C.REGRESSION_SCALE_TOLERANCE]
        count += len(bad)
        print(f"   x {scale:<5g} largest change of a measure {max(off.values()):.3f}"
              + (f"   ! {', '.join(sorted(bad))}" if bad else ""))
    return count


def print_fit(new: dict, old: dict) -> int:
    bad = worse(new, old)
    print(f"\nLength fit: rms {new['rms_percent']:.2f}%, worst frame {new['worst_percent']:.2f}%, "
          f"converged {new['converged']}, stalled {new['stalled']}"
          + (f"   ! worse: {', '.join(bad)}" if bad else ""))
    for key, value in new["lengths_cm"].items():
        was = old.get("lengths_cm", {}).get(key)
        print(f"   {key.replace('_', ' '):<18}{value:>7.2f} cm"
              + ("" if was is None else f"   {value - was:+.2f}"))
    return bool(bad)


# ----------------------------------------------------------------------------
# The command
# ----------------------------------------------------------------------------
def take_names(subject) -> list:
    """The person's takes that have a raw CSV and a video."""
    return [n for n in subjects.takes(subject)
            if (subject.folder / f"{n}{C.RAW_CSV_SUFFIX}").is_file()
            and (subject.folder / f"{n}{C.VIDEO_EXT}").is_file()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.regression",
        description="Measures the pose correction against the baseline.")
    parser.add_argument("takes", nargs="*", help="names of takes; all but the held-out ones if none")
    parser.add_argument("--whole", action="store_true", help="also whole takes at once")
    parser.add_argument("--scale", action="store_true", help="also with scaled lengths")
    parser.add_argument("--fit", action="store_true", help="also the length fit")
    parser.add_argument("--held-out", action="store_true", help="the held-out takes instead")
    parser.add_argument("--saved-model", action="store_true", help="the lengths saved now")
    parser.add_argument("--save", action="store_true", help="make this run the baseline")
    args = parser.parse_args(argv)
    if args.save and (args.takes or args.saved_model or args.held_out):
        parser.error("--save goes with all takes and the baseline's lengths")
    if args.takes and args.held_out:
        parser.error("name takes, or use --held-out")

    use_defaults()
    subject = person()
    if subject.error:
        parser.error(subject.error)
    try:
        base = read_json(C.REGRESSION_BASELINE)
    except FileNotFoundError:
        base = {}
    except ValueError as err:
        parser.error(f"{C.REGRESSION_BASELINE.name}: {err}")
    known = take_names(subject)
    unknown = [n for n in args.takes if n not in known]
    if unknown:
        parser.error(f"no such take with poses: {', '.join(unknown)}")

    if "lengths_cm" in base and not args.saved_model:
        lengths, version = base["lengths_cm"], base["model_version"]
        print(f"Body lengths: the baseline's copy of model version {version}")
    else:
        model, reason = subjects.usable_model(subject, kinematics.LENGTHS)
        if model is None:
            parser.error(reason)
        lengths, version = model["lengths_cm"], model["version"]
        print(f"Body lengths: saved model version {version}")

    held = [n for n in known if n in C.REGRESSION_HELD_OUT]
    shown = args.takes or (held if args.held_out else [n for n in known if n not in held])
    names = known if args.save else shown
    bad, results = 0, {}
    for method in ["frame"] + ["whole"] * args.whole:
        start = time.perf_counter()
        new = results[method] = measure_all(names, method == "whole", lengths)
        old = base.get("takes", {}).get(method, {})
        visible = {n: new[n] for n in shown}
        bad += print_takes(f"{METHODS[method]}, {len(shown)} takes", visible, old)
        print_limits(visible, old)
        if old and not args.takes:
            gone = [n for n in old if n not in known]
            if gone:
                print(f"In the baseline, not found now: {', '.join(gone)}")
        print(f"{time.perf_counter() - start:.0f} s")
    if args.scale:
        bad += print_scales(shown, lengths, results["frame"])
    if args.fit:
        start = time.perf_counter()
        results["fit"] = fit_measures([n for n in known if subjects.take_kind(n) == "calib"])
        bad += print_fit(results["fit"], base.get("fit", {}))
        print(f"{time.perf_counter() - start:.0f} s")

    if args.save:
        takes = {**base.get("takes", {}), **{m: dict(sorted(v.items()))
                                             for m, v in results.items() if m != "fit"}}
        out = {"lengths_cm": lengths, "model_version": version, "takes": takes}
        if "fit" in results or "fit" in base:
            out["fit"] = results.get("fit", base.get("fit"))
        write_json(C.REGRESSION_BASELINE, out)
        print(f"\nBaseline saved: {C.REGRESSION_BASELINE.name}, {len(names)} takes")
        return 0
    if not base:
        print("\nNo baseline yet: nothing to compare with (--save makes one)")
    elif bad:
        print(f"\nWORSE: {bad} (marked with !)")
    else:
        print("\nNothing got worse")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
