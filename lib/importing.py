"""
lib/importing.py

    import_take  makes a take of a video file

No user interface here. Fixed values are in constants.py.
"""

import shutil
from contextlib import closing
from pathlib import Path

import constants as C
from lib import subjects, video
from lib.models import load_model
from lib.utils import TakeWriter


def import_take(folder: Path, path: Path, name: str, hfov_deg: float, model_key: str):
    """
    Generator of (fraction done, text) that makes a take of a video file, whole: a
    copy of the video (converted if it is not an .mp4), both CSVs and the info
    file. Returns a text. If it fails or is closed, nothing is left behind. A video
    that is already the take's own stays where it is. model_key: the model for a pose
    take; a calibration has its own.
    """
    final = folder / f"{name}{C.VIDEO_EXT}"
    in_place = final.resolve() == path.resolve()
    # In the order they appear: the pose CSV last, as it makes the take complete.
    targets = [folder / f"{name}{C.RAW_CSV_SUFFIX}", subjects.info_path(folder, name),
               *([] if in_place else [final]), folder / f"{name}.csv"]
    for target in targets:
        if target.exists():
            raise FileExistsError(f"{target.name} already exists")
    parts = {t: t.with_name(f"{t.name}{C.PART_SUFFIX}") for t in targets}
    made = []      # final files put in place by this import
    key = C.CALIB_MODEL if subjects.take_kind(name) == "calib" else model_key
    model = None
    try:
        source, start = path, 0.0     # start: share of the work already done
        if not in_place:
            source = parts[final]
            if path.suffix.lower() == C.VIDEO_EXT:
                yield 0.0, f"Copying {path.name}"
                shutil.copyfile(path, source)
            else:
                start = 0.5
                for done in video.convert(path, source, C.IMPORT_FORMAT):
                    yield start * done, f"Converting {path.name}"
        yield start, f"Loading {C.POSE_MODELS[key]}"
        model = load_model(key)      # its own, so that no tracking is carried over
        n = found = 0
        with closing(TakeWriter(parts[targets[-1]], parts[targets[0]], "w")) as writer:
            for t, frame, done in video.frames(source):
                h, w = frame.shape[:2]
                res = model.process(frame, int(t * 1000))
                writer.write(n, t, key, res, model.joint_names, w, h)
                found += res.found
                n += 1
                yield start + (1 - start) * done, f"{C.POSE_MODELS[key]}   {n} frames"
        parts[targets[1]].write_text(subjects.info_text(hfov_deg, path), encoding="utf-8")
        for target in targets:
            if target.exists():
                raise FileExistsError(f"{target.name} already exists")
            parts[target].rename(target)
            made.append(target)
        made = []      # complete: keep them
        return f"{name}: person in {found} of {n} frames"
    finally:
        if model is not None:
            model.close()
        for file in (*parts.values(), *made):
            file.unlink(missing_ok=True)
