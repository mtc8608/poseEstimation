"""
lib/recordings/importing.py

    Clip         the part of a video file that a take is made of
    import_take  makes a take of a video file

No user interface here. Fixed values are in constants.py.
"""

import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import constants as C
from lib.common.take_csv import TakeWriter
from lib.modeling.models import load_model
from lib.recordings import subjects, video


@dataclass(frozen=True)
class Clip:
    first: int        # frames, as FrameReader numbers them
    last: int
    start_s: float    # their times in the file
    end_s: float
    note: str = ""

    def info(self) -> dict:
        """What the info file says about it."""
        note = {"note": self.note} if self.note else {}
        return {**note, "source_start_s": round(self.start_s, 4),
                "source_end_s": round(self.end_s, 4)}


def import_take(folder: Path, path: Path, name: str, hfov_deg: float, model_key: str,
                clip: Clip | None = None):
    """
    Generator of (fraction done, text) that makes a take of a video file, whole or a
    clip of it: a copy of the video (converted if it is not an .mp4; a clip always, to
    hold just its frames), both CSVs and the info file. Returns a text. If it fails or is closed, nothing is left behind. A video
    that is already the take's own stays where it is. model_key: the model for a pose
    take; a calibration has its own.
    """
    final = folder / f"{name}{C.VIDEO_EXT}"
    in_place = clip is None and final.resolve() == path.resolve()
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
            if clip is None and path.suffix.lower() == C.VIDEO_EXT:
                yield 0.0, f"Copying {path.name}"
                shutil.copyfile(path, source)
            else:
                start = 0.5
                span = {} if clip is None else {"first": clip.first, "last": clip.last}
                for done in video.convert(path, source, C.IMPORT_FORMAT, **span):
                    yield start * done, f"{'Converting' if clip is None else 'Cutting'} {path.name}"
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
        parts[targets[1]].write_text(subjects.info_text(
            hfov_deg, path, clip.info() if clip else {}), encoding="utf-8")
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
