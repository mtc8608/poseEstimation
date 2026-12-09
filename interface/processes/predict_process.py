"""
interface/processes/predict_process.py

The movement model of the Live tab, in a process of its own, so that torch is not loaded into
the window's process: the pipeline's predict thread (interface/processes/pipeline.py) starts it
with lib.common.worker.spawn, gives it the model and then windows of the last frames, and it
answers with the label path of the last frame (lib.learning.predict.Predictor).

    serve  answers ("model", folder, threshold) with ("ready", frames it sees back, levels,
           label paths, peaks), peaks being lib.learning.reps.learn_peaks of the model's dataset
           or the text of why they could not be learned, and ("window", state, world, t,
           valid, root) with ("path", label path or None, ms); ("error", text) when either fails

No user interface here; torch is imported by Predictor only.
"""

import time

import constants as C


def serve(conn):
    from lib.learning import reps
    from lib.learning.predict import Predictor

    model = None
    while True:
        request = conn.recv()
        try:
            if request[0] == "model":
                model = Predictor(request[1], request[2])
                try:
                    peaks = reps.learn_peaks(C.DATASETS_DIR / model.config.get("dataset", ""),
                                             model.nodes)
                except (OSError, ValueError, KeyError) as err:
                    peaks = str(err) or type(err).__name__
                conn.send(("ready", model.frames, model.levels, model.nodes, peaks))
                continue
            if model is None:
                raise ValueError("no model loaded")
            t0 = time.perf_counter()
            path = model.paths(*request[1:])[-1]
            conn.send(("path", path, (time.perf_counter() - t0) * 1000))
        except (EOFError, BrokenPipeError, ConnectionResetError):
            raise
        except Exception as err:     # told, so that Live can show it
            conn.send(("error", str(err) or type(err).__name__))
