"""
lib/learning/search.py

The hyperparameter search of the Train tab (interface/tabs/train_tab.py, Search): trains
many models on one dataset with settings sampled around the tab's boxes, and keeps a record:

    optuna_found  whether optuna can be imported, without importing it
    SearchSpec    what to search: a name, the TrainSpec of the boxes, how many trials, how
                  many at once on the GPU and on the CPU
    Dim           one dimension of the space: a setting and its range
    dimensions    the dimensions of C.SEARCH_SPACE around a TrainSpec
    sample        a trial's TrainSpec, from Optuna's suggestions
    trial_name    the name of a search's trial
    cpu_threads   torch threads of each CPU trial
    check         what is wrong with a SearchSpec
    run_trial     one trial: train, with torch's threads set first; a job of a trial's Worker
    search        runs the search; a job of the worker (lib/common/worker.py)

Optuna's TPE sampler (constant liar, so trials at once do not all sample the same point,
seeded with the TrainSpec's seed) proposes each trial; each trial is lib.learning.train:train
(through run_trial) in a Worker of its own, up to SearchSpec.gpu at once on the TrainSpec's
device and SearchSpec.cpu at once on the CPU, a slot keeping its device; a free slot takes the
next trial, whichever it is. A CPU trial has cpu_threads torch threads. Each has every trial's seed. The
objective, maximised, is a trial's Validation macro F1: that of the model train keeps, read
from its metrics.json (the best epoch's F1 if it has none). It is not the validation loss,
because the loss weights (smooth, progress) are searched and are factors in that loss: small
ones would win for that alone. A dataset without Validation windows cannot be searched. After
each epoch the median pruner (C.SEARCH_PRUNE_STARTUP, C.SEARCH_PRUNE_WARMUP) gets that epoch's
Validation macro F1 and may cut the trial: it is cancelled and nothing of it is kept, unless
its model has been written already (its last epoch is reported after train has ended), when it
counts as complete. A trial that ends is an ordinary trained model, <name>_t<number> in
C.TRAINED_DIR, written by train. Finish
thrown in starts no new trial and asks the running ones to finish (each keeps its best epoch);
cancelling cancels them. However it ends, only two of the completed trials are kept: the one
with the least validation loss and the one with the highest Validation macro F1 (one, if
they are the same); the search deletes the others (train.delete, _thin).

On disk: C.SEARCHES_DIR/<name>/study.json, written again after each trial ends: the dataset,
kind, base spec, GPU and CPU trials at once, the objective ("objective", the history key it
comes from; older records have none and minimised the loss), the dimensions, per trial its
number, name, device ("gpu" or "cpu": its slot), state (running, complete,
pruned, failed, cancelled), least validation loss ("value"), highest Validation macro F1 of its
epochs ("epoch_f1"), epochs run, sampled values and what went
wrong, its Validation macro F1 ("f1", the objective) and whether its model was deleted ("deleted"); the names of
the best trials by loss ("best") and by F1 ("best_f1"); why it stopped ("end", "user" or
"cancelled"). Only search writes it; the folder is never overwritten. While the search runs
the folder also holds C.SEARCH_PREPARED: the dataset's scaled arrays, built once before the
first trial (train.prepare) and memory-mapped by every trial, so the trials at once share one
copy in memory; it is deleted when the search ends, however it ends.

optuna is imported inside the job only. No user interface here. Fixed values in constants.py.
"""

import dataclasses
import importlib.util
import math
import os
import shutil
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import constants as C
from lib.common.values import read_json, write_json
from lib.common.worker import Finish, Worker, WorkerError
from lib.learning import net_config, train
from lib.recordings import dataset

STUDY = "study.json"
VALIDATION = "validation"          # the split the trials are scored on
OBJECTIVE = "validation_macro_f1"  # the history key of the objective, maximised


def optuna_found() -> bool:
    return importlib.util.find_spec("optuna") is not None


@dataclass
class SearchSpec:
    name: str
    base: train.TrainSpec            # the boxes of the Train tab; its name is not used
    models: int = C.SEARCH_MODELS    # trials
    gpu: int = C.SEARCH_GPU          # trials at once on base.device
    cpu: int = C.SEARCH_CPU          # trials at once on the CPU


@dataclass(frozen=True)
class Dim:
    """name: what Optuna calls it; where and key as in C.SEARCH_SPACE; low..high, on a log
    scale if log, whole numbers if whole; or choices, one of them."""

    name: str
    where: str
    key: object
    low: float = 0.0
    high: float = 0.0
    log: bool = False
    whole: bool = False
    choices: tuple = ()


def _section_paths(net: dict, section: str) -> list[tuple]:
    """The paths of the conv or graph sections of a network's settings."""
    if section in net:
        return [(section,)]
    return [("streams", s, section) for s in net.get("streams", {})
            if section in net["streams"][s]]


def _net_field(kind: str, path: tuple):
    return next((f for _, f in net_config.fields(kind) if f.path == path), None)


def _dim(name, where, key, how, spread, value, default, lo, hi, whole,
         choices=()) -> Dim | None:
    """The range of how around value, within lo..hi (choice: of choices); None if it holds
    one value only."""
    if how == "choice":
        return Dim(name, where, key, choices=tuple(choices)) if len(choices) > 1 else None

    def fit(x):
        x = min(max(x, lo), hi)
        return int(round(x)) if whole else float(x)

    if how == "pow2":
        choices = tuple(sorted({fit(value / spread), fit(value), fit(value * spread)}))
        return Dim(name, where, key, choices=choices) if len(choices) > 1 else None
    log = how == "log"
    if log:
        if value <= 0:
            return None
        low, high = value / spread, value * spread
    elif how == "add":
        low, high = value - spread, value + spread
    elif how == "up":
        low, high = 0.0, spread * (value if value > 0 else default)
    elif how == "range":
        low, high = lo, hi
    else:
        raise ValueError(f"C.SEARCH_SPACE: no such rule {how}")
    low, high = max(low, lo), min(high, hi)
    if whole:
        low, high = math.ceil(low), math.floor(high)
    if log and low <= 0:
        return None
    if not high > low:
        return None
    return Dim(name, where, key, low, high, log, whole)


def dimensions(base: train.TrainSpec) -> list[Dim]:
    """The dimensions of C.SEARCH_SPACE around base, for its kind of network."""
    net = net_config.net_of(asdict(base))
    start = net_config.defaults(base.kind)
    spec_defaults = {f.name: f.default for f in dataclasses.fields(train.TrainSpec)}
    out = []
    for where, key, how, spread, lo, hi in C.SEARCH_SPACE:
        choices = ()
        if where == "train":
            value, default = getattr(base, key), spec_defaults[key]
            whole = isinstance(default, int) and not isinstance(default, bool)
            name = key
            if key == "lr_schedule":
                choices = tuple(C.TRAIN_LR_SCHEDULES)
        else:
            if where in ("conv", "graph"):
                paths = _section_paths(net, where)
                if not paths:
                    continue
                path, name = paths[0] + (key,), f"{where}.{key}"
            else:
                path, name = tuple(key), ".".join(key)
            f = _net_field(base.kind, path)
            if f is None or f.kind == "sizes":
                continue
            value, default = net_config.get(net, path), net_config.get(start, path)
            choices = (tuple(f.choices) if f.kind == "choice"
                       else (False, True) if f.kind == "bool" else ())
            lo = f.lo if lo is None else max(lo, f.lo)
            hi = f.hi if hi is None else min(hi, f.hi)
            whole = f.kind == "int"
        dim = _dim(name, where, key, how, spread, value, default, lo, hi, whole, choices)
        if dim is not None:
            out.append(dim)
    return out


def sample(trial, dims: list[Dim], base: train.TrainSpec, name: str):
    """(TrainSpec named name with the values Optuna's trial suggests, {dim name: value})."""
    net = net_config.net_of(asdict(base))
    changes, values = {}, {}
    for d in dims:
        if d.choices:
            x = trial.suggest_categorical(d.name, list(d.choices))
        elif d.whole:
            x = trial.suggest_int(d.name, int(d.low), int(d.high), log=d.log)
        else:
            x = trial.suggest_float(d.name, d.low, d.high, log=d.log)
        values[d.name] = x
        if d.where == "train":
            changes[d.key] = x
        elif d.where in ("conv", "graph"):
            for path in _section_paths(net, d.where):      # both streams alike
                net_config.put(net, path + (d.key,), x)
        else:
            net_config.put(net, tuple(d.key), x)
    return replace(base, name=name, net=net, **changes), values


def trial_name(name: str, number: int) -> str:
    return f"{name}_t{number:0{C.SEARCH_TRIAL_DIGITS}d}"


def cpu_threads(spec: SearchSpec) -> int:
    """torch threads of each CPU trial: the logical cores left by the GPU trials, shared."""
    return max(1, ((os.cpu_count() or 1) - spec.gpu) // max(spec.cpu, 1))


def check(spec: SearchSpec, root: Path = C.SEARCHES_DIR,
          trained_root: Path = C.TRAINED_DIR) -> str:
    """What is wrong with spec, "" if nothing is."""
    problem = dataset.name_problem(spec.name, root)
    if problem:
        return problem
    problem = train.check(replace(spec.base, name=trial_name(spec.name, 1)), trained_root)
    if problem:
        return problem
    if not (Path(spec.base.dataset) / f"{VALIDATION}.npz").is_file():
        return "Dataset: no Validation windows; a search scores the trials on them"
    if not 1 <= spec.models <= C.SEARCH_MODELS_MAX:
        return f"Models: from 1 to {C.SEARCH_MODELS_MAX}"
    if not 0 <= spec.gpu <= C.SEARCH_GPU_MAX:
        return f"GPU: from 0 to {C.SEARCH_GPU_MAX}"
    if not 0 <= spec.cpu <= C.SEARCH_CPU_MAX:
        return f"CPU: from 0 to {C.SEARCH_CPU_MAX}"
    if spec.gpu + spec.cpu < 1:
        return "GPU and CPU: at least one trial at once"
    return ""


def run_trial(spec: train.TrainSpec, root: Path, threads: int = 0, prepared: Path | None = None):
    """train(spec, root, prepared), with torch's threads set to threads first (0: left as they
    are). Finish and closing reach train through yield from."""
    if threads:
        import torch
        torch.set_num_threads(threads)
    return (yield from train.train(spec, root, prepared))


def _best(record: dict):
    """The completed trial with the least validation loss, None if none."""
    done = [t for t in record["trials"] if t["state"] == "complete" and t["value"] is not None]
    return min(done, key=lambda t: t["value"], default=None)


def _best_f1(record: dict):
    """The completed trial with the highest Validation macro F1, None if none."""
    done = [t for t in record["trials"] if t["state"] == "complete" and t.get("f1") is not None]
    return max(done, key=lambda t: t["f1"], default=None)


def _validation_f1(folder: Path):
    """The Validation macro F1 in a trained model's metrics.json, None if it has none."""
    try:
        value = read_json(folder / train.METRICS)["results"][VALIDATION]["macro_f1"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _thin(record: dict, trained_root: Path):
    """Delete the completed trials' models but the best by loss and the best by F1."""
    keep = {t["name"] for t in (_best(record), _best_f1(record)) if t}
    for t in record["trials"]:
        if t["state"] == "complete" and t["name"] not in keep and not t.get("deleted"):
            try:
                train.delete(Path(trained_root) / t["name"])
                t["deleted"] = True
            except (OSError, ValueError) as err:
                t["error"] = f"not deleted: {err}"


def search(spec: SearchSpec, root: Path = C.SEARCHES_DIR, trained_root: Path = C.TRAINED_DIR):
    """
    Generator of (fraction done, text, [trial dicts that changed]) that runs the search of
    spec and returns {"study": its study.json, "best": the folder of the trial with the least
    validation loss, "best_f1": that of the highest Validation macro F1; None if none}.
    A trial dict is its entry of study.json; one sent after an epoch also has "row", that
    epoch's dict of train (not in study.json). ValueError if spec is not right (check).
    """
    problem = check(spec, root, trained_root)
    if problem:
        raise ValueError(problem)
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    dims = dimensions(spec.base)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=spec.base.seed, constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=C.SEARCH_PRUNE_STARTUP,
                                           n_warmup_steps=C.SEARCH_PRUNE_WARMUP))
    folder = Path(root) / spec.name
    folder.mkdir(parents=True)          # FileExistsError if it is there already
    record = {"name": spec.name, "dataset": Path(spec.base.dataset).name,
              "kind": spec.base.kind, "created": datetime.now().isoformat(timespec="seconds"),
              "models": spec.models, "gpu": spec.gpu, "cpu": spec.cpu,
              "objective": OBJECTIVE, "base": asdict(spec.base),
              "space": [asdict(d) for d in dims], "trials": [], "best": None,
              "best_f1": None, "stopped": "end"}

    def save():
        best, best_f1 = _best(record), _best_f1(record)
        record["best"] = best["name"] if best else None
        record["best_f1"] = best_f1["name"] if best_f1 else None
        write_json(folder / STUDY, record)

    devices = ["gpu"] * spec.gpu + ["cpu"] * spec.cpu      # of each worker, by its index
    threads = cpu_threads(spec)
    prepared = folder / C.SEARCH_PREPARED   # the trials' shared data, while the search runs
    workers = [Worker() for _ in devices]
    slots = {}                  # index of a worker -> {"trial", "job", "entry", "done"}
    events = []                 # trial dicts that changed since the last yield
    launched = ended = 0
    stopping = False

    def end(i, state, error=""):
        """A trial ended; a complete one is told its Validation macro F1, or fails without."""
        nonlocal ended
        s = slots.pop(i)
        if state == "complete":
            s["entry"]["f1"] = _validation_f1(Path(trained_root) / s["entry"]["name"])
            value = s["entry"]["f1"] if s["entry"]["f1"] is not None else s["entry"]["epoch_f1"]
            if value is None:
                state, error = "failed", "no Validation macro F1"
        s["entry"].update(state=state, error=error)
        if state == "complete":
            study.tell(s["trial"], value)
        else:
            study.tell(s["trial"], state=TrialState.PRUNED if state == "pruned"
                       else TrialState.FAIL)
        ended += 1
        events.append(dict(s["entry"]))
        save()

    try:
        try:
            yield 0.0, f"Preparing {record['dataset']} once for all trials", []
        except Finish:
            stopping = True
            record["stopped"] = "user"
        if not stopping:
            train.prepare(spec.base, prepared)
        while True:
            while not stopping and launched < spec.models and len(slots) < len(workers):
                i = next(k for k in range(len(workers)) if k not in slots)
                launched += 1
                trial = study.ask()
                name = trial_name(spec.name, launched)
                trial_spec, values = sample(trial, dims, spec.base, name)
                cpu = devices[i] == "cpu"
                if cpu:
                    trial_spec = replace(trial_spec, device="cpu")
                entry = {"number": launched, "name": name, "device": devices[i],
                         "state": "running", "value": None, "epoch_f1": None, "f1": None,
                         "epochs": 0, "params": values, "error": ""}
                record["trials"].append(entry)
                slots[i] = {"trial": trial, "job": None, "entry": entry, "done": 0.0}
                problem = train.check(trial_spec, trained_root)
                if not problem:
                    try:
                        slots[i]["job"] = workers[i].run("lib.learning.search:run_trial",
                                                         trial_spec, Path(trained_root),
                                                         threads if cpu else 0, prepared,
                                                         title=name)
                    except WorkerError as err:
                        problem = str(err)
                if problem:
                    end(i, "failed", error=problem)
                    continue
                events.append(dict(entry))
            if not slots:
                break
            for i in list(slots):
                s = slots[i]
                try:
                    step = next(s["job"])
                except StopIteration:
                    end(i, "complete")
                    continue
                except WorkerError as err:
                    end(i, "failed", error=str(err))
                    continue
                s["done"] = step[0]
                for row in step[2] if len(step) > 2 else ():
                    loss, f1 = row.get("validation"), row.get(OBJECTIVE)
                    s["entry"]["epochs"] = row["epoch"]
                    if isinstance(loss, (int, float)) and math.isfinite(loss):
                        best = s["entry"]["value"]
                        s["entry"]["value"] = loss if best is None else min(best, loss)
                    if isinstance(f1, (int, float)) and math.isfinite(f1):
                        best = s["entry"]["epoch_f1"]
                        s["entry"]["epoch_f1"] = f1 if best is None else max(best, f1)
                        s["trial"].report(f1, row["epoch"])
                    events.append({**s["entry"], "row": row})
                    # a model written already means train has ended: its last epoch came late
                    written = (Path(trained_root) / s["entry"]["name"]).is_dir()
                    if not stopping and not written and s["trial"].should_prune():
                        s["job"].close()            # cancelled: nothing of it is kept
                        end(i, "pruned")
                        break
            target = launched if stopping else spec.models
            best = _best_f1(record)
            text = (f"{ended} of {target} trials ended, {len(slots)} running"
                    + (f"   best {best['name']} F1 {best['f1']:.3f}" if best else ""))
            news, events = events, []
            try:
                yield (ended + sum(s["done"] for s in slots.values())) / target, text, news
            except Finish:          # no new trials; the running ones keep their best epoch
                stopping = True
                record["stopped"] = "user"
                for i in slots:
                    workers[i].finish()
        _thin(record, trained_root)
        save()
        best, best_f1 = _best(record), _best_f1(record)
        return {"study": str(folder / STUDY),
                "best": str(Path(trained_root) / best["name"]) if best else None,
                "best_f1": str(Path(trained_root) / best_f1["name"]) if best_f1 else None}
    finally:
        cancelled = bool(slots)
        for s in slots.values():                # cancelled: their partial folders go
            if s["job"] is not None:
                s["job"].close()
            s["entry"]["state"] = "cancelled"
        for w in workers:
            w.stop()
        shutil.rmtree(prepared, ignore_errors=True)
        if cancelled:
            record["stopped"] = "cancelled"
            _thin(record, trained_root)
            try:
                save()
            except (OSError, ValueError):
                pass
