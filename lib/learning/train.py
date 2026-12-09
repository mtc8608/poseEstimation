"""
lib/learning/train.py

Training a movement model (lib/learning/networks.py) on a dataset of windows
(lib/recordings/dataset.py), for the Train tab (interface/tabs/train_tab.py):

    TrainSpec    what to train: the dataset, the network and how
    torch_found  whether torch can be imported, without importing it
    datasets     the datasets that can be trained on, with their manifests
    trained      the trained models, with their config and metrics
    delete       deletes a dataset or trained model for good, only on the user's request
    check       what is wrong with a TrainSpec
    lr_at        the learning rate of a batch, by the spec's schedule (C.TRAIN_LR_SCHEDULES)
    train        trains, evaluates and writes a model; a job of the worker (lib/common/worker.py)
    prepare      writes a dataset's scaled arrays once, for the trials of a search to share

The features are built and scaled C.TRAIN_CHUNK_WINDOWS windows at a time, in place, and the
labels stay uint8 until a batch needs them, so a training holds about one copy of its data.
A search (lib/learning/search.py) builds them once with prepare; each trial maps those files
(train's prepared), so the trials at once share one copy in memory.

The loss of a window is, over its frames (not its padding): the binary cross-entropy of each
label, plus smooth times the squared change of each label's log-probability from the frame
before (cut at C.TRAIN_SMOOTH_TAU, the previous frame held fixed), plus progress times the
squared error of the progress where the frame has one. The features are scaled by the mean and
SD of the training frames. The learning rate is set before every batch by lr_at; Plateau cuts it
after an epoch whose loss has not improved for the spec's patience. After each epoch the Validation windows give the loss and its parts,
and, with a threshold per label tuned on them by the spec's rule, the scores of
metrics.epoch_scores (macro F1, AUROC, AUPRC, per level, AUPRC per label); the row also has the
learning rate and the epoch's seconds. The epoch with the least validation loss is kept (with no
validation windows, the last one). Training ends after the spec's epochs, or earlier: when the
validation loss has not beaten its best for early_stop epochs (0: never), or when the user
stops it (lib.common.worker.Finish, Worker.finish; the epoch under way is dropped). Either way
the kept epoch is evaluated and written; metrics.json says which ("stopped": "end", "early" or
"user") and how many epochs ran. Stopped before an epoch ended, nothing is written. Its thresholds are tuned on Validation (without it, the fixed
threshold for all) and hold on Test: both are evaluated with them (lib/learning/metrics.py).

On disk, in C.TRAINED_DIR/<name>/: model.pt (the network's weights); config.json (the kind, its
settings "net" (lib/learning/net_config.py), inputs, scaling, labels, the thresholds
{rule, min_precision, fixed, values} and the TrainSpec); history.csv (a row per epoch, written
as each ends); metrics.json (best epoch, why it stopped, the epochs run, the rows, the
evaluations); predictions.npz (per split
<split>_labels, _prob, _progress, _progress_true and _valid, (windows, frames, labels) or
(windows, frames), for the Results window). Written in ".<name>.partial" first and renamed when
done; an existing model is never overwritten, and the dataset is only read. Both are deleted
only by delete, from the Delete buttons of the Train tab; a model's results/ folder is written
later by lib/learning/results.py only.

torch is imported inside the job only, so the user interface can use the rest without it.
No user interface here. Fixed values are in constants.py.
"""

import csv
import importlib.util
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import read_json, write_json
from lib.common.worker import Finish
from lib.learning import features, metrics, net_config
from lib.recordings import dataset

MANIFEST = "manifest.json"
CONFIG = "config.json"
METRICS = "metrics.json"
WEIGHTS = "model.pt"
HISTORY = "history.csv"
PREDICTIONS = "predictions.npz"


@dataclass
class TrainSpec:
    name: str
    dataset: str                       # folder of the dataset
    kind: str = C.MODEL_KIND
    net: dict = field(default_factory=dict)    # the kind's settings (net_config); {} = defaults
    inputs: list = field(default_factory=lambda: list(C.MODEL_INPUTS_START))
    epochs: int = C.TRAIN_EPOCHS
    early_stop: int = C.TRAIN_EARLY_STOP            # epochs without a better validation loss
    batch: int = C.TRAIN_BATCH
    learning_rate: float = C.TRAIN_LEARNING_RATE
    lr_schedule: str = C.TRAIN_LR_SCHEDULE         # key of C.TRAIN_LR_SCHEDULES
    lr_warmup: int = C.TRAIN_LR_WARMUP             # epochs (cosine)
    lr_final: float = C.TRAIN_LR_FINAL             # share of learning_rate
    lr_rise: float = C.TRAIN_LR_RISE               # share of the steps (one-cycle)
    lr_factor: float = C.TRAIN_LR_FACTOR           # plateau cut
    lr_patience: int = C.TRAIN_LR_PATIENCE         # epochs (plateau)
    smooth: float = C.TRAIN_SMOOTH
    progress: float = C.TRAIN_PROGRESS
    device: str = C.TRAIN_DEVICES[0]
    seed: int = 0
    threshold_rule: str = C.TRAIN_THRESHOLD_RULE     # how each label's threshold is chosen
    min_precision: float = C.TRAIN_MIN_PRECISION     # of the rule "recall"
    fixed_threshold: float = C.TRAIN_THRESHOLD       # of the rule "fixed", and untunable labels


def torch_found() -> bool:
    return importlib.util.find_spec("torch") is not None


def _folders(root: Path, wanted: str) -> list[tuple[Path, dict]]:
    """(folder, its wanted file read) of the finished folders in root, by name."""
    out = []
    try:
        folders = sorted(p for p in Path(root).iterdir()
                         if p.is_dir() and not p.name.startswith("."))
    except FileNotFoundError:
        return out
    for p in folders:
        try:
            out.append((p, read_json(p / wanted)))
        except (OSError, ValueError):
            continue
    return out


def datasets(root: Path = C.DATASETS_DIR) -> list[tuple[Path, dict]]:
    """(folder, manifest) of each dataset of windows with labels in root."""
    return [(p, m) for p, m in _folders(root, MANIFEST) if m.get("nodes")]


def trained(root: Path = C.TRAINED_DIR) -> list[tuple[Path, dict, dict]]:
    """(folder, config, metrics or {}) of each trained model in root."""
    out = []
    for p, config in _folders(root, CONFIG):
        try:
            result = read_json(p / METRICS)
        except (OSError, ValueError):
            result = {}
        out.append((p, config, result))
    return out


def delete(folder: Path, roots=(C.DATASETS_DIR, C.TRAINED_DIR)):
    """
    Delete a dataset or trained model for good; it cannot be recovered. ValueError if folder
    is not one directly in roots, OSError if it cannot be deleted.
    """
    folder = Path(folder).resolve()
    if (folder.parent not in {Path(r).resolve() for r in roots} or not folder.is_dir()
            or folder.name.startswith(".")):
        raise ValueError(f"{folder} is not a dataset or trained model")
    shutil.rmtree(folder)


def check(spec: TrainSpec, root: Path = C.TRAINED_DIR) -> str:
    """What is wrong with spec, "" if nothing is."""
    problem = dataset.name_problem(spec.name, root)
    if problem:
        return problem
    if not (Path(spec.dataset) / MANIFEST).is_file():
        return "Dataset: pick one"
    if not (Path(spec.dataset) / f"{dataset.SPLITS[0]}.npz").is_file():
        return f"Dataset: no {C.DATASET_SPLITS[dataset.SPLITS[0]][0]} windows"
    if spec.kind not in C.MODEL_KINDS:
        return f"Network: one of {', '.join(C.MODEL_KINDS)}"
    problem = net_config.check(spec.kind, net_config.net_of(asdict(spec)))
    if problem:
        return problem
    if not spec.inputs:
        return "Inputs: tick at least one"
    if any(g not in C.MODEL_INPUTS for g in spec.inputs):
        return f"Inputs: of {', '.join(C.MODEL_INPUTS)}"
    if spec.device not in C.TRAIN_DEVICES:
        return f"Device: one of {', '.join(C.TRAIN_DEVICES)}"
    if not (spec.learning_rate > 0 and spec.smooth >= 0 and spec.progress >= 0):
        return "Learning rate above 0; weights 0 or more"
    if spec.early_stop < 0:
        return "Early-stop patience: 0 or more"
    if spec.lr_schedule not in C.TRAIN_LR_SCHEDULES:
        return f"Schedule: one of {', '.join(C.TRAIN_LR_SCHEDULES.values())}"
    if not (spec.lr_warmup >= 0 and 0 <= spec.lr_final <= 1 and 0 < spec.lr_rise < 1
            and 0 < spec.lr_factor < 1 and spec.lr_patience >= 1):
        return ("Warmup 0 or more; final rate from 0 to 1; rise and factor above 0 and below 1; "
                "patience 1 or more")
    if spec.threshold_rule not in C.TRAIN_THRESHOLD_RULES:
        return f"Thresholds: one of {', '.join(C.TRAIN_THRESHOLD_RULES.values())}"
    if not (0 <= spec.min_precision <= 1 and 0 <= spec.fixed_threshold <= 1):
        return "Min. precision and fixed threshold from 0 to 1"
    return ""


def lr_at(spec: TrainSpec, step: int, batches: int, cuts: int = 0) -> float:
    """
    The learning rate of batch step (from 0, over all epochs) of spec's schedule, with batches
    batches per epoch; cuts, the plateau cuts so far (plateau only). See C.TRAIN_LR_SCHEDULES.
    """
    rate, final = spec.learning_rate, spec.learning_rate * spec.lr_final
    steps = max(spec.epochs * batches, 1)

    def fall(f):            # cosine from rate (f = 0) to final (f = 1)
        return final + (rate - final) * (1 + math.cos(math.pi * min(max(f, 0.0), 1.0))) / 2

    if spec.lr_schedule == "cosine":
        warm = min(spec.lr_warmup * batches, steps)
        if step < warm:
            return rate * (step + 1) / warm
        return fall((step - warm) / max(steps - 1 - warm, 1))
    if spec.lr_schedule == "onecycle":
        start = rate / C.TRAIN_LR_ONECYCLE_DIV
        up = max(int(spec.lr_rise * steps), 1)
        if step < up:
            return rate + (start - rate) * (1 + math.cos(math.pi * step / up)) / 2
        return fall((step - up) / max(steps - 1 - up, 1))
    if spec.lr_schedule == "plateau":
        return max(rate * spec.lr_factor ** cuts, final)
    return rate


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def frames_in(spec_or_config, arrays) -> np.ndarray:
    """(N, m, F) unscaled features of a split's arrays for the network of spec_or_config."""
    streams = C.MODEL_GRAPH_STREAMS.get(spec_or_config["kind"])
    if streams:
        parts = [features.graph_features(g, arrays["state_deg"], arrays["world_m"],
                                         arrays["t_s"], spec_or_config["inputs"],
                                         arrays.get("root_bl"))
                 for g in streams]
        return np.concatenate([x.reshape(*x.shape[:-2], -1) for x in parts], axis=-1)
    return features.frame_features(arrays["state_deg"], arrays["world_m"], arrays["t_s"],
                                   spec_or_config["inputs"], arrays.get("root_bl"))


def _split_arrays(path: Path, config: dict):
    """(x unscaled, labels uint8, progress, valid) of a split's file; the features are built
    C.TRAIN_CHUNK_WINDOWS windows at a time, so no copy of the whole is made on the way."""
    with np.load(path) as a:
        raw = {k: a[k] for k in ("t_s", "world_m", "state_deg", "root_bl") if k in a}
        length, labels, progress = a["length"], a["labels"], a["progress"]
    n, m = raw["t_s"].shape[:2]
    valid = np.arange(m)[None, :] < length[:, None]
    step = C.TRAIN_CHUNK_WINDOWS
    x = None
    for s in range(0, n, step):
        part = frames_in(config, {k: v[s:s + step] for k, v in raw.items()})
        if x is None:
            x = np.empty((n, *part.shape[1:]), np.float32)
        x[s:s + step] = part
    if x is None:                       # no windows
        x = frames_in(config, raw)
    return x, labels, progress, valid


def _splits(folder: Path, config: dict):
    """(split, (x scaled, labels uint8, progress, valid), scaling) of each split the dataset
    has, one after the other; the scaling is that of the first, the training split."""
    scaling = None
    for split in dataset.SPLITS:
        path = folder / f"{split}.npz"
        if not path.is_file():
            continue
        x, labels, progress, valid = _split_arrays(path, config)
        if scaling is None:
            scaling = features.Scaling.of(x, valid)
        scaling.apply(x, valid, inplace=True)
        yield split, (x, labels, progress, valid), scaling


def _load(folder: Path, config: dict):
    """({split: (x scaled, labels uint8, progress, valid)}, scaling) of the dataset's splits."""
    data, scaling = {}, None
    for split, arrays, scaling in _splits(folder, config):
        data[split] = arrays
    return data, scaling


PREPARED = "prepared.json"
PREPARED_PARTS = ("x", "labels", "progress", "valid")


def _config(spec: TrainSpec, manifest: dict) -> dict:
    return {"kind": spec.kind, "net": net_config.net_of(asdict(spec)),
            "inputs": [g for g in C.MODEL_INPUTS if g in spec.inputs],
            "nodes": manifest["nodes"], "tree": manifest.get("tree", {})}


def _prepared_key(spec: TrainSpec, config: dict) -> dict:
    """What prepared arrays depend on: the dataset, the kind and the inputs."""
    return {"dataset": str(Path(spec.dataset).resolve()), "kind": config["kind"],
            "inputs": config["inputs"]}


def prepare(spec: TrainSpec, out: Path):
    """
    Write the scaled arrays of spec's dataset, for its kind and inputs, into out (made here,
    FileExistsError if it is there), split by split, as .npy files with PREPARED: train(spec,
    prepared=out) maps them instead of building them, so trials at once share one copy in
    memory (lib.learning.search). The caller deletes out.
    """
    config = _config(spec, read_json(Path(spec.dataset) / MANIFEST))
    out = Path(out)
    out.mkdir(parents=True)
    scaling, splits = None, []
    for split, arrays, scaling in _splits(Path(spec.dataset), config):
        for part, value in zip(PREPARED_PARTS, arrays):
            np.save(out / f"{split}_{part}.npy", value)
        splits.append(split)
        del arrays
    write_json(out / PREPARED, {**_prepared_key(spec, config), "splits": splits,
                                "scaling": asdict(scaling)})


def _open(prepared: Path, spec: TrainSpec, config: dict):
    """(data, scaling) as _load gives them, mapped from the files prepare wrote (copy on
    write: nothing is written back, the pages are shared). ValueError if they are of another
    dataset, kind or inputs."""
    info = read_json(Path(prepared) / PREPARED)
    if {k: info.get(k) for k in ("dataset", "kind", "inputs")} != _prepared_key(spec, config):
        raise ValueError(f"{prepared} holds another dataset, kind or inputs")
    data = {split: tuple(np.load(Path(prepared) / f"{split}_{part}.npy", mmap_mode="c")
                         for part in PREPARED_PARTS) for split in info["splits"]}
    return data, features.Scaling(**info["scaling"])


def _device(name: str):
    import torch
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("Device: torch sees no CUDA device")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def _losses(logits, progress, y, p_true, mask, spec: TrainSpec):
    """(total, label, smoothing, progress) losses of a batch, means over the frames that count."""
    import torch
    f = torch.nn.functional
    m = mask.float()
    frames = m.sum().clamp(min=1)
    bce = f.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(-1)
    label = (bce * m).sum() / frames
    log_p = f.logsigmoid(logits)
    step = (log_p[:, 1:] - log_p[:, :-1].detach()).abs().clamp(max=C.TRAIN_SMOOTH_TAU) ** 2
    pair = m[:, 1:] * m[:, :-1]
    smooth = (step.mean(-1) * pair).sum() / pair.sum().clamp(min=1)
    has = torch.isfinite(p_true) & mask[..., None]
    err = torch.where(has, progress - torch.nan_to_num(p_true), torch.zeros_like(progress))
    prog = (err ** 2).sum() / has.sum().clamp(min=1)
    return label + spec.smooth * smooth + spec.progress * prog, label, smooth, prog


def _run(net, x, device, batch: int):
    """Label probabilities and progress of all windows of x, (N, m, L) each, numpy."""
    import torch
    probs, progs = [], []
    net.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            logits, prog = net(torch.from_numpy(x[s:s + batch]).to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            progs.append(prog.cpu().numpy())
    return np.concatenate(probs), np.concatenate(progs)


LOSS_PARTS = ("", "_label", "_smooth", "_progress")     # total, then its parts, as _losses


def _validate(net, data, device, spec: TrainSpec):
    """(loss and its parts as LOSS_PARTS, label probabilities (N, m, L), progress (N, m, L))
    of a split, in one pass; the losses are means over its frames."""
    import torch
    x, y, p, valid = data
    sums, frames, probs, progs = np.zeros(len(LOSS_PARTS)), 0, [], []
    net.eval()
    with torch.no_grad():
        for s in range(0, len(x), spec.batch):
            mask = torch.from_numpy(valid[s:s + spec.batch]).to(device)
            logits, prog = net(torch.from_numpy(x[s:s + spec.batch]).to(device))
            parts = _losses(logits, prog,
                            torch.from_numpy(y[s:s + spec.batch]).to(device).float(),
                            torch.from_numpy(p[s:s + spec.batch]).to(device), mask, spec)
            n = int(mask.sum())
            sums += np.array([float(v) for v in parts]) * n
            frames += n
            probs.append(torch.sigmoid(logits).cpu().numpy())
            progs.append(prog.cpu().numpy())
    return sums / max(frames, 1), np.concatenate(probs), np.concatenate(progs)


def _thresholds(spec: TrainSpec, true, prob) -> np.ndarray:
    return metrics.tune_thresholds(true, prob, spec.threshold_rule, spec.min_precision,
                                   spec.fixed_threshold)


class _History:
    """The epochs' rows, also appended to history.csv as they come (one column per key of
    the first row, empty where a value is None)."""

    def __init__(self, path: Path):
        self.path, self.rows, self.columns = path, [], None

    def add(self, row: dict):
        self.rows.append(row)
        first = self.columns is None
        if first:
            self.columns = list(row)
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, self.columns, restval="", extrasaction="ignore")
            if first:
                writer.writeheader()
            writer.writerow({k: "" if v is None else v for k, v in row.items()})


# ----------------------------------------------------------------------------
# The job
# ----------------------------------------------------------------------------
def train(spec: TrainSpec, root: Path = C.TRAINED_DIR, prepared: Path | None = None):
    """
    Generator of (fraction done, text[, [epoch dict]]) that trains the model of spec, writes it
    in root and returns its folder. An epoch dict has epoch, train and validation (loss, None
    without validation windows). ValueError if spec is not right (check). Finish thrown in
    ends the training early and keeps the best epoch so far. prepared: a folder written by
    prepare for spec's dataset, kind and inputs, mapped instead of reading the dataset.
    """
    problem = check(spec, root)
    if problem:
        raise ValueError(problem)
    import torch
    from lib.learning import networks

    folder = Path(spec.dataset)
    manifest = read_json(folder / MANIFEST)
    config = _config(spec, manifest)
    yield 0.0, f"Reading {folder.name}"
    data, scaling = (_load(folder, config) if prepared is None
                     else _open(prepared, spec, config))
    train_split = dataset.SPLITS[0]
    x, y, p, valid = data[train_split]
    validation = data.get("validation")
    if validation is not None and not len(validation[0]):
        validation = None

    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    device = _device(spec.device)
    net = networks.build(config).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=spec.learning_rate)
    batches = -(-len(x) // spec.batch)
    best, best_loss = None, np.inf
    cuts, calm, plateau_best = 0, 0, np.inf     # plateau: cuts so far, epochs without a gain
    since_best, stopped = 0, "end"              # epochs since the kept one; why it ended

    final = Path(root) / spec.name
    partial = Path(root) / f".{spec.name}{C.DATASET_PARTIAL}"
    Path(root).mkdir(parents=True, exist_ok=True)
    partial.mkdir()           # FileExistsError if another one is being written
    history = _History(partial / HISTORY)
    try:
        try:
            for epoch in range(1, spec.epochs + 1):
                start = time.monotonic()
                net.train()
                order = rng.permutation(len(x))
                sums, frames = np.zeros(len(LOSS_PARTS)), 0
                for b in range(batches):
                    pick = order[b * spec.batch:(b + 1) * spec.batch]
                    for group in optimiser.param_groups:
                        group["lr"] = lr_at(spec, (epoch - 1) * batches + b, batches, cuts)
                    mask = torch.from_numpy(valid[pick]).to(device)
                    logits, prog = net(torch.from_numpy(x[pick]).to(device))
                    parts = _losses(logits, prog, torch.from_numpy(y[pick]).to(device).float(),
                                    torch.from_numpy(p[pick]).to(device), mask, spec)
                    optimiser.zero_grad()
                    parts[0].backward()
                    optimiser.step()
                    n = int(mask.sum())
                    sums += np.array([v.item() for v in parts]) * n
                    frames += n
                    if b % C.TRAIN_YIELD_BATCHES == 0:
                        yield ((epoch - 1 + b / batches) / spec.epochs,
                               f"Epoch {epoch} / {spec.epochs}   batch {b + 1} / {batches}   "
                               f"on {device.type}")
                row = {"epoch": epoch, "best": False}
                row.update({f"train{s}": v for s, v in zip(LOSS_PARTS, sums / max(frames, 1))})
                if validation is not None:
                    yield epoch / spec.epochs, f"Epoch {epoch} / {spec.epochs}   validating"
                    losses, probs, _ = _validate(net, validation, device, spec)
                    row.update({f"validation{s}": v for s, v in zip(LOSS_PARTS, losses)})
                    vy = validation[1][validation[3]].astype(np.float32)
                    vv = probs[validation[3]]
                    scores = metrics.epoch_scores(vy, vv, config["nodes"],
                                                  _thresholds(spec, vy, vv))
                    row.update({f"validation_{k}": v for k, v in scores.items()})
                else:
                    row.update({f"validation{s}": None for s in LOSS_PARTS})
                row["lr"] = optimiser.param_groups[0]["lr"]
                row["seconds"] = time.monotonic() - start
                score = row["validation"] if validation is not None else -epoch
                if score < best_loss:
                    best_loss, best = score, {k: v.detach().cpu().clone()
                                              for k, v in net.state_dict().items()}
                    row["best"] = True
                history.add(row)
                since_best = 0 if row["best"] else since_best + 1
                watched = row["validation"] if validation is not None else row["train"]
                if watched < plateau_best:
                    plateau_best, calm = watched, 0
                else:
                    calm += 1
                    if calm >= spec.lr_patience:
                        cuts, calm = cuts + 1, 0
                yield (epoch / spec.epochs,
                       f"Epoch {epoch} / {spec.epochs}   train {row['train']:.4f}" +
                       (f"   validation {row['validation']:.4f}" if validation is not None else "")
                       + f"   lr {row['lr']:.3g}   {row['seconds']:.1f} s",
                       [row])
                if spec.early_stop and validation is not None and since_best >= spec.early_stop:
                    stopped = "early"
                    break
        except Finish:          # the user stopped it: the epoch under way is dropped
            if best is None:
                raise ValueError("Stopped before the first epoch ended; nothing to keep") from None
            stopped = "user"

        net.load_state_dict(best)
        best_epoch = max((r["epoch"] for r in history.rows if r["best"]), default=spec.epochs)
        outputs = {}            # split -> (labels, probabilities, progress, true progress, valid)
        for split in dataset.SPLITS[1:]:
            if split not in data or not len(data[split][0]):
                continue
            try:
                yield 1.0, f"Evaluating {C.DATASET_SPLITS[split][0]}" + {
                    "end": "", "early": f"   stopped early, kept epoch {best_epoch}",
                    "user": f"   stopped, kept epoch {best_epoch}"}[stopped]
            except Finish:      # stopping now changes nothing: it is being written
                pass
            xs, ys, ps, vs = data[split]
            probs, progs = _run(net, xs, device, spec.batch)
            outputs[split] = (ys, probs, progs, ps, vs)
        tuned = "validation" in outputs
        if tuned:
            ys, probs, _, _, vs = outputs["validation"]
            values = _thresholds(spec, ys[vs].astype(np.float32), probs[vs])
        else:                   # nothing to tune on
            values = np.full(len(config["nodes"]), spec.fixed_threshold)
        results = {split: metrics.evaluate(ys[vs].astype(np.float32), probs[vs],
                                           config["nodes"], values)
                   for split, (ys, probs, _, _, vs) in outputs.items()}
        np.savez_compressed(partial / PREDICTIONS, **{
            f"{split}_{key}": value for split, (ys, probs, progs, ps, vs) in outputs.items()
            for key, value in (("labels", ys.astype(bool)), ("prob", probs.astype(np.float16)),
                               ("progress", progs.astype(np.float16)),
                               ("progress_true", ps.astype(np.float16)), ("valid", vs))})

        torch.save(net.state_dict(), partial / WEIGHTS)
        write_json(partial / CONFIG, {
            **config, "scaling": asdict(scaling),
            "receptive_frames": networks.receptive_frames(config),
            "thresholds": {"rule": spec.threshold_rule if tuned else "fixed",
                           "min_precision": spec.min_precision,
                           "fixed": spec.fixed_threshold, "values": values.tolist()},
            "window_s": manifest.get("window_s"), "dataset": folder.name,
            "created": datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__, "device": device.type, "spec": asdict(spec)})
        write_json(partial / METRICS, {"best_epoch": best_epoch, "stopped": stopped,
                                       "epochs_run": len(history.rows),
                                       "history": history.rows, "results": results})
        if final.exists():
            raise ValueError(f"Name: {spec.name} exists already")
        os.rename(partial, final)
        return final
    except BaseException:     # also when the job is cancelled
        shutil.rmtree(partial, ignore_errors=True)
        raise
