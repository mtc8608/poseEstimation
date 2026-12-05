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
    train        trains, evaluates and writes a model; a job of the worker (lib/common/worker.py)

The loss of a window is, over its frames (not its padding): the binary cross-entropy of each
label, plus smooth times the squared change of each label's log-probability from the frame
before (cut at C.TRAIN_SMOOTH_TAU, the previous frame held fixed), plus progress times the
squared error of the progress where the frame has one. The features are scaled by the mean and
SD of the training frames. The epoch with the least validation loss is kept (with no
validation windows, the last one), then evaluated on Validation and Test (lib/learning/metrics.py).

On disk, in C.TRAINED_DIR/<name>/: model.pt (the network's weights), config.json (the network,
its inputs, scaling, labels and the TrainSpec) and metrics.json (the loss per epoch and the
evaluations). Written in ".<name>.partial" first and renamed when done; an existing model is
never overwritten, and the dataset is only read. Both are deleted only by delete, from the
Delete buttons of the Train tab.

torch is imported inside the job only, so the user interface can use the rest without it.
No user interface here. Fixed values are in constants.py.
"""

import importlib.util
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import constants as C
from lib.common.values import read_json, write_json
from lib.learning import features, metrics
from lib.recordings import dataset

MANIFEST = "manifest.json"
CONFIG = "config.json"
METRICS = "metrics.json"
WEIGHTS = "model.pt"


@dataclass
class TrainSpec:
    name: str
    dataset: str                       # folder of the dataset
    kind: str = C.MODEL_KIND
    channels: int = C.MODEL_CHANNELS
    layers: int = C.MODEL_LAYERS
    kernel: int = C.MODEL_KERNEL
    dropout: float = C.MODEL_DROPOUT
    inputs: list = field(default_factory=lambda: list(C.MODEL_INPUTS_START))
    epochs: int = C.TRAIN_EPOCHS
    batch: int = C.TRAIN_BATCH
    learning_rate: float = C.TRAIN_LEARNING_RATE
    smooth: float = C.TRAIN_SMOOTH
    progress: float = C.TRAIN_PROGRESS
    device: str = C.TRAIN_DEVICES[0]
    seed: int = 0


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
    if spec.kind != "gcn" and not spec.inputs:
        return "Inputs: tick at least one"
    if any(g not in C.MODEL_INPUTS for g in spec.inputs):
        return f"Inputs: of {', '.join(C.MODEL_INPUTS)}"
    if spec.device not in C.TRAIN_DEVICES:
        return f"Device: one of {', '.join(C.TRAIN_DEVICES)}"
    if not (0 <= spec.dropout < 1 and spec.learning_rate > 0 and spec.smooth >= 0
            and spec.progress >= 0):
        return "Dropout below 1; learning rate above 0; weights 0 or more"
    return ""


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def frames_in(spec_or_config, arrays) -> np.ndarray:
    """(N, m, F) unscaled features of a split's arrays for the network of spec_or_config."""
    kind = spec_or_config["kind"]
    if kind == "gcn":
        x = features.node_features(arrays["world_m"], arrays["t_s"])
        return x.reshape(*x.shape[:-2], -1)
    return features.frame_features(arrays["state_deg"], arrays["world_m"], arrays["t_s"],
                                   spec_or_config["inputs"])


def _load(folder: Path, config: dict) -> dict:
    """split -> (x unscaled, labels, progress, valid) of the splits the dataset has."""
    out = {}
    for split in dataset.SPLITS:
        path = folder / f"{split}.npz"
        if not path.is_file():
            continue
        with np.load(path) as a:
            arrays = {k: a[k] for k in ("length", "t_s", "world_m", "state_deg", "labels",
                                        "progress")}
        valid = np.arange(arrays["t_s"].shape[1])[None, :] < arrays["length"][:, None]
        out[split] = (frames_in(config, arrays), arrays["labels"].astype(np.float32),
                      arrays["progress"], valid)
    return out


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


def _split_loss(net, data, device, spec: TrainSpec) -> float:
    import torch
    x, y, p, valid = data
    total, frames = 0.0, 0
    net.eval()
    with torch.no_grad():
        for s in range(0, len(x), spec.batch):
            mask = torch.from_numpy(valid[s:s + spec.batch]).to(device)
            logits, prog = net(torch.from_numpy(x[s:s + spec.batch]).to(device))
            loss = _losses(logits, prog, torch.from_numpy(y[s:s + spec.batch]).to(device),
                           torch.from_numpy(p[s:s + spec.batch]).to(device), mask, spec)[0]
            n = int(mask.sum())
            total, frames = total + float(loss) * n, frames + n
    return total / max(frames, 1)


# ----------------------------------------------------------------------------
# The job
# ----------------------------------------------------------------------------
def train(spec: TrainSpec, root: Path = C.TRAINED_DIR):
    """
    Generator of (fraction done, text[, [epoch dict]]) that trains the model of spec, writes it
    in root and returns its folder. An epoch dict has epoch, train and validation (loss, None
    without validation windows). ValueError if spec is not right (check).
    """
    problem = check(spec, root)
    if problem:
        raise ValueError(problem)
    import torch
    from lib.learning import networks

    folder = Path(spec.dataset)
    manifest = read_json(folder / MANIFEST)
    config = {"kind": spec.kind, "channels": spec.channels, "layers": spec.layers,
              "kernel": spec.kernel, "dropout": spec.dropout,
              "inputs": [g for g in C.MODEL_INPUTS if g in spec.inputs],
              "nodes": manifest["nodes"], "tree": manifest.get("tree", {})}
    yield 0.0, f"Reading {folder.name}"
    data = _load(folder, config)
    train_split = dataset.SPLITS[0]
    x, y, p, valid = data[train_split]
    scaling = features.Scaling.of(x, valid)
    data = {k: (scaling.apply(v[0], v[3]), *v[1:]) for k, v in data.items()}
    x = data[train_split][0]
    validation = data.get("validation")
    if validation is not None and not len(validation[0]):
        validation = None

    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    device = _device(spec.device)
    net = networks.build(config).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=spec.learning_rate)
    batches = -(-len(x) // spec.batch)
    history, best, best_loss = [], None, np.inf

    final = Path(root) / spec.name
    partial = Path(root) / f".{spec.name}{C.DATASET_PARTIAL}"
    Path(root).mkdir(parents=True, exist_ok=True)
    partial.mkdir()           # FileExistsError if another one is being written
    try:
        for epoch in range(1, spec.epochs + 1):
            net.train()
            order = rng.permutation(len(x))
            total, frames = 0.0, 0
            for b in range(batches):
                pick = order[b * spec.batch:(b + 1) * spec.batch]
                mask = torch.from_numpy(valid[pick]).to(device)
                logits, prog = net(torch.from_numpy(x[pick]).to(device))
                loss = _losses(logits, prog, torch.from_numpy(y[pick]).to(device),
                               torch.from_numpy(p[pick]).to(device), mask, spec)[0]
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                n = int(mask.sum())
                total, frames = total + float(loss) * n, frames + n
                if b % C.TRAIN_YIELD_BATCHES == 0:
                    yield ((epoch - 1 + b / batches) / spec.epochs,
                           f"Epoch {epoch} / {spec.epochs}   batch {b + 1} / {batches}   "
                           f"on {device.type}")
            row = {"epoch": epoch, "train": total / max(frames, 1),
                   "validation": (_split_loss(net, validation, device, spec)
                                  if validation is not None else None)}
            history.append(row)
            score = row["validation"] if validation is not None else -epoch
            if score < best_loss:
                best_loss, best = score, {k: v.detach().cpu().clone()
                                          for k, v in net.state_dict().items()}
                row["best"] = True
            yield (epoch / spec.epochs,
                   f"Epoch {epoch} / {spec.epochs}   train {row['train']:.4f}" +
                   (f"   validation {row['validation']:.4f}" if validation is not None else ""),
                   [row])

        net.load_state_dict(best)
        best_epoch = max((r["epoch"] for r in history if r.get("best")), default=spec.epochs)
        results = {}
        for split in dataset.SPLITS[1:]:
            if split not in data or not len(data[split][0]):
                continue
            yield 1.0, f"Evaluating {C.DATASET_SPLITS[split][0]}"
            xs, ys, _, vs = data[split]
            probs, _ = _run(net, xs, device, spec.batch)
            results[split] = metrics.evaluate(ys[vs], probs[vs], config["nodes"])

        torch.save(net.state_dict(), partial / WEIGHTS)
        write_json(partial / CONFIG, {
            **config, "scaling": asdict(scaling),
            "receptive_frames": networks.receptive_frames(config),
            "window_s": manifest.get("window_s"), "dataset": folder.name,
            "created": datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__, "device": device.type, "spec": asdict(spec)})
        write_json(partial / METRICS, {"best_epoch": best_epoch, "history": history,
                                       "results": results})
        if final.exists():
            raise ValueError(f"Name: {spec.name} exists already")
        os.rename(partial, final)
        return final
    except BaseException:     # also when the job is cancelled
        shutil.rmtree(partial, ignore_errors=True)
        raise
