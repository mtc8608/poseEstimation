"""
interface/processes/results_process.py

The pages of the Results window (interface/components/results_window.py), drawn in a process
of their own, one per window, as plot_process draws the Plots window:

    PAGES  page key (C.RESULTS_PAGES) -> its function, which draws on a matplotlib Figure
    draw   one page of a trained model (lib.learning.results.Run) for a View, as RGB bytes
    serve  draws what the window asks for, and computes the intervals it asks for

The pages follow ECG_Classifier_V2's models_vis.py: summary (the model, its thresholds, its
scores with their intervals), history (the rows of history.csv), rocpr (plotRocPrGrid),
calibration (plotCalibration), confusion (plotConfusion, and the level's confusion of the
decoded labels), prevalence (plotPrevalencePerformance), timeline (plotHeatMap) and progress
(the error of the predicted phase progress). All text is sized relative to the base text
size the window asks for (_pt); the axes' own text is that size. Figure, never pyplot. Nothing here may import
Tkinter or torch.
"""

import math
import textwrap

import numpy as np
from matplotlib import colormaps, rc_context, rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

import constants as C
import settings
from lib.learning import metrics, net_config, results


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _grid(fig, n: int):
    """n axes in a grid that suits the figure's shape; the spare ones hidden."""
    w, h = fig.bbox.width, fig.bbox.height      # a Figure or a SubFigure
    cols = max(1, min(n, round(math.sqrt(n * w / h))))
    rows = math.ceil(n / cols)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return axes[:n]


def _pt(share: float) -> float:
    """A share of the base text size of the page being drawn, points."""
    return share * rcParams["font.size"]


def _small(n: int) -> float:
    """Font size for panels of n labels: the base size, smaller for many."""
    return _pt(1.0 if n <= 8 else 0.85 if n <= 20 else 0.7)


def _empty(fig, text: str):
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=_pt(1.2))


class _Data:
    """What the pages of one View need, computed once per View."""

    def __init__(self, run: results.Run, view: results.View):
        self.run, self.view = run, view
        self.part = run.splits.get(view.split)
        self.cols = run.columns(view)
        self.names = [run.names[k] for k in self.cols]
        self.thr = run.thresholds(view)
        self._evaluation = None
        # the labels with frames in this split, by their place in cols; the others are named
        self.present = [i for i, k in enumerate(self.cols)
                        if self.part is not None and self.part["labels"][:, k].any()]
        self.absent = [self.short(self.names[i]) for i in range(len(self.cols))
                       if i not in self.present]

    def short(self, name: str) -> str:
        """A label's name as the view shows it: without its parent when the view has one, else
        with the label above it, if any."""
        if self.view.parent and name.startswith(self.view.parent + " > "):
            return name[len(self.view.parent) + 3:]
        return " > ".join(name.split(" > ")[-2:])

    def missing(self, fig) -> str:
        """Lines naming the labels of the view without frames in its split, as wide as fig."""
        if not self.absent:
            return ""
        return textwrap.fill(f"Not in {C.DATASET_SPLITS[self.view.split][0]}: "
                             + ", ".join(self.absent),
                             max(20, int(fig.bbox.width / (0.6 * _pt(0.85) * fig.dpi / 72))))

    @property
    def true(self):
        return self.part["labels"][:, self.cols]

    @property
    def prob(self):
        return self.part["prob"][:, self.cols]

    def evaluation(self) -> dict:
        if self._evaluation is None:
            self._evaluation = metrics.evaluate(self.part["labels"], self.part["prob"],
                                                self.run.nodes, self.thr)
        return self._evaluation


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def summary(fig, d: _Data):
    run, config = d.run, d.run.config
    spec, kind = config.get("spec", {}), config.get("kind")
    try:
        changed = net_config.changes(kind, net_config.net_of(config))
    except (KeyError, TypeError):
        changed = ["?"]
    saved = config.get("thresholds", {})
    best = next((int(r["epoch"]) for r in reversed(run.history) if r.get("best")), "?")
    e = d.evaluation()
    lines = [
        f"{run.folder.name}: {C.MODEL_KINDS.get(kind, '?')}, the convolutions see "
        f"{config.get('receptive_frames')} frames; inputs {', '.join(config.get('inputs', []))}",
        "settings: " + ("; ".join(changed) if changed else "the defaults"),
        f"{spec.get('epochs')} epochs (kept: {best}) on {config.get('device')}, dataset "
        f"{config.get('dataset')}, {config.get('created', '')}",
        f"thresholds: {C.TRAIN_THRESHOLD_RULES.get(d.view.rule, d.view.rule)}"
        + ("" if run.is_saved_rule(d.view) else
           f" (retuned on Validation; the model's own: "
           f"{C.TRAIN_THRESHOLD_RULES.get(saved.get('rule'), '?')})"),
        f"{C.DATASET_SPLITS[d.view.split][0]}, all {len(run.names)} labels: {e['frames']} "
        f"frames, macro F1 "
        f"{e['macro_f1']:.3f}, AUROC {e['macro_auroc'] or 0:.3f}, AUPRC "
        f"{e['macro_auprc'] or 0:.3f}; per level (decoded as on Replay): " + "; ".join(
            f"{C.RESULTS_LEVEL_NAMES[int(k) - 1] if int(k) <= len(C.RESULTS_LEVEL_NAMES) else k}"
            f" accuracy {v.get('accuracy', 0):.3f}, F1 {v['macro_f1']:.3f}"
            for k, v in e["levels"].items())]
    top = fig.add_axes((0.01, 0.80, 0.98, 0.19))
    top.axis("off")
    top.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=_pt(1.0), wrap=True)

    boot = results.cached_bootstrap(run, d.view)
    table = fig.add_axes((0.01, 0.01, 0.98, 0.77))
    table.axis("off")
    head = ["label", "frames", "threshold", "AUROC", "AUPRC", "F1", "precision", "recall"]
    rows = []

    def value(r, m):
        v = r.get(m)
        if v is None or not r.get("support", r.get("frames")):
            return "-"
        if boot is None or r.get(f"{m}_lo") is None:
            return f"{v:.3f}"
        return f"{v:.3f} [{r[f'{m}_lo']:.3f}, {r[f'{m}_hi']:.3f}]"
    if boot is not None:
        for r, k in zip(boot["labels"], d.cols):
            rows.append([d.short(r["name"]), r["support"], f"{d.thr[k]:.3f}",
                         *(value(r, m) for m in metrics.METRICS)])
        for name in ("macro", "micro"):
            r = boot[name]
            rows.append([name, r["support"], "", *(value(r, m) for m in metrics.METRICS)])
    else:
        for k, name in zip(d.cols, d.names):
            v = e["labels"][name]
            rows.append([d.short(name), v["frames"], f"{d.thr[k]:.3f}",
                         *(value(v, m) for m in metrics.METRICS)])
    title = (f"{len(d.cols)} labels" + (" with 95 % intervals over resampled windows"
                                        if boot is not None else
                                        "; Compute intervals adds their intervals"))
    table.set_title(title, fontsize=_pt(1.0), loc="left")
    if rows:
        t = table.table(cellText=rows, colLabels=head, loc="upper left", cellLoc="left",
                        colWidths=[0.17, 0.06, 0.07] + [0.136] * 5)
        t.auto_set_font_size(False)
        t.set_fontsize(_small(len(rows)))
        t.scale(1, min(1.4, 0.77 * fig.bbox.height / 18 / (len(rows) + 1)))


def history(fig, d: _Data):
    rows = d.run.history
    if not rows:
        _empty(fig, "No history.csv")
        return
    epoch = [r["epoch"] for r in rows]
    axes = fig.subplots(2, 2).ravel()

    def series(ax, key, **style):
        y = [r.get(key) for r in rows]
        if any(isinstance(v, float) for v in y):
            ax.plot(epoch, [v if isinstance(v, float) else np.nan for v in y], **style)
    for split, colour in C.TRAIN_PLOT_COLOURS.items():
        for part, dash in zip(("", "_label", "_smooth", "_progress"),
                              ("-", "--", ":", "-.")):
            series(axes[0], split + part, color=colour, linestyle=dash,
                   label=f"{split}{part.replace('_', ' ')}")
    axes[0].set_title("Loss")
    for depth, colour in enumerate(C.TRAIN_PLOT_LEVEL_COLOURS, start=1):
        series(axes[1], f"validation_level{depth}_macro_auprc", color=colour, linewidth=2,
               label=f"level {depth} AUPRC")
        series(axes[1], f"validation_level{depth}_macro_f1", color=colour, linestyle="--",
               label=f"level {depth} F1")
    axes[1].set_title("Validation, macro per level")
    for i, name in enumerate(d.names):
        series(axes[2], f"validation_auprc:{name}", linewidth=1,
               color=C.PLOT_PALETTE[i % len(C.PLOT_PALETTE)], label=d.short(name))
    axes[2].set_title("Validation AUPRC per label")
    series(axes[3], "lr", color="black", label="learning rate")
    axes[3].set_yscale("log")
    axes[3].set_title("Learning rate (black) and seconds per epoch (grey)")
    twin = axes[3].twinx()
    series(twin, "seconds", color="grey")
    kept = [r["epoch"] for r in rows if r.get("best")]
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if kept:
            ax.axvline(kept[-1], color="grey", linestyle=":")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    for ax in axes[:3]:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=_small(len(d.names)), ncol=2)


def rocpr(fig, d: _Data):
    found = metrics.curves(d.true, d.prob)
    shown = [i for i in d.present if found[i] is not None]
    axes = _grid(fig, len(shown) + 1)
    size = _small(len(shown))
    for ax, i in zip(axes, shown):
        c = found[i]
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
        ax.plot(c["fpr"], c["tpr"], lw=1.4, label="ROC (x FPR, y TPR)")
        ax.plot(c["recall"], c["precision"], lw=1.4, label="PR (x recall, y precision)")
        ax.set_title(f"{d.short(d.names[i])}\nAUROC {c['auroc']:.2f} AUPRC {c['auprc']:.2f}",
                     fontsize=size)
    if shown:
        axes[0].legend(fontsize=size, loc="lower right")
    if d.absent:
        fig.suptitle(d.missing(fig), fontsize=_pt(0.85))
    ax = axes[-1]                       # micro and macro, as plotRocPrGrid
    ok = [i for i, c in enumerate(found) if c is not None]
    if ok:
        from sklearn.metrics import precision_recall_curve, roc_curve
        t, p = d.true[:, ok], d.prob[:, ok]
        fpr, tpr, _ = roc_curve(t.ravel(), p.ravel())
        ax.plot(fpr, tpr, "b-", lw=2, label="ROC micro")
        grid = np.linspace(0, 1, 201)
        ax.plot(grid, np.mean([np.interp(grid, found[i]["fpr"], found[i]["tpr"]) for i in ok],
                              axis=0), "r--", lw=2, label="ROC macro")
        precision, recall, _ = precision_recall_curve(t.ravel(), p.ravel())
        ax.plot(recall, precision, "g-", lw=2, label="PR micro")
        ax.legend(fontsize=size)
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
    ax.set_title("The labels shown, together", fontsize=size)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.tick_params(labelsize=size)
        ax.grid(alpha=0.3)


def calibration(fig, d: _Data):
    axes = _grid(fig, len(d.present))
    size = _small(len(d.present))
    for ax, k in zip(axes, d.present):
        t, p = d.true[:, k], d.prob[:, k]
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        mean, share = metrics.calibration(t, p)
        ax.plot(mean, share, "o-", markersize=3, lw=1.2)
        ax.set_title(f"{d.short(d.names[k])}\nECE {metrics.ece(t, p):.3f}", fontsize=size)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=size)
        ax.grid(alpha=0.3)
    if len(axes):
        axes[0].set_xlabel("mean predicted", fontsize=size)
        axes[0].set_ylabel("share true", fontsize=size)
    if d.absent:
        fig.suptitle(d.missing(fig), fontsize=_pt(0.85))


def confusion(fig, d: _Data):
    left, right = fig.subfigures(1, 2, width_ratios=(1.2, 1))
    axes = _grid(left, len(d.cols))
    size = _small(len(d.cols))
    pred = d.prob >= d.thr[d.cols]
    for k, (ax, name) in enumerate(zip(axes, d.names)):
        t = d.true[:, k]
        m = np.array([[np.sum(~t & ~pred[:, k]), np.sum(~t & pred[:, k])],
                      [np.sum(t & ~pred[:, k]), np.sum(t & pred[:, k])]])
        ax.imshow(m, cmap="Blues")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=size,
                    color="white" if v > m.max() / 2 else "black")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(d.short(name), fontsize=size)
    left.suptitle("Per label at its threshold (rows: true no / yes; columns: predicted)",
                  fontsize=_pt(1.0))
    level = d.evaluation()["levels"].get(str(d.view.level), {})
    if "confusion" not in level:
        return
    full = np.asarray(level["confusion"])          # rows: labels of the level, last column none
    names = level["labels"]
    rows = [names.index(n) for n in d.names]
    others = [i for i in range(len(names)) if i not in rows]
    m = np.column_stack([full[rows][:, rows], full[rows][:, others].sum(axis=1),
                         full[rows][:, -1]])
    ax = right.subplots()
    ax.imshow(m / np.maximum(m.sum(axis=1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    columns = [d.short(n) for n in d.names] + ["other", "none"]
    ax.set_xticks(range(len(columns)), columns, rotation=90, fontsize=size)
    ax.set_yticks(range(len(rows)), [d.short(n) for n in d.names], fontsize=size)
    if len(rows) <= 20:
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=0.9 * size)
    ax.set_title(f"Level {d.view.level} decoded as on Replay (rows: true; share per row)",
                 fontsize=_pt(1.0))


def prevalence(fig, d: _Data):
    boot = results.cached_bootstrap(d.run, d.view)
    ax = fig.subplots()
    if boot is not None:
        rows = [r for r in boot["labels"] if r["auprc"] is not None]
        x = [r["support"] for r in rows]
        y = [r["auprc"] for r in rows]
        err = [[r["auprc"] - (r["auprc_lo"] or r["auprc"]) for r in rows],
               [(r["auprc_hi"] or r["auprc"]) - r["auprc"] for r in rows]]
        ax.errorbar(x, y, yerr=err, fmt="o", capsize=3, color="steelblue")
        macro = boot["macro"]["auprc"]
        names = [r["name"] for r in rows]
        ax.set_title("AUPRC against positive frames, with 95 % intervals")
    else:
        e = d.evaluation()["labels"]
        names = [n for n in d.names if e[n]["auprc"] is not None]
        x = [e[n]["frames"] for n in names]
        y = [e[n]["auprc"] for n in names]
        ax.plot(x, y, "o", color="steelblue")
        macro = np.mean(y) if y else None
        ax.set_title("AUPRC against positive frames (Compute intervals adds their intervals)")
    for xi, yi, name in zip(x, y, names):
        ax.annotate(d.short(name), (xi, yi), textcoords="offset points", xytext=(4, 3),
                    fontsize=_small(len(names)))
    if macro is not None:
        ax.axhline(macro, color="grey", linestyle="--", label=f"macro {macro:.3f}")
        ax.legend()
    if x:
        ax.set_xscale("log")
    ax.set_xlabel("positive frames")
    ax.set_ylabel("AUPRC")
    ax.grid(alpha=0.3)


def timeline(fig, d: _Data):
    """plotHeatMap: every frame of the split a row, sorted by its true labels."""
    t, p = d.true.astype(float), d.prob.astype(float)
    if not len(t):
        _empty(fig, "No frames")
        return
    order = np.lexsort([-t[:, k] for k in reversed(range(t.shape[1]))])
    t, p = t[order], p[order]
    pred = (p >= d.thr[d.cols]).astype(float)
    cmap = LinearSegmentedColormap.from_list("cut", colormaps["jet"](np.linspace(0.1, 0.9, 256)))
    axes = fig.subplots(1, 4)
    size = _small(len(d.cols))
    for ax, data, title in zip(axes, (t - pred, t - p, p, t),
                               ("true - predicted (at thresholds)", "true - probability",
                                "probability", "true")):
        image = ax.imshow(data, aspect="auto", interpolation="nearest", cmap=cmap,
                          vmin=-1 if "-" in title else 0, vmax=1)
        ax.set_xticks(range(len(d.cols)), [d.short(n) for n in d.names], rotation=90,
                      fontsize=size)
        ax.set_yticks([])
        ax.set_title(title, fontsize=_pt(1.0))
        fig.colorbar(image, ax=ax, fraction=0.05)
    axes[0].set_ylabel(f"{len(t)} frames, sorted by their true labels")
    fig.suptitle("Red: missed (true, not predicted); blue: false alarm; green: right",
                 fontsize=_pt(1.0))


def progress(fig, d: _Data):
    true_p = d.part["progress_true"][:, d.cols]
    pred_p = d.part["progress"][:, d.cols]
    mae, frames = metrics.progress_error(true_p, pred_p)
    has = [k for k in range(len(d.cols)) if frames[k]]
    if not has:
        _empty(fig, "No labels of this view have a phase progress")
        return
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 2))
    ax = top.subplots()
    ax.bar(range(len(has)), [mae[k] for k in has], color="steelblue")
    ax.set_xticks(range(len(has)), [d.short(d.names[k]) for k in has], rotation=90,
                  fontsize=_small(len(has)))
    ax.set_ylabel("mean absolute error")
    ax.set_title("Phase progress error per label, over its frames", fontsize=_pt(1.0))
    rng = np.random.default_rng(0)
    axes = _grid(bottom, len(has))
    size = _small(len(has))
    for ax, k in zip(axes, has):
        rows = np.flatnonzero(np.isfinite(true_p[:, k]))
        if len(rows) > C.RESULTS_SCATTER_POINTS:
            rows = rng.choice(rows, C.RESULTS_SCATTER_POINTS, replace=False)
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
        ax.plot(true_p[rows, k], pred_p[rows, k], ".", markersize=1.5, alpha=0.4)
        ax.set_title(f"{d.short(d.names[k])}  MAE {mae[k]:.3f}", fontsize=size)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=size)


PAGES = {"summary": summary, "history": history, "rocpr": rocpr,
         "calibration": calibration, "confusion": confusion, "prevalence": prevalence,
         "timeline": timeline, "progress": progress}


# ----------------------------------------------------------------------------
# Drawing and the process
# ----------------------------------------------------------------------------
def draw(data: _Data, page: str, size: tuple, text_pt: float) -> tuple[tuple, bytes]:
    """((width, height), RGB bytes) of a page at size, px, with base text size text_pt."""
    with rc_context({"font.size": text_pt}):
        return _draw(data, page, size)


def _draw(data: _Data, page: str, size: tuple) -> tuple[tuple, bytes]:
    fig = Figure(figsize=(size[0] / C.RESULTS_DPI, size[1] / C.RESULTS_DPI),
                 dpi=C.RESULTS_DPI, layout="constrained")
    canvas = FigureCanvasAgg(fig)
    if data.part is None:
        _empty(fig, f"No {C.DATASET_SPLITS[data.view.split][0]} windows in this model")
    elif not data.cols:
        _empty(fig, "No labels in this view")
    else:
        if page == "summary":            # its axes are placed by hand
            fig.set_layout_engine("none")
        PAGES[page](fig, data)
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba())[:, :, :3]
    return (image.shape[1], image.shape[0]), image.tobytes()


def serve(conn, model_dir):
    """
    The process of a Results window. It gets ("settings", snapshot), or ("page", page, View,
    (width, height), text_pt), or ("bootstrap", page, View, size, text_pt): the intervals of the View first
    (results.bootstrap), sending ("progress", fraction, text) on the way. It answers
    ("image", (width, height)) and then the RGB bytes, or ("error", text), and goes on.
    """
    run = None
    data = {}                       # View -> _Data
    while True:
        request = conn.recv()
        try:
            if request[0] == "settings":
                settings.apply(request[1])
                continue
            kind, page, view, size, text_pt = request
            if run is None:
                run = results.Run(model_dir)
            if view not in data:
                data[view] = _Data(run, view)
            if kind == "bootstrap":
                steps = results.bootstrap(run, view)
                while True:
                    try:
                        done, text = next(steps)
                    except StopIteration:
                        break
                    conn.send(("progress", done, text))
            shape, pixels = draw(data[view], page, size, text_pt)
            conn.send(("image", shape))
            conn.send_bytes(pixels)
        except (EOFError, BrokenPipeError, ConnectionResetError):
            raise
        except Exception as err:     # told, so that the window can show it
            conn.send(("error", str(err) or type(err).__name__))
