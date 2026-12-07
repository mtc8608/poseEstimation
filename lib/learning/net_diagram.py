"""
lib/learning/net_diagram.py

The diagram of a network of the Train tab, from its settings (lib/learning/net_config.py), for
the window of interface/components/net_diagram_window.py:

    Box       one box: its title, lines of detail, parameter count, kind (its colour) and the
              arc over it (residual or skip), if any
    Diagram   rows of boxes (one row, or one per stream), then the boxes after them
    layout    the Diagram of a kind's settings, inputs and number of labels

The parameter counts follow lib/learning/networks.py layer by layer: a change there needs the
same change here. With labels None the heads' size is unknown: they read "L labels" and are
not in the total. numpy only (through features): no torch, no user interface.
"""

from dataclasses import dataclass, field

import constants as C
from lib.learning import features, net_config


@dataclass
class Box:
    """kind: a key of C.NET_DIAGRAM_COLOURS; params None when unknown; around: the text of
    the arc from before the box to after it, "" for none."""

    title: str
    lines: list
    params: int | None
    kind: str
    around: str = ""


@dataclass
class Diagram:
    """rows: one list of boxes per stream (one for the TCNs); tail: the boxes after them,
    fed by the last box of every row."""

    rows: list
    tail: list = field(default_factory=list)

    @property
    def boxes(self) -> list:
        return [b for row in self.rows for b in row] + self.tail

    @property
    def total(self) -> int:
        return sum(b.params for b in self.boxes if b.params is not None)

    @property
    def complete(self) -> bool:
        return all(b.params is not None for b in self.boxes)


# ----------------------------------------------------------------------------
# Counts, as networks.py builds the layers
# ----------------------------------------------------------------------------
def _conv(cin: int, cout: int, kernel: int = 1, weighted: bool = False) -> int:
    """A convolution with bias; weight normalisation adds its gain per output channel."""
    return cin * cout * kernel + cout + (cout if weighted else 0)


def _norm(conv: dict, channels: int) -> int:
    """One normalisation of a conv section (batch and layer: a scale and shift per channel)."""
    return 2 * channels if conv["norm"] in ("batch", "layer") else 0


def _gru(inputs: int, hidden: int, layers: int) -> int:
    first = 3 * hidden * (inputs + hidden) + 6 * hidden
    return first + (layers - 1) * (6 * hidden * hidden + 6 * hidden)


def _block_text(conv: dict, cin: int, cout: int, d: int) -> list:
    act = C.MODEL_ACTIVATIONS[conv["activation"]]
    if conv["activation"] == "leaky_relu":
        act += f" {conv['slope']:g}"
    lines = [f"{cin} -> {cout} ch", f"kernel {conv['kernel']} x {conv['convs']}, dilation {d}",
             f"{act}, norm {C.MODEL_NORMS[conv['norm']]}"]
    if conv["dropout"]:
        lines.append(f"dropout {conv['dropout']:g}")
    return lines


def _residual(conv: dict, cin: int, cout: int) -> tuple[str, int]:
    """(arc text, its parameters) of a block's residual."""
    if not conv["residual"]:
        return "", 0
    if cin != cout:
        return "+ 1x1", _conv(cin, cout)
    return "+", 0


def _tcn_blocks(conv: dict, c: int) -> tuple[list, int]:
    boxes = []
    weighted = conv["norm"] == "weight"
    k = conv["kernel"]
    for i, (w, d) in enumerate(zip(net_config.widths(conv), net_config.dilations(conv)), 1):
        params = (_conv(c, w, k, weighted) + (conv["convs"] - 1) * _conv(w, w, k, weighted)
                  + conv["convs"] * _norm(conv, w) + _conv(w, w))         # + the 1x1 mix
        arc, extra = _residual(conv, c, w)
        boxes.append(Box(f"Block {i}", _block_text(conv, c, w, d) + ["+ 1x1 mix"],
                         params + extra, "block", arc))
        c = w
    return boxes, c


def _graph_blocks(conv: dict, graph: dict, g, c: int) -> tuple[list, int]:
    boxes = []
    weighted = conv["norm"] == "weight"
    k = conv["kernel"]
    subsets = g.adjacency(graph["partition"]).shape[0]
    matrix = subsets * g.nodes * g.nodes
    for i, (w, d) in enumerate(zip(net_config.widths(conv), net_config.dilations(conv)), 1):
        params = (_conv(c, w * subsets, 1, weighted) + _conv(w, w, k, weighted)
                  + (conv["convs"] - 1) * _conv(w, w, k, weighted)
                  + conv["convs"] * _norm(conv, w)
                  + (matrix if graph["edges"] else 0) + (matrix if graph["adaptive"] else 0))
        arc, extra = _residual(conv, c, w)
        learned = [n for n, on in (("learnable edges", graph["edges"]),
                                   ("adaptive", graph["adaptive"])) if on]
        adj = [f"{subsets} subsets ({C.MODEL_PARTITIONS[graph['partition']]})"]
        if learned:
            adj.append(", ".join(learned))
        boxes.append(Box(f"Graph block {i}", adj + _block_text(conv, c, w, d),
                         params + extra, "graph", arc))
        c = w
    return boxes, c


def _heads(head: dict, c: int, labels: int | None) -> list:
    boxes = []
    for size in head["dense"]:
        lines = [f"{c} -> {size} ch", "ReLU"]
        if head["dropout"]:
            lines.append(f"dropout {head['dropout']:g}")
        boxes.append(Box("Dense 1x1", lines, _conv(c, size), "head"))
        c = size
    n = "L" if labels is None else str(labels)
    params = None if labels is None else 2 * _conv(c, labels)
    boxes.append(Box("Heads", [f"{c} -> {n} logits", f"{c} -> {n} progress (sigmoid)",
                               "per frame"], params, "out"))
    return boxes


# ----------------------------------------------------------------------------
# Kinds
# ----------------------------------------------------------------------------
def _input_names(inputs) -> list:
    """The ticked input groups, one per line."""
    return [C.MODEL_INPUTS[g] for g in C.MODEL_INPUTS if g in inputs]


def _tcn(net: dict, inputs, labels) -> Diagram:
    conv = net["conv"]
    widths = net_config.widths(conv)
    c = widths[0] if widths else conv["channels"]
    f = features.size(inputs)
    row = [Box("Input", [f"{f} features / frame"] + _input_names(inputs), 0, "input"),
           Box("Input 1x1", [f"{f} -> {c} ch"], _conv(f, c), "conv")]
    blocks, c = _tcn_blocks(conv, c)
    row += blocks
    gru = net.get("gru")
    if gru is not None:
        h = gru["hidden"]
        lines = [f"{c} -> {h} hidden", f"{gru['layers']} layer(s), forward only"]
        if gru["layers"] > 1 and gru["dropout"]:
            lines.append(f"dropout {gru['dropout']:g}")
        params = _gru(c, h, gru["layers"])
        arc = ""
        if gru["skip"]:
            arc = "+ 1x1 skip" if c != h else "+ skip"
            params += _conv(c, h) if c != h else 0
        row.append(Box("GRU", lines, params, "gru", arc))
        c = h
    row += _heads(net["head"], c, labels)
    return Diagram([row])


def _stream(graph: str, settings: dict, inputs) -> tuple[list, int]:
    g = features.GRAPHS[graph]
    cin = features.node_size(graph, inputs)
    row = [Box(f"Input ({graph})", [f"{g.nodes} nodes x {cin} features"]
               + _input_names(inputs), 0, "input")]
    blocks, c = _graph_blocks(settings["conv"], settings["graph"], g, cin)
    return row + blocks, c


def _pool(pooling: str, c: int, nodes: str) -> Box:
    return Box("Node pooling", [f"{C.MODEL_POOLINGS[pooling]} over {nodes}", f"{c} ch / frame"],
               c + 1 if pooling == "attention" else 0, "pool")


def _gcn(kind: str, net: dict, inputs, labels) -> Diagram:
    streams = C.MODEL_GRAPH_STREAMS[kind]
    rows, widths = [], []
    for graph in streams:
        settings = net["streams"][graph] if "streams" in net else net
        row, c = _stream(graph, settings, inputs)
        row.append(_pool(net["pooling"], c, f"{features.GRAPHS[graph].nodes} nodes"))
        rows.append(row)
        widths.append(c)
    if len(rows) == 1:
        rows[0] += _heads(net["head"], widths[0], labels)
        return Diagram(rows)
    fusion = net.get("fusion", "concat")
    if fusion == "sum":
        c = max(widths)
        params = sum(_conv(w, c) for w in widths if w != c)
        lines = [" + ".join(str(w) for w in widths) + f" -> sum, {c} ch"]
        if params:
            lines.append("1x1 to the wider")
    else:
        c = sum(widths)
        params = 0
        lines = [" + ".join(str(w) for w in widths) + f" -> {c} ch"]
    tail = [Box(f"Fusion ({C.MODEL_FUSIONS[fusion]})", lines, params, "fusion")]
    return Diagram(rows, tail + _heads(net["head"], c, labels))


def layout(kind: str, net: dict, inputs, labels: int | None = None) -> Diagram:
    """The Diagram of the settings net of a kind (checked by net_config.check), with the input
    groups inputs (keys of C.MODEL_INPUTS) and labels labels, None if not known."""
    if kind in C.MODEL_GRAPH_STREAMS:
        return _gcn(kind, net, inputs, labels)
    return _tcn(net, inputs, labels)
