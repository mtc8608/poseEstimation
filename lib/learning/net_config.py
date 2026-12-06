"""
lib/learning/net_config.py

The settings of each kind of network (C.MODEL_KINDS), for the tabs of the Train tab
(interface/tabs/train_tab.py), the checks of lib/learning/train.py and the networks of
lib/learning/networks.py:

    NetField   one setting: where it is in the settings, its label, kind and range
    PAGES      per kind, its pages (one, or Points, Bones and Shared for two streams), each
               with its sections of fields
    parse      a field's value from what was typed or stored; ValueError says what is wrong
    text       a value as a box shows it
    defaults   the settings a kind starts with (C.MODEL_NET_DEFAULTS)
    net_of     the full settings of a trained model's config, older flat configs included
    check      what is wrong with a kind's settings
    changes    the settings that differ from the kind's defaults, as text
    dilations  the dilation of each layer of a conv section
    widths     the channels of each layer of a conv section
    reach      how many frames, the present one included, a network's convolutions see

A kind's settings are a nested dict (C.MODEL_NET_DEFAULTS); a field's path is its keys in
it. No torch, numpy or user interface here.
"""

import copy
from dataclasses import dataclass, field

import constants as C
from lib.common.values import parse_number


@dataclass(frozen=True)
class NetField:
    """kind: int, float, choice (key of choices), bool or sizes (a list of channel counts)."""

    path: tuple
    label: str
    kind: str
    lo: float = 0
    hi: float = 0
    choices: dict = field(default_factory=dict)
    unit: str = ""


def _conv(prefix: tuple = (), min_layers: int = 1) -> list:
    p = prefix + ("conv",)
    return [
        ("Depth & dilation", [
            NetField(p + ("layers",), "Layers", "int", min_layers, C.MODEL_LAYERS_MAX,
                     unit="0 = the GRU alone" if min_layers == 0 else ""),
            NetField(p + ("convs",), "Convolutions", "int", 1, C.MODEL_CONVS_MAX,
                     unit="per layer"),
            NetField(p + ("kernel",), "Kernel", "int", 2, C.MODEL_KERNEL_MAX, unit="frames"),
            NetField(p + ("dilation",), "Dilation base", "int", 1, C.MODEL_DILATION_MAX,
                     unit="layer l: base^l; 1 = none"),
            NetField(p + ("reset",), "Reset every", "int", 0, C.MODEL_LAYERS_MAX,
                     unit="layers; 0 = never")]),
        ("Width", [
            NetField(p + ("channels",), "Channels", "int", 1, C.MODEL_CHANNELS_MAX,
                     unit="of the first layer"),
            NetField(p + ("growth",), "Growth", "float", 0.25, C.MODEL_GROWTH_MAX,
                     unit="x per layer"),
            NetField(p + ("channels_max",), "Max channels", "int", 1, C.MODEL_CHANNELS_MAX)]),
        ("Block", [
            NetField(p + ("activation",), "Activation", "choice",
                     choices=C.MODEL_ACTIVATIONS),
            NetField(p + ("slope",), "Leaky slope", "float", 0, 1, unit="Leaky ReLU only"),
            NetField(p + ("norm",), "Normalisation", "choice", choices=C.MODEL_NORMS),
            NetField(p + ("residual",), "Residual", "bool"),
            NetField(p + ("dropout",), "Dropout", "float", 0, 0.95, unit="fraction")]),
    ]


def _graph(prefix: tuple = (), pooling: bool = True) -> list:
    p = prefix + ("graph",)
    fields = [NetField(p + ("partition",), "Partition", "choice", choices=C.MODEL_PARTITIONS),
              NetField(p + ("edges",), "Learnable edges", "bool"),
              NetField(p + ("adaptive",), "Adaptive adjacency", "bool", unit="learned B")]
    if pooling:
        fields.append(NetField(("pooling",), "Node pooling", "choice", choices=C.MODEL_POOLINGS))
    return [("Graph", fields)]


_HEAD = [("Head", [
    NetField(("head", "dense"), "Dense layers", "sizes", 1, C.MODEL_CHANNELS_MAX,
             unit="sizes, e.g. 64, 32; empty = none"),
    NetField(("head", "dropout"), "Head dropout", "float", 0, 0.95, unit="fraction")])]

_GRU = [("GRU", [
    NetField(("gru", "hidden"), "Hidden size", "int", 1, C.MODEL_CHANNELS_MAX),
    NetField(("gru", "layers"), "GRU layers", "int", 1, C.MODEL_GRU_LAYERS_MAX),
    NetField(("gru", "dropout"), "GRU dropout", "float", 0, 0.95, unit="between layers"),
    NetField(("gru", "skip"), "Skip around GRU", "bool")])]

PAGES = {
    "tcn": [("", _conv() + _HEAD)],
    "tcn_gru": [("", _conv(min_layers=0) + _GRU + _HEAD)],
    "gcn": [("", _conv() + _graph() + _HEAD)],
    "bone_gcn": [("", _conv() + _graph() + _HEAD)],
    "gcn_2s": [("Points", _conv(("streams", "points")) + _graph(("streams", "points"), False)),
               ("Bones", _conv(("streams", "bones")) + _graph(("streams", "bones"), False)),
               ("Shared", [("Streams", [
                   NetField(("fusion",), "Fusion", "choice", choices=C.MODEL_FUSIONS),
                   NetField(("pooling",), "Node pooling", "choice", choices=C.MODEL_POOLINGS)])]
                + _HEAD)],
}


def fields(kind: str) -> list[tuple[str, NetField]]:
    """(page, field) of every field of a kind."""
    return [(page, f) for page, sections in PAGES[kind] for _, fs in sections for f in fs]


def get(net: dict, path: tuple):
    for key in path:
        net = net[key]
    return net


def put(net: dict, path: tuple, value):
    for key in path[:-1]:
        net = net.setdefault(key, {})
    net[path[-1]] = value


def parse(f: NetField, raw):
    """The value of f from a typed text or a stored value; ValueError says what is wrong."""
    if f.kind in ("int", "float"):
        return parse_number(raw, f.lo, f.hi, whole=f.kind == "int")
    if f.kind == "bool":
        if not isinstance(raw, bool):
            raise ValueError("must be true or false")
        return raw
    if f.kind == "choice":
        if raw not in f.choices:
            raise ValueError(f"one of {', '.join(f.choices.values())}")
        return raw
    parts = raw if isinstance(raw, list) else [p for p in str(raw).replace(",", " ").split()]
    sizes = [parse_number(p, f.lo, f.hi, whole=True) for p in parts]
    if len(sizes) > C.MODEL_HEAD_LAYERS_MAX:
        raise ValueError(f"at most {C.MODEL_HEAD_LAYERS_MAX} layers")
    return sizes


def text(f: NetField, value) -> str:
    """value as its box shows it."""
    if f.kind == "sizes":
        return ", ".join(str(v) for v in value)
    if f.kind == "choice":
        return f.choices[value]
    if f.kind == "float":
        return f"{value:g}"
    return str(value)


def defaults(kind: str) -> dict:
    return copy.deepcopy(C.MODEL_NET_DEFAULTS[kind])


def _merge(base: dict, over: dict) -> dict:
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def net_of(config: dict) -> dict:
    """
    The settings of the network of a config (a trained model's, or a TrainSpec as dict): its
    "net" over the kind's defaults; a config from before the tabs has channels, layers,
    kernel and dropout at its top level, which go into every conv section (and the GRU's size).
    """
    kind = config["kind"]
    net = defaults(kind)
    if "net" in config:
        return _merge(net, config["net"])
    flat = {k: config[k] for k in ("channels", "layers", "kernel", "dropout") if k in config}
    convs = ([s["conv"] for s in net["streams"].values()] if "streams" in net
             else [net["conv"]])
    for conv in convs:
        conv.update(flat)
    if "gru" in net and "channels" in flat:
        net["gru"]["hidden"] = flat["channels"]
    return net


def check(kind: str, net: dict) -> str:
    """What is wrong with the settings net of a kind, "" if nothing is."""
    if kind not in PAGES:
        return f"Network: one of {', '.join(C.MODEL_KINDS)}"
    for page, f in fields(kind):
        try:
            parse(f, get(net, f.path))
        except (KeyError, TypeError):
            return f"{page + ' > ' if page else ''}{f.label}: missing"
        except ValueError as err:
            return f"{page + ' > ' if page else ''}{f.label}: {err}"
    return ""


def changes(kind: str, net: dict) -> list[str]:
    """"Page > Label value" of each setting of net that differs from the kind's default."""
    start = defaults(kind)
    out = []
    for page, f in fields(kind):
        try:
            value = get(net, f.path)
        except (KeyError, TypeError):
            continue
        if value != get(start, f.path):
            out.append(f"{page + ' > ' if page else ''}{f.label} {text(f, value)}")
    return out


def dilations(conv: dict) -> list[int]:
    reset = conv["reset"]
    return [conv["dilation"] ** (l % reset if reset else l) for l in range(conv["layers"])]


def widths(conv: dict) -> list[int]:
    return [max(1, min(round(conv["channels"] * conv["growth"] ** l), conv["channels_max"]))
            for l in range(conv["layers"])]


def _conv_reach(conv: dict) -> int:
    return 1 + sum(conv["convs"] * (conv["kernel"] - 1) * d for d in dilations(conv))


def reach(kind: str, net: dict) -> int:
    """Frames the convolutions see, the present one included (the GRU sees all before)."""
    if "streams" in net:
        return max(_conv_reach(s["conv"]) for s in net["streams"].values())
    return _conv_reach(net["conv"])
