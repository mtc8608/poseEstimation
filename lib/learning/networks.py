"""
lib/learning/networks.py

The movement models (C.MODEL_KINDS), all causal: the output at a frame depends on that frame
and those before it only, so a whole take run at once gives what running it frame by frame
would.

    CausalConv1d  a 1D convolution padded on the past side only
    TCN           dilated causal convolutions with residuals; optionally a GRU after them
    STGCN         graph convolutions over the 18 points, the bones or both (two streams),
                  then causal convolutions per node
    build         the network of a config (kind, its settings, inputs, labels)

Each network is built from its kind's settings (lib/learning/net_config.py): depth, dilation,
width, activation, normalisation, residuals, head; the GRU's; the graphs' adjacency and
pooling. At the defaults they are the networks as first built, with the same weights' names,
so older models load. Each returns, per frame, a logit per label (sigmoid: labels hold
together, so a frame can have several) and a progress in 0..1 per label.

Causality holds for every setting: convolutions are padded on the past side, layer
normalisation is over the channels of each frame, attention pooling is over the nodes of each
frame, the GRU runs forward only. Batch normalisation uses its running mean when predicting;
while training, its statistics also cover the padding frames of short windows.

torch is imported here, in lib/learning/train.py and in lib/learning/predict.py only.
"""

import torch
from torch import nn

import constants as C
from lib.learning import features, net_config


class CausalConv1d(nn.Conv1d):
    """Conv1d over (batch, channels, time) that sees only the present and the past."""

    def __init__(self, cin, cout, kernel, dilation=1):
        super().__init__(cin, cout, kernel, dilation=dilation)
        self.left = (kernel - 1) * dilation

    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.left, 0)))


class _FrameNorm(nn.Module):
    """Layer normalisation over the channels (dim 1) of each frame and node."""

    def __init__(self, channels):
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x):
        return self.ln(x.movedim(1, -1)).movedim(-1, 1)


def _act(conv: dict) -> nn.Module:
    name = conv["activation"]
    if name == "leaky_relu":
        return nn.LeakyReLU(conv["slope"])
    return {"relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU}[name]()


def _norms(conv: dict, channels: int, n: int, dims: int):
    """n normalisations of a conv section's kind, None if it has none (or weight)."""
    if conv["norm"] == "batch":
        return nn.ModuleList((nn.BatchNorm1d if dims == 1 else nn.BatchNorm2d)(channels)
                             for _ in range(n))
    if conv["norm"] == "layer":
        return nn.ModuleList(_FrameNorm(channels) for _ in range(n))
    return None


def _weighted(module: nn.Module, conv: dict) -> nn.Module:
    if conv["norm"] == "weight":
        return nn.utils.parametrizations.weight_norm(module)
    return module


class _Block(nn.Module):
    """convs dilated causal convolutions (each normalised, activated, dropped), a 1x1
    convolution, plus what came in (through a 1x1 convolution if the width changes)."""

    def __init__(self, cin, cout, dilation, conv: dict):
        super().__init__()
        k = conv["kernel"]
        self.conv = _weighted(CausalConv1d(cin, cout, k, dilation), conv)
        if conv["convs"] > 1:
            self.more = nn.ModuleList(_weighted(CausalConv1d(cout, cout, k, dilation), conv)
                                      for _ in range(conv["convs"] - 1))
        self.norm = _norms(conv, cout, conv["convs"], 1)
        self.act = _act(conv)
        self.mix = nn.Conv1d(cout, cout, 1)
        self.drop = nn.Dropout(conv["dropout"])
        self.residual = conv["residual"]
        if self.residual and cin != cout:
            self.res = nn.Conv1d(cin, cout, 1)

    def forward(self, x):
        h = x
        for i, conv in enumerate([self.conv, *getattr(self, "more", ())]):
            h = conv(h)
            if self.norm is not None:
                h = self.norm[i](h)
            h = self.drop(self.act(h))
        h = self.mix(h)
        if self.residual:
            h = h + (self.res(x) if hasattr(self, "res") else x)
        return h


class _Heads(nn.Module):
    """Per frame, label logits and progress from (batch, channels, time), after the head's
    dense (1x1) layers if it has any."""

    def __init__(self, channels, labels, head: dict):
        super().__init__()
        if head["dense"]:
            layers = []
            for size in head["dense"]:
                layers += [nn.Conv1d(channels, size, 1), nn.ReLU(), nn.Dropout(head["dropout"])]
                channels = size
            self.dense = nn.Sequential(*layers)
        else:
            self.dense = None
        self.labels = nn.Conv1d(channels, labels, 1)
        self.progress = nn.Conv1d(channels, labels, 1)

    def forward(self, h):
        if self.dense is not None:
            h = self.dense(h)
        return (self.labels(h).transpose(1, 2),
                torch.sigmoid(self.progress(h)).transpose(1, 2))


class TCN(nn.Module):
    """x (batch, time, features) -> (logits, progress), each (batch, time, labels). net: the
    settings of tcn or tcn_gru (with its "gru"); conv layers 0 leave the GRU alone."""

    def __init__(self, inputs, labels, net: dict):
        super().__init__()
        conv = net["conv"]
        widths = net_config.widths(conv)
        c = widths[0] if widths else conv["channels"]
        self.inp = nn.Conv1d(inputs, c, 1)
        blocks = []
        for w, d in zip(widths, net_config.dilations(conv)):
            blocks.append(_Block(c, w, d, conv))
            c = w
        self.blocks = nn.Sequential(*blocks)
        gru = net.get("gru")
        self.gru = None
        if gru is not None:
            self.gru = nn.GRU(c, gru["hidden"], num_layers=gru["layers"], batch_first=True,
                              dropout=gru["dropout"] if gru["layers"] > 1 else 0.0)
            self.skip_on = gru["skip"]
            if self.skip_on and c != gru["hidden"]:
                self.skip = nn.Conv1d(c, gru["hidden"], 1)
            c = gru["hidden"]
        self.heads = _Heads(c, labels, net["head"])

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        if self.gru is not None:
            g = self.gru(h.transpose(1, 2))[0].transpose(1, 2)
            if self.skip_on:
                g = g + (self.skip(h) if hasattr(self, "skip") else h)
            h = g
        return self.heads(h)


class _GraphBlock(nn.Module):
    """Graph convolution over the nodes (the subsets of the graph's adjacency, with learnable
    edge weights and an adaptive adjacency if set), then convs causal temporal convolutions
    per node, plus what came in."""

    def __init__(self, cin, cout, dilation, conv: dict, graph: dict, g):
        super().__init__()
        a = g.adjacency(graph["partition"])
        self.register_buffer("a", torch.from_numpy(a))
        self.k = a.shape[0]
        if graph["edges"]:
            self.edge = nn.Parameter(torch.ones_like(self.a))
        if graph["adaptive"]:
            self.adaptive = nn.Parameter(torch.zeros_like(self.a))
        self.spatial = _weighted(nn.Conv2d(cin, cout * self.k, 1), conv)
        k = conv["kernel"]
        self.left = (k - 1) * dilation
        self.temporal = _weighted(nn.Conv2d(cout, cout, (k, 1), dilation=(dilation, 1)), conv)
        if conv["convs"] > 1:
            self.more = nn.ModuleList(
                _weighted(nn.Conv2d(cout, cout, (k, 1), dilation=(dilation, 1)), conv)
                for _ in range(conv["convs"] - 1))
        self.norm = _norms(conv, cout, conv["convs"], 2)
        self.act = _act(conv)
        self.drop = nn.Dropout(conv["dropout"])
        self.residual = conv["residual"]
        if self.residual:
            self.res = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        self.cout = cout

    def forward(self, x):                       # (batch, channels, time, nodes)
        b, _, t, v = x.shape
        a = self.a * self.edge if hasattr(self, "edge") else self.a
        if hasattr(self, "adaptive"):
            a = a + self.adaptive
        h = self.spatial(x).view(b, self.k, self.cout, t, v)
        h = self.act(torch.einsum("bkctv,kwv->bctw", h, a))   # node w from its row
        convs = [self.temporal, *getattr(self, "more", ())]
        for i, conv in enumerate(convs):
            h = conv(nn.functional.pad(h, (0, 0, self.left, 0)))
            if self.norm is not None:
                h = self.norm[i](h)
            if i < len(convs) - 1:
                h = self.act(h)
            h = self.drop(h)
        if self.residual:
            h = h + self.res(x)
        return self.act(h)


class _Stream(nn.Module):
    """The graph blocks of one graph of features.GRAPHS; (batch, time, nodes * cin) ->
    (batch, channels, time), pooled over the nodes (mean, max or attention)."""

    def __init__(self, graph, cin, settings: dict, pooling: str):
        super().__init__()
        g = features.GRAPHS[graph]
        conv = settings["conv"]
        self.nodes, self.cin = g.nodes, cin
        self.blocks = nn.ModuleList()
        for w, d in zip(net_config.widths(conv), net_config.dilations(conv)):
            self.blocks.append(_GraphBlock(cin, w, d, conv, settings["graph"], g))
            cin = w
        self.channels = cin
        self.pooling = pooling
        if pooling == "attention":
            self.score = nn.Conv2d(cin, 1, 1)

    def forward(self, x):
        b, t, _ = x.shape
        h = x.reshape(b, t, self.nodes, self.cin).permute(0, 3, 1, 2)
        for block in self.blocks:
            h = block(h)
        if self.pooling == "max":
            return h.amax(dim=3)
        if self.pooling == "attention":
            return (h * torch.softmax(self.score(h), dim=3)).sum(dim=3)
        return h.mean(dim=3)


class STGCN(nn.Module):
    """
    x (batch, time, features) of the graphs of streams (C.MODEL_GRAPH_STREAMS), their
    graph_features flattened and joined in that order -> (logits, progress) per frame. net:
    the settings of gcn, bone_gcn (conv, graph) or gcn_2s (per stream); with two streams,
    their pooled features are joined (concatenated, or summed after a 1x1 convolution to the
    wider one's channels) before the heads.
    """

    def __init__(self, streams, groups, labels, net: dict):
        super().__init__()
        self.streams = nn.ModuleList(
            _Stream(g, features.node_size(g, groups),
                    net["streams"][g] if "streams" in net else net, net["pooling"])
            for g in streams)
        self.sizes = [s.nodes * s.cin for s in self.streams]
        widths = [s.channels for s in self.streams]
        self.fusion = net.get("fusion", "concat")
        if self.fusion == "sum":
            c = max(widths)
            self.proj = nn.ModuleList(nn.Identity() if w == c else nn.Conv1d(w, c, 1)
                                      for w in widths)
        else:
            c = sum(widths)
        self.heads = _Heads(c, labels, net["head"])

    def forward(self, x):
        parts = [s(p) for s, p in zip(self.streams, torch.split(x, self.sizes, dim=-1))]
        if self.fusion == "sum":
            return self.heads(sum(p(h) for p, h in zip(self.proj, parts)))
        return self.heads(torch.cat(parts, dim=1))


def inputs_of(config: dict) -> int:
    """Features per frame the network of config takes."""
    streams = C.MODEL_GRAPH_STREAMS.get(config["kind"])
    if streams:
        return sum(features.GRAPHS[g].nodes * features.node_size(g, config["inputs"])
                   for g in streams)
    return features.size(config["inputs"])


def build(config: dict) -> nn.Module:
    """The untrained network of a config: kind, its settings (net_config.net_of), inputs, nodes."""
    labels = len(config["nodes"])
    net = net_config.net_of(config)
    streams = C.MODEL_GRAPH_STREAMS.get(config["kind"])
    if streams:
        return STGCN(streams, config["inputs"], labels, net)
    return TCN(inputs_of(config), labels, net)


def receptive_frames(config: dict) -> int:
    """How many frames back, the present one included, the convolutions see."""
    return net_config.reach(config["kind"], net_config.net_of(config))
