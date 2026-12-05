"""
lib/learning/networks.py

The movement models (C.MODEL_KINDS), all causal: the output at a frame depends on that frame
and those before it only, so a whole take run at once gives what running it frame by frame
would.

    CausalConv1d  a 1D convolution padded on the past side only
    TCN           dilated causal convolutions with residuals; optionally a GRU after them
    STGCN         graph convolutions over the 18 points, then causal convolutions per point
    build         the network of a config (kind, sizes, inputs, labels)

Each returns, per frame, a logit per label (sigmoid: labels hold together, so a frame can have
several) and a progress in 0..1 per label. torch is imported here, in lib/learning/train.py and
in lib/learning/predict.py only.
"""

import numpy as np
import torch
from torch import nn

import constants as C
from lib.learning import features


class CausalConv1d(nn.Conv1d):
    """Conv1d over (batch, channels, time) that sees only the present and the past."""

    def __init__(self, cin, cout, kernel, dilation=1):
        super().__init__(cin, cout, kernel, dilation=dilation)
        self.left = (kernel - 1) * dilation

    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.left, 0)))


class _Block(nn.Module):
    """Dilated causal convolution, ReLU, dropout, 1x1 convolution, plus what came in."""

    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.conv = CausalConv1d(channels, channels, kernel, dilation)
        self.mix = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.mix(self.drop(torch.relu(self.conv(x))))


class _Heads(nn.Module):
    """Per frame, label logits and progress from (batch, channels, time)."""

    def __init__(self, channels, labels):
        super().__init__()
        self.labels = nn.Conv1d(channels, labels, 1)
        self.progress = nn.Conv1d(channels, labels, 1)

    def forward(self, h):
        return (self.labels(h).transpose(1, 2),
                torch.sigmoid(self.progress(h)).transpose(1, 2))


class TCN(nn.Module):
    """x (batch, time, features) -> (logits, progress), each (batch, time, labels)."""

    def __init__(self, inputs, labels, channels, layers, kernel, dropout, gru=False):
        super().__init__()
        self.inp = nn.Conv1d(inputs, channels, 1)
        self.blocks = nn.Sequential(*(_Block(channels, kernel, 2 ** l, dropout)
                                      for l in range(layers)))
        self.gru = nn.GRU(channels, channels, batch_first=True) if gru else None
        self.heads = _Heads(channels, labels)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        if self.gru is not None:
            h = self.gru(h.transpose(1, 2))[0].transpose(1, 2)
        return self.heads(h)


def partitions() -> np.ndarray:
    """
    (3, 18, 18) adjacency of the 18 points (C.POINT_EDGES), split as ST-GCN's spatial
    configuration: each point itself, its neighbours nearer the hips, those farther; each
    normalised by the number of neighbours.
    """
    n = features.N_POINTS
    hops = np.full(n, np.inf)
    hips = [C.POINT_NAMES.index("left_hip"), C.POINT_NAMES.index("right_hip")]
    hops[hips] = 0
    for _ in range(n):
        for a, b in C.POINT_EDGES:
            hops[a] = min(hops[a], hops[b] + 1)
            hops[b] = min(hops[b], hops[a] + 1)
    a = np.zeros((3, n, n))
    a[0] = np.eye(n)
    for i, j in C.POINT_EDGES:
        for p, q in ((i, j), (j, i)):
            a[1 if hops[q] < hops[p] else 2, p, q] = 1
    degree = a.sum(axis=(0, 2))
    return (a / np.maximum(degree, 1)[None, :, None]).astype(np.float32)


class _GraphBlock(nn.Module):
    """Graph convolution over the points (3 subsets, learnable edge weights), then a causal
    temporal convolution per point, plus what came in."""

    def __init__(self, cin, cout, kernel, dilation, dropout):
        super().__init__()
        self.register_buffer("a", torch.from_numpy(partitions()))
        self.edge = nn.Parameter(torch.ones_like(self.a))
        self.spatial = nn.Conv2d(cin, cout * 3, 1)
        self.left = (kernel - 1) * dilation
        self.temporal = nn.Conv2d(cout, cout, (kernel, 1), dilation=(dilation, 1))
        self.drop = nn.Dropout(dropout)
        self.res = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        self.cout = cout

    def forward(self, x):                       # (batch, channels, time, points)
        b, _, t, v = x.shape
        h = self.spatial(x).view(b, 3, self.cout, t, v)
        h = torch.einsum("bkctv,kwv->bctw", h, self.a * self.edge)   # point w from its row
        h = torch.relu(h)
        h = self.temporal(nn.functional.pad(h, (0, 0, self.left, 0)))
        return torch.relu(self.drop(h) + self.res(x))


class STGCN(nn.Module):
    """x (batch, time, 18 * 6) of node_features -> (logits, progress) per frame."""

    def __init__(self, labels, channels, layers, kernel, dropout):
        super().__init__()
        cin = 6
        self.blocks = nn.ModuleList()
        for l in range(layers):
            self.blocks.append(_GraphBlock(cin, channels, kernel, 2 ** l, dropout))
            cin = channels
        self.heads = _Heads(channels, labels)

    def forward(self, x):
        b, t, _ = x.shape
        h = x.view(b, t, features.N_POINTS, 6).permute(0, 3, 1, 2)
        for block in self.blocks:
            h = block(h)
        return self.heads(h.mean(dim=3))


def inputs_of(config: dict) -> int:
    """Features per frame the network of config takes."""
    if config["kind"] == "gcn":
        return features.N_POINTS * 6
    return features.size(config["inputs"])


def build(config: dict) -> nn.Module:
    """The untrained network of a config: kind, channels, layers, kernel, dropout, inputs, nodes."""
    labels = len(config["nodes"])
    if config["kind"] == "gcn":
        return STGCN(labels, config["channels"], config["layers"], config["kernel"],
                     config["dropout"])
    return TCN(inputs_of(config), labels, config["channels"], config["layers"],
               config["kernel"], config["dropout"], gru=config["kind"] == "tcn_gru")


def receptive_frames(config: dict) -> int:
    """How many frames back, the present one included, the convolutions see."""
    return 1 + (config["kernel"] - 1) * (2 ** config["layers"] - 1)
