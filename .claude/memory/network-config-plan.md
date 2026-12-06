---
name: network-config-plan
description: "Approved plan (2026-12-06): Train tab network settings as one tab per kind, nested per-kind config, defaults = first networks; coded, user check pending"
metadata:
  type: project
---

Approved 2026-12-06, after [[movement-model-plan]]. Inspired by ECG_Classifier_V2 (config per network type).

## Context
The Network card has a kind radio and four shared fields (channels, layers, kernel, dropout) whose meaning
changes per kind; depth forces doubling dilation, the GRU and graph networks have nothing to set. Inspired by
ECG_Classifier_V2 (a config per network type, `num_blocks`/`depth_blocks`, filters with growth and max,
activation, separate head), each kind gets its own tab with its own settings and Inputs; the open tab is the
model trained. Defaults reproduce today's networks exactly, so `trained/model_005` (flat config, TCN, kernel 9)
still loads and predicts.

## Decisions (made with the user)
- Tabs (`ttk.Notebook`) in the Network card only; the Training card stays shared. One tab per `C.MODEL_KINDS`
  kind; the selected tab is `spec.kind`; each tab keeps its values while the app runs, and the values of every
  tab and the selected tab are saved in settings.json when Train starts (valid values only), back at next start.
- Two-stream tab: inner tabs Points | Bones | Shared.
- Field descriptions in a new torch- and Tk-free `lib/learning/net_config.py`.
- Head dense sizes typed as "64, 32".
- Settings nested per kind: `TrainSpec.net` and `config.json` `"net": {...}`; `kind` and `inputs` stay top level.
  Old flat configs are read with today's defaults.
- Kernel max stays 9 (`C.MODEL_KERNEL_MAX`).
- Conv (TCN tabs and the graph tabs' temporal part): layers, convolutions per layer, kernel, dilation base,
  dilation reset every N layers (0 = never), start channels, growth per layer, max channels, activation
  (relu / leaky relu + slope / elu / gelu), normalisation (none / batch / layer / weight), residual on/off, dropout.
- Head (all tabs): dense 1x1 layers (sizes as "64, 32"; empty = none, today), head dropout.
- GRU (TCN + GRU tab): hidden size, GRU layers, dropout between them, skip around the GRU; TCN layers may be 0
  (a plain causal GRU after the 1x1 input projection).
- Graph (3 graph tabs): partition spatial (today) / distance / uniform, learnable edge weights on/off, adaptive
  adjacency = learned matrix B only, node pooling mean (today) / max / attention. Two-stream: each stream its own
  conv and graph settings, fusion concat (today) / sum (each stream projected 1x1 to the wider one).

## Constraints applied (no choice)
- Causality kept: layer norm is per frame over channels (`LayerNorm` on (b,t,C)), never over time; attention
  pooling softmaxes over nodes per frame; GRU unidirectional. Batch norm uses running stats at prediction;
  in training its statistics include padded frames (noted in the docstring, as the masks only cover the loss).
- Old weights load: at defaults the module names stay as now (`inp`, `blocks.i.conv`, `blocks.i.mix`, `gru`,
  `heads.labels`, `heads.progress`; graph `streams.s.blocks.i.spatial/temporal/edge/res`); new modules exist
  only when their option is on (`blocks.i.more`, `.norm`, `heads.dense`, `adaptive`, `proj`, ...).

## Design

### constants.py (region Movement learning)
- `MODEL_NET_DEFAULTS`: kind -> nested default dict, values = today's (`MODEL_CHANNELS`, `MODEL_LAYERS`,
  `MODEL_KERNEL`, `MODEL_DROPOUT`, dilation base 2, reset 0, convs 1, growth 1, max = `MODEL_CHANNELS_MAX`,
  relu, norm none, residual on, head [] / dropout 0, GRU hidden = channels, 1 layer, 0 dropout, skip off;
  graph spatial, edges on, adaptive off, pooling mean; two-stream fusion concat, streams points/bones).
  Shape: `{"conv": {...}, "head": {...}}` plus `"gru": {...}` (tcn_gru), `"graph": {...}` (gcn, bone_gcn),
  `"streams": {"points": {"conv", "graph"}, "bones": {...}}, "fusion"` (gcn_2s).
- Choice lists: `MODEL_ACTIVATIONS`, `MODEL_NORMS`, `MODEL_PARTITIONS`, `MODEL_POOLINGS`, `MODEL_FUSIONS`
  (key -> name shown); maxima `MODEL_CONVS_MAX`, `MODEL_GRU_LAYERS_MAX`, `MODEL_HEAD_LAYERS_MAX`.
- `MODEL_CHANNELS`/`LAYERS`/`KERNEL`/`DROPOUT` stay (defaults and old-config reading).

### lib/learning/net_config.py (new; numpy-free, torch-free, Tk-free)
- `NetField` dataclass (path tuple, label, kind int/float/choice/bool/sizes, lo, hi, choices, unit) and
  `SECTIONS`: kind -> [(section title, [NetField])] (Depth & dilation, Width, Block, Head, GRU, Graph; for
  gcn_2s the conv and graph sections under "Points" and "Bones", fusion/pooling/head under "Shared").
- `parse(field, raw)` (numbers through `lib.common.values.parse_number`, sizes "64, 32" -> [64, 32]).
- `defaults(kind)`: deep copy of `C.MODEL_NET_DEFAULTS[kind]`; `net_of(config) -> dict`: `config["net"]`
  merged over the defaults, or for an old flat config its channels/layers/kernel/dropout mapped in.
- `check(kind, net) -> str`: every field in range ("Bones > Kernel: ..."); tcn needs layers >= 1, tcn_gru
  allows 0; `reach(kind, net) -> int` frames seen (1 + sum of (kernel - 1) * dilation; two-stream: the larger),
  used by `networks.receptive_frames` and the tab's live line.

### lib/learning/train.py
- `TrainSpec`: channels/layers/kernel/dropout replaced by `net: dict`; `train()` writes `"net"` in config.json;
  `check` calls `net_config.check`.

### settings.py
- `TRAIN_NETWORKS_KEY = "train_networks"`: {"selected": kind, "tabs": {kind: {"net": {...}, "inputs": [...]}}};
  `train_networks()` and `save_train_networks(value)` as `overlay()`/`save_overlay()`; `_write` keeps it. Loaded
  shape-checked only (dicts, lists); the Train tab merges each with `net_config.net_of` and falls back to the
  defaults for a tab whose stored values fail `net_config.check`.

### lib/learning/networks.py
- `_act(name, slope)`, `_norm1d(kind, channels)` (batch: `BatchNorm1d`; layer: per-frame `LayerNorm` via
  transpose; weight: applied to the convs with `nn.utils.parametrizations.weight_norm`).
- `_Block(cin, cout, kernel, dilation, convs, act, norm, residual, dropout)`: `conv` (first), `more` (the
  other convs, only if convs > 1), `norm`, `mix` 1x1, `res` 1x1 only if cin != cout; residual optional.
- `_dilations(conv) -> list`: base ** (l % reset or l) per layer.
- `_channels(conv) -> list`: min(start * growth ** l, max), rounded.
- `TCN(inputs, labels, net, gru=None)`: layers from conv; optional GRU (hidden, layers, dropout, skip with 1x1
  `skip` if widths differ); `_Heads(cin, labels, dense, dropout)` with optional `dense`.
- `_GraphBlock` adds partition (from `features.partitions_of(kind)`), `edge` only if learnable, `adaptive`
  (zeros init) if on, conv options for its temporal part.
- `_Stream(graph, cin, conv, graph_opts)` with pooling mean / max / attention (`score` 1x1 per node).
- `STGCN(streams, groups, labels, net)`: per-stream settings; fusion concat or sum (`proj` 1x1).
- `build(config)` reads `net_config.net_of(config)`; `receptive_frames(config)` = `net_config.reach`.

### lib/learning/features.py
- `_partitions` gains the strategy: spatial (3 subsets, today), distance (2: self, neighbours), uniform (1: self
  and neighbours); `Graph.a` stays spatial, `Graph.adjacency(partition)` gives the others.

### interface/tabs/train_tab.py
- `_network_card`: `ttk.Notebook`, a tab per kind; `_net_tab(kind)` builds its sections as `LabelFrame`s from
  `net_config.SECTIONS` (entry, `ttk.Combobox` readonly for choices, `Checkbutton` for bools) filled from
  `C.MODEL_NET_DEFAULTS`, and its own Inputs ticks; the two-stream tab has an inner notebook Points | Bones |
  Shared (fusion, pooling, head). A grey line per tab "sees N frames" updated as the conv boxes change.
- Start values per tab: `settings.train_networks()` merged over `net_config.defaults`; the stored selected tab
  is opened.
- `_spec`: the selected tab's boxes -> nested `net` through `net_config.parse`, with `check_form` (bad boxes
  marked, the tab holding them selected, as `SettingsWindow.save` does); inputs from that tab. On a valid
  start, every tab whose boxes all parse is saved with `settings.save_train_networks`.
- `_show_metrics`: describe from `net_config.net_of(config)` (kind, reach, the non-default settings).
  (Moved 2026-12-06: `_show_metrics` is gone; this description is now on the Summary page of the Results
  window, see [[training-results-plan]].)
- Card height: sections in two columns per tab so the Train tab still fits; if not, the tab body goes in a
  `ScrollArea` (widgets.py).

### Docs
- `.claude/rules/code-reuse.md` movement models line: network settings are `C.MODEL_NET_DEFAULTS` +
  `net_config.SECTIONS`; a new setting = a default, a field and its use in `networks.py`.
- `.claude/rules/constants.md`: settings.json also keeps the Train tab's network tabs, which override nothing.
- Module docstrings of networks, train, train_tab; `.claude/memory/network-config-plan.md` + MEMORY.md line.

## Implementation order
1. constants (defaults, choices); 2. features partitions; 3. net_config; 4. train (TrainSpec, check, config);
5. networks; 6. settings (train_networks); 7. Train tab; 8. docs (rules code-reuse + constants: settings.json
also keeps the Train tab's networks) and memory.

## Verification
- Load `trained/model_005` with the new `build` + `load_state_dict(strict=True)` and predict one take: same
  output as before the change (run predict before, save the probabilities to the scratchpad, compare).
- For every kind at defaults: state-dict keys and parameter count equal today's networks.
- Per option, a forward on random input: shapes, causality (change frames after t, outputs up to t equal),
  reach = `receptive_frames` (an impulse at frame 0 reaches exactly frame reach - 1).
- 2-epoch train on dataset_003 on cuda per kind with a few non-default settings, into the scratchpad.
- Open the app, Train tab: switch tabs, wrong values marked and their tab selected, Train uses the open tab;
  restart: the tabs come back with the values of the last Train.

# Status
Coded 2026-12-06, every step. Checked: model_005 gives bit-identical outputs with the new build and loads strictly;
at defaults every kind has the same weights' names and shapes as before; 128 single-setting variants and an
all-settings one per kind have the right shapes and are causal; net_config.reach equals the last frame an impulse
reaches (float64) for every kind with dilation, reset and several convolutions per layer; a 2-epoch cuda train per
kind with non-default settings writes a model that rebuilds from config.json alone; the Train tab in a hidden window
(spec of the open tab, wrong box marked and its page selected, save and restore of the tabs). User check pending:
the tabs in the running app.
