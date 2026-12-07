---
name: net-diagram-plan
description: "Approved plan (2026-12-07): a live diagram of the network being set on the Train tab, in a pop-up, with parameter counts; coded, user check pending"
metadata:
  type: project
---

Approved 2026-12-07, on top of [[network-config-plan]] (the per-kind settings it draws).

## Goal
While the network settings are edited on the Train tab, show a diagram of the network they
build, updated on every change.

## Decisions (made with the user)
- **Pop-up window**, non-modal, one per Train tab, opened by a "Diagram" button in the
  Network card; it follows the open network tab, its settings, its input ticks and the picked
  dataset.
- **One box per layer** (block), with channels, dilation, kernel x convs, normalisation,
  activation, dropout; residual and skip arcs over the boxes.
- **Left to right**; the two-stream GCN as two rows (Points, Bones) meeting at Fusion.
- **Parameter counts** per box and in total, computed from the settings without torch,
  following `lib/learning/networks.py` exactly. The heads' size uses the **picked dataset's**
  label count; with none picked the heads read "L labels" and are left out of the total (said
  under it).
- **Files**: `lib/learning/net_diagram.py` (boxes and counts; numpy through `features`, no Tk,
  no torch) and `interface/components/net_diagram_window.py` (Tk canvas). `net_config` stays
  without numpy.
- **Check**: a one-off scratch script compares the counts with `networks.build` for every kind
  at the defaults and varied settings; nothing added to the repo.
- Not now: reusing the drawing on the Results window's Summary page.

## Keep in step
A change of a network's layers in `networks.py` needs the same change in
`net_diagram.py`'s counts, or the diagram's numbers go wrong silently.
