---
paths:
  - "**/*.py"
---

# Constants (single config surface)

Every fixed value lives in `constants.py`, imported as `import constants as C`.
It only defines values; its last line overlays `settings.json` on them.

- **What belongs there**: model paths, folders, joint lists, edges, thresholds,
  model options, colours, camera and UI defaults, plot settings, video settings,
  CSV columns. Put a new one in the matching `# region`, with a comment giving
  its meaning and unit.
- **No hard-coded tunables** in the other files. Use a `C.NAME` default argument
  or a direct reference.
- **Overrides**: only `settings.py` overrides a value, from the Settings window or from Save
  as default on Replay (the fields of the tab "Correction"). Do not add a
  second mechanism (env var, module global, config file). `settings.json` also keeps the
  ticked signals (`settings.save_plot_signals`), the Train tab's network tabs (`settings.save_train_networks`) and search boxes (`settings.save_train_search`) and Live's
  Predict card with the Reps card's method and boxes (`settings.save_live_predict`),
  which override nothing; nor does `plots.json`
  (`C.PLOTS_FILE`), the layouts of the plots and their style, whose start values are `C.PLOT_STYLE`, written only
  by `lib.ui.layouts.save`. Nor does `labels.json` (`C.LABELS_FILE`), the tree of labels of the
  Annotate tab, written only by `lib.recordings.annotations.save_tree`.
- **Other processes** get the values in use by `settings.snapshot()` and `settings.apply()`;
  that is no second override.
- **Paths** are built from `C.PROJECT_DIR`, never from the working directory.
- **Joint lists**: the position in `MP_JOINT_NAMES` / `MN_JOINT_NAMES` IS the
  model's landmark index. Never reorder them. Look indices up by name, as
  `lib/ui/signals.py` does.
- **Colours**: `COLOUR_*` are OpenCV BGR tuples; `PLOT_PALETTE` is RGB hex for
  matplotlib and Tk.
